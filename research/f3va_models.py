"""Independent acoustic and speaker conditional flow-matching models."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from f3va_data import CONTENT_DIM, MEL_DIM, SPEAKER_DIM


DIT_CONFIG = {"width": 768, "depth": 14, "heads": 12, "codes": 1024}


def length_mask(lengths, size):
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def sinusoidal_time(time, width):
    frequencies = 10000 ** (-torch.arange(width // 2, device=time.device) / (width // 2))
    angles = 1000 * time[:, None].float() * frequencies
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def flow_sample(target, generator=None):
    noise = torch.randn(target.shape, device=target.device, generator=generator)
    time = torch.rand(target.shape[0], device=target.device, generator=generator)
    fraction = time.reshape((-1,) + (1,) * (target.ndim - 1))
    return noise.lerp(target, fraction), time, target - noise


def masked_frame_error(prediction, target, mask):
    error = (prediction.float() - target.float()).square().mean(dim=-1)
    return error.masked_fill(~mask, 0).sum()


def align_to_mel(values, lengths, mel_mask, hop_seconds, offset_seconds=0.0):
    """Linear interpolation on frame-center timestamps, holding the endpoints."""
    mel_time = torch.arange(mel_mask.shape[1], device=values.device) * (256 / 24000)
    position = ((mel_time - offset_seconds) / hop_seconds).clamp_min(0)[None, :]
    position = torch.minimum(position, (lengths - 1)[:, None])
    low = position.long()
    high = torch.minimum(low + 1, (lengths - 1)[:, None])
    batch = torch.arange(len(values), device=values.device)[:, None]
    weight = (position - low).to(values.dtype).unsqueeze(-1)
    return values[batch, low].lerp(values[batch, high], weight) * mel_mask[..., None]


class ConvNeXtV2Branch(nn.Module):
    """The ConvNeXtV2 update, with the residual handled by its caller."""

    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.expand = nn.Linear(width, 2 * width)
        self.project = nn.Linear(2 * width, width)
        self.gamma = nn.Parameter(torch.zeros(2 * width))
        self.beta = nn.Parameter(torch.zeros(2 * width))

    def forward(self, x, mask):
        valid = mask[..., None]
        hidden = self.depthwise((x * valid).transpose(1, 2)).transpose(1, 2)
        hidden = F.gelu(self.expand(self.norm(hidden)))
        # GRN must pool across valid frames only.
        magnitude = torch.linalg.vector_norm((hidden * valid).float(), dim=1, keepdim=True)
        response = magnitude / (magnitude.mean(dim=-1, keepdim=True) + 1e-6)
        hidden = hidden + self.gamma * (hidden * response.to(hidden.dtype)) + self.beta
        return self.project(hidden) * valid


def rotate_half_pairs(x, cos, sin):
    first, second = x[..., ::2], x[..., 1::2]
    return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)


class DiTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm_attn = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.norm_conv = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, width * 3)
        self.attn_out = nn.Linear(width, width)
        self.conv = ConvNeXtV2Branch(width)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition, mask, cos, sin):
        shift, scale, gate, conv_shift, conv_scale, conv_gate = self.modulation(condition)[:, None].chunk(6, -1)
        batch, frames, width = x.shape
        qkv = self.qkv(self.norm_attn(x) * (1 + scale) + shift)
        q, k, v = qkv.reshape(batch, frames, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate_half_pairs(q, cos.to(q.dtype), sin.to(q.dtype)), rotate_half_pairs(k, cos.to(k.dtype), sin.to(k.dtype))
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + gate * self.attn_out(update.transpose(1, 2).reshape(batch, frames, width))
        x = x + conv_gate * self.conv(self.norm_conv(x) * (1 + conv_scale) + conv_shift, mask)
        return x * mask[..., None]


class AcousticFlow(nn.Module):
    def __init__(self, width=768, depth=14, heads=12, codes=1024, activation_checkpointing=False,
                 *, flow_updates_codebook=False):
        super().__init__()
        if width % (2 * heads):
            raise ValueError("RoPE requires an even dimension per head")
        self.width = width
        self.activation_checkpointing = activation_checkpointing
        self.flow_updates_codebook = flow_updates_codebook
        self.codebook = nn.Embedding(codes, CONTENT_DIM)
        self.semantic_in = nn.Linear(CONTENT_DIM, 512)
        self.semantic_conv = ConvNeXtV2Branch(512)
        self.pitch_in = nn.Linear(1, 256)
        self.pitch_conv = ConvNeXtV2Branch(256)
        self.input = nn.Linear(MEL_DIM + 512 + 256, width)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.speaker = nn.Linear(SPEAKER_DIM, width)
        self.blocks = nn.ModuleList(DiTBlock(width, heads) for _ in range(depth))
        self.skip = nn.Linear(2 * width, width)
        self.output = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, MEL_DIM))
        head_dim = width // heads
        self.register_buffer("rope_frequencies", 10000 ** (-torch.arange(0, head_dim, 2) / head_dim),
                             persistent=False)

    def encode(self, batch):
        mel_mask = length_mask(batch.mel_lengths, batch.mel.shape[1])
        content_mask = length_mask(batch.content_lengths, batch.content.shape[1])
        pitch_mask = length_mask(batch.pitch_lengths, batch.pitch.shape[1])
        with torch.no_grad(), torch.autocast(device_type=batch.content.device.type, enabled=False):
            vectors, codes = batch.content.float(), self.codebook.weight.float()
            # The squared input norm is constant across code candidates.
            distances = codes.square().sum(-1) - 2 * (vectors @ codes.T)
            ids = distances.argmin(dim=-1)
        quantized = self.codebook(ids)
        vq_error = masked_frame_error(quantized, batch.content, content_mask)
        # The lookup is differentiable with respect to the selected codewords.
        semantic = self.semantic_in(quantized if self.flow_updates_codebook else quantized.detach())
        semantic = semantic + self.semantic_conv(semantic, content_mask)
        pitch = self.pitch_in(batch.pitch)
        pitch = pitch + self.pitch_conv(pitch, pitch_mask)
        # HuBERT valid convolutions: stride 320, receptive field 400 at 16 kHz.
        semantic = align_to_mel(semantic, batch.content_lengths, mel_mask, 320 / 16000, 199.5 / 16000)
        pitch = align_to_mel(pitch, batch.pitch_lengths, mel_mask, 160 / 16000)
        return torch.cat((semantic, pitch), dim=-1), mel_mask, vq_error, ids, content_mask

    def velocity(self, noisy, time, features, speaker, mask):
        initial = self.input(torch.cat((noisy, features), dim=-1)) * mask[..., None]
        condition = self.time(sinusoidal_time(time, self.width)) + self.speaker(speaker)
        angles = torch.arange(noisy.shape[1], device=noisy.device)[:, None] * self.rope_frequencies
        cos, sin = angles.cos(), angles.sin()
        x = initial
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                x = checkpoint(block, x, condition, mask, cos, sin, use_reentrant=False)
            else:
                x = block(x, condition, mask, cos, sin)
        return self.output(self.skip(torch.cat((x, initial), dim=-1))) * mask[..., None]

    def forward(self, batch, generator=None):
        features, mask, vq_error, ids, content_mask = self.encode(batch)
        noisy, time, target = flow_sample(batch.mel, generator)
        predicted = self.velocity(noisy, time, features, batch.speaker, mask)
        return masked_frame_error(predicted, target, mask), vq_error, ids, content_mask


class ConditionedMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(SPEAKER_DIM, 3 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, time_condition):
        shift, scale, gate = self.modulation(time_condition).chunk(3, -1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class SpeakerFlow(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (192, 96, 48, 24, 48, 96, 192)
        self.time = nn.Sequential(nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 192))
        self.projections = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))
        self.blocks = nn.ModuleList(
            nn.ModuleList(ConditionedMLP(width) for _ in range(2)) for width in widths
        )
        self.output = nn.Linear(192, SPEAKER_DIM)

    def forward(self, x, time):
        condition = self.time(sinusoidal_time(time, SPEAKER_DIM))
        skips = []
        for index, (first, second) in enumerate(self.blocks):
            if index:
                x = self.projections[index - 1](x)
            if index > 3:
                x = x + skips.pop()
            x = second(first(x, condition), condition)
            if index < 3:
                skips.append(x)
        return self.output(x)

    def anonymize(self, original, weight, steps, generator):
        random = torch.randn(original.shape, device=original.device, generator=generator)
        encoded = integrate(self, original, 1, 0, steps) if weight else 0
        mixed = ((1 - weight) * random + weight * encoded) / math.hypot(1 - weight, weight)
        return integrate(self, mixed, 0, 1, steps)


@torch.no_grad()
def integrate(velocity, initial, start, stop, steps):
    """Fixed-step midpoint integration for either direction of the ODE."""
    state = initial
    step_size = (stop - start) / steps
    for index in range(steps):
        time = initial.new_full((len(initial),), start + index * step_size)
        mid = state + step_size * velocity(state, time) / 2
        state = state + step_size * velocity(mid, time + step_size / 2)
    return state
