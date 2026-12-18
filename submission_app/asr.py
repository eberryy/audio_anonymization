"""Single-utterance Zipformer inference. See zipformer/LICENSE for icefall."""
from types import SimpleNamespace

import torch
from torch import nn

from .zipformer.decoder import Decoder
from .zipformer.joiner import Joiner
from .zipformer.subsampling import Conv2dSubsampling
from .zipformer.zipformer import Zipformer2


class Transducer(nn.Module):
    def __init__(self, params):
        super().__init__()
        p = SimpleNamespace(**params)
        options = ("downsampling_factor num_encoder_layers encoder_dim encoder_unmasked_dim "
                   "query_head_dim pos_head_dim value_head_dim num_heads feedforward_dim "
                   "cnn_module_kernel chunk_size left_context_frames").split()
        sizes = {k: tuple(map(int, str(params[k]).split(","))) for k in options}
        width = max(sizes["encoder_dim"])
        self.encoder_embed = Conv2dSubsampling(p.feature_dim, sizes["encoder_dim"][0])
        self.encoder = Zipformer2(output_downsampling_factor=2, pos_dim=p.pos_dim,
                                  warmup_batches=4000.0, causal=p.causal, **sizes)
        self.decoder = Decoder(vocab_size=p.vocab_size, decoder_dim=p.decoder_dim,
                               blank_id=p.blank_id, context_size=p.context_size)
        self.joiner = Joiner(width, p.decoder_dim, p.joiner_dim, p.vocab_size)
        # Keep auxiliary heads for strict checkpoint validation.
        self.simple_am_proj = nn.Linear(width, p.vocab_size)
        self.simple_lm_proj = nn.Linear(p.decoder_dim, p.vocab_size)

    def transcribe(self, features, beam):
        lengths = features.new_tensor([features.size(0)], dtype=torch.int64)
        x, lengths = self.encoder_embed(features.unsqueeze(0), lengths)
        mask = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, None]
        encoded, lengths = self.encoder(x.transpose(0, 1), lengths, mask)
        frames = self.joiner.encoder_proj(encoded[:int(lengths[0]), 0])
        # Modified beam search: emit at most one token per frame, merge equal prefixes.
        blank, context = self.decoder.blank_id, self.decoder.context_size
        paths = {(-1,) * (context - 1) + (blank,): frames.new_zeros(())}
        for frame in frames:
            history = list(paths)
            ids = torch.tensor([h[-context:] for h in history], device=x.device)
            dec = self.joiner.decoder_proj(self.decoder(ids, need_pad=False)[:, 0])
            logits = self.joiner(frame[None], dec, project_input=False)
            candidates = logits.log_softmax(-1) + torch.stack(list(paths.values()))[:, None]
            scores, indices = candidates.flatten().topk(beam)
            paths = {}
            for score, index in zip(scores, indices.tolist()):
                i, token = divmod(index, logits.shape[1])
                hyp = history[i] if token == blank else history[i] + (token,)
                paths[hyp] = torch.logaddexp(paths[hyp], score) if hyp in paths else score
        return list(max(paths, key=lambda h: float(paths[h]) / len(h))[context:])


def recognize(root, spec, wave, device):
    import sentencepiece
    from torchaudio.compliance.kaldi import fbank

    p = spec["params"]
    sp = sentencepiece.SentencePieceProcessor(model_proto=(root / spec["vocab"]).read_bytes())
    if sp.get_piece_size() != p["vocab_size"] or sp.piece_to_id("<blk>") != p["blank_id"]:
        raise ValueError("ASR tokenizer and checkpoint disagree")
    features = fbank(wave, num_mel_bins=80, sample_frequency=16000, snip_edges=False,
                     dither=0.0, high_freq=-400.0)
    model = Transducer(p)
    model.load_state_dict(torch.load(root / spec["file"], weights_only=True, map_location="cpu"))
    model.to(device).eval()
    return sp.decode(model.transcribe(features.to(device), spec["beam"]))
