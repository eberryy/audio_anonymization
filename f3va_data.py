"""Read the pilot NPZs at their original feature frame rates."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


TRAIN_DIR = Path("features/f3-train-pilot/features")
DEV_DIR = Path("features/f3-dev-validation/features")
MEL_DIM, CONTENT_DIM, SPEAKER_DIM = 100, 1024, 192


def read_array(archive, key, shape, path):
    if key not in archive:
        raise ValueError(f"{path}: missing {key}")
    array = archive[key]
    if (array.ndim != len(shape) or not array.size
            or any(actual != expected for actual, expected in zip(array.shape, shape)
                   if expected is not None)
            or not np.issubdtype(array.dtype, np.floating)):
        raise ValueError(f"{path}: {key} has shape {array.shape}, dtype {array.dtype}; expected {shape}")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: nonfinite {key}")
    return torch.from_numpy(array)


class Features(Dataset):
    def __init__(self, directory, speaker_only=False, preload_speakers=False):
        self.paths = sorted(directory.rglob("*.npz"))
        self.speaker_only = speaker_only
        if not self.paths:
            raise ValueError(f"No NPZ files in {directory}")
        self.ids = {path.stem for path in self.paths}
        if len(self.ids) != len(self.paths):
            raise ValueError(f"Duplicate utterance IDs in {directory}")
        self.speakers = None
        if preload_speakers:
            if not speaker_only:
                raise ValueError("Speaker preloading requires speaker-only features")
            speakers = torch.empty((len(self.paths), SPEAKER_DIM), dtype=torch.float32)
            for index in range(len(self.paths)):
                speakers[index].copy_(self[index])
            self.speakers = speakers

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.speakers is not None:
            return self.speakers[index]
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as archive:
            speaker = read_array(archive, "speaker", (SPEAKER_DIM,), path)
            if self.speaker_only:
                return speaker
            mel = read_array(archive, "mel", (None, MEL_DIM), path)
            content = read_array(archive, "content", (None, CONTENT_DIM), path)
            pitch = read_array(archive, "pitch", (None,), path)
        return mel, content, pitch[:, None], speaker


@dataclass
class AcousticBatch:
    mel: torch.Tensor
    content: torch.Tensor
    pitch: torch.Tensor
    speaker: torch.Tensor
    mel_lengths: torch.Tensor
    content_lengths: torch.Tensor
    pitch_lengths: torch.Tensor

    def to(self, device):
        return AcousticBatch(*(tensor.to(device) for tensor in vars(self).values()))

    @property
    def counts(self):
        return int(self.mel_lengths.sum()), int(self.content_lengths.sum())


def collate_acoustic(samples):
    mels, contents, pitches, speakers = zip(*samples)
    return AcousticBatch(
        pad_sequence(mels, batch_first=True),
        pad_sequence(contents, batch_first=True),
        pad_sequence(pitches, batch_first=True),
        torch.stack(speakers),
        torch.tensor([len(x) for x in mels]),
        torch.tensor([len(x) for x in contents]),
        torch.tensor([len(x) for x in pitches]),
    )
