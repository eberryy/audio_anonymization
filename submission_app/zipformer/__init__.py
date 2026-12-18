"""Inference subset of k2-fsa/icefall, Apache-2.0 (see LICENSE).
Source: https://github.com/k2-fsa/icefall/tree/ed16de9534d79252cac51f1729fdcee5699e9758/egs/librispeech/ASR/zipformer
Uses relative imports and native PyTorch Swoosh in place of k2 kernels.
Training-only fused autograd, export utilities and upstream self-tests omitted.
"""
