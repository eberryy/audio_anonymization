"""Train the F3-VA DiT with both Flow MSE and VQ MSE updating the codebook."""

import argparse
from pathlib import Path

from f3va_training import add_common_arguments, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "dit")
    parser.set_defaults(out_dir=parser.get_default("out_dir").with_name("dit-joint-vq"))
    parser.add_argument("--snapshot-step", type=int, action="append", default=[],
                        help="Keep a renderable step-N.pt at this update (repeatable)")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save resumable training state every N updates; 0 disables it")
    parser.add_argument("--resume", type=Path, help="Resume from a training-state checkpoint")
    train(parser.parse_args(), flow_updates_codebook=True)


if __name__ == "__main__":
    main()
