"""Train the F3-VA DiT with both Flow MSE and VQ MSE updating the codebook."""

import argparse

from f3va_training import add_checkpoint_arguments, add_common_arguments, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "dit")
    parser.set_defaults(out_dir=parser.get_default("out_dir").with_name("dit-joint-vq"))
    add_checkpoint_arguments(parser)
    train(parser.parse_args(), flow_updates_codebook=True)


if __name__ == "__main__":
    main()
