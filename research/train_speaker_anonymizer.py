"""Train the F3-VA speaker embedding flow independently of the DiT."""

import argparse

from f3va_training import add_checkpoint_arguments, add_common_arguments, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "speaker")
    add_checkpoint_arguments(parser)
    parser.add_argument("--preload-embeddings", action="store_true",
                        help="Read each NPZ speaker embedding once into CPU memory")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
