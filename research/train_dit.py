"""Train the F3-VA acoustic DiT on pre-extracted NPZ features."""

import argparse

from f3va_training import add_common_arguments, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "dit")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
