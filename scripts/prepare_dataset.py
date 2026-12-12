"""prepare_dataset command skeleton.

Input: validated configuration and paths (CLI schema pending).
Output: real artifacts after implementation; currently only --help is available.
TODO: add validated arguments and invoke shared modules defined in docs/BACKLOG.md.
"""

import argparse


def main() -> None:
    """Display help, then fail explicitly for unimplemented execution."""
    parser = argparse.ArgumentParser(description="prepare_dataset (not implemented)")
    parser.parse_args()
    raise NotImplementedError("prepare_dataset is not implemented; see docs/BACKLOG.md.")


if __name__ == "__main__":
    main()
