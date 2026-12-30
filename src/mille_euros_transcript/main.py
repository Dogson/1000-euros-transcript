from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mille-euros-transcript",
        description="Fetch, transcribe, and extract Le Jeu des 1000 euros questions into a JSON file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file.",
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    from .workflow import run

    run(args.config)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
