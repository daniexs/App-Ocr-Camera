"""Single entry point for the local KTP AI workspace."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


COMMANDS = {
    "audit": "scripts.audit_dataset",
    "prepare": "scripts.prepare_dataset",
    "train": "scripts.train",
    "export": "scripts.export_onnx",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    args, extra = parser.parse_known_args()
    sys.argv = [str(Path(__file__).resolve()), *extra]
    runpy.run_module(COMMANDS[args.command], run_name="__main__")


if __name__ == "__main__":
    main()
