"""Convenience entry point after pip install -e ."""

import sys
from vlm_vad.cli import main

if __name__ == "__main__":
    main(["infer", *sys.argv[1:]])
