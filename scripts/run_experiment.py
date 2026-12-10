import sys
from vlm_vad.cli import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
