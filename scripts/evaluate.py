import sys
from vlm_vad.cli import main

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
