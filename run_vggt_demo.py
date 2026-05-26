import sys

from run_demo import main


if __name__ == "__main__":
    if "--depth-source" not in sys.argv:
        sys.argv.extend(["--depth-source", "fused"])
    main()
