"""Allow running Omi via ``python -m omi <command>``."""

import sys

from omi.cli import main

if __name__ == "__main__":
    sys.exit(main())
