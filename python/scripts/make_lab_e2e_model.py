"""Write the tiny offline model the lab e2e test uses: make_lab_e2e_model.py <dir>.

Creates ``<dir>/tiny`` (3 blocks, width 48, never stops early). No network access.
"""

import sys
from pathlib import Path

from neural_atlas.natlas.testing import save_tiny_model


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: make_lab_e2e_model.py <dir>", file=sys.stderr)
        return 2
    root = Path(argv[0])
    root.mkdir(parents=True, exist_ok=True)
    save_tiny_model(root / "tiny")
    print(root / "tiny")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
