"""Execute the code cells of a Jupyter notebook in order, without Jupyter.

Useful on headless CPU/SSH hosts where the notebook has no IPython magics.

Usage:
    python notebooks/run_ipynb.py notebooks/train_v04_colab_t4.ipynb
    python notebooks/run_ipynb.py notebooks/train_v04_colab_t4.ipynb --start 3 --stop 5
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the code cells of a .ipynb file.")
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--start", type=int, default=1, help="First code cell to run (1-based)")
    ap.add_argument("--stop", type=int, default=None, help="Last code cell to run (1-based)")
    ap.add_argument("--keep-going", action="store_true", help="Continue after a failing cell")
    args = ap.parse_args()

    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__file__": str(args.notebook.resolve())}
    code_index = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        code_index += 1
        if code_index < args.start:
            continue
        if args.stop is not None and code_index > args.stop:
            break
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("!", "%")):
                raise SystemExit(
                    f"Code cell {code_index} uses an IPython magic ({stripped[:40]!r}); "
                    "run the notebook with Jupyter instead."
                )
        print(f"\n===== code cell {code_index} =====", flush=True)
        try:
            exec(compile(source, f"<notebook cell {code_index}>", "exec"), namespace)
        except Exception:
            traceback.print_exc()
            if not args.keep_going:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
