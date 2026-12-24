"""Score stage 3 checkpoints as they appear; stop training when they stop improving.

Stops after --patience checkpoints in a row that do not beat the best syllable
error by --min-gain. The best checkpoint's path is written to <run>/best.json.

Usage:
  python scripts/watch_vietnamese.py --run runs/vi/main/s3 --asr-python path/to/python
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def trainer_pid(run: str) -> int | None:
    """PID of the train_vocoder.py process writing to this run, if any."""
    ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if "training/train_vocoder.py" in cmd and re.search(rf"--out-dir {re.escape(run)}(\s|$)", cmd):
            return int(pid)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--vocab", default="out/vi/vocab.json")
    ap.add_argument("--asr-python", required=True)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-gain", type=float, default=0.5, help="Percentage points")
    ap.add_argument("--voices", default="")
    args = ap.parse_args()

    run, seen, best, since = Path(args.run), set(), None, 0
    extra = ["--voices", args.voices] if args.voices else []
    while trainer_pid(args.run) is None:
        time.sleep(10)
    while True:
        pid = trainer_pid(args.run)
        steps = sorted(int(m[1]) for p in run.glob("checkpoints/v03_s3_step*.pt")
                       if (m := re.search(r"step(\d+)", p.name)))
        todo = [s for s in steps if s not in seen]
        if not todo:
            if pid is None:
                break
            time.sleep(10)
            continue
        step = todo[-1]
        seen.update(todo)
        time.sleep(5)  # let the save finish
        ckpt, out = run / f"checkpoints/v03_s3_step{step}.pt", run / f"score/{step}"
        script = str(Path(__file__).with_name("eval_vietnamese.py"))
        subprocess.run([sys.executable, script, "--ckpt", str(ckpt), "--vocab", args.vocab,
                        "--out-dir", str(out), "--synth-only", *extra], check=True)
        res = subprocess.run([args.asr_python, script, "--wav-dir", str(out), *extra],
                             check=True, capture_output=True, text=True).stdout
        err = float(re.search(r"^all\s+syllable_err=([\d.]+)%", res, re.M)[1])
        improved = best is None or err <= best["syllable_err"] - args.min_gain
        since = 0 if improved else since + 1
        if best is None or err < best["syllable_err"]:
            best = {"step": step, "syllable_err": err, "ckpt": str(ckpt)}
            (run / "best.json").write_text(json.dumps(best))
        print(f"[score {step}] syllable_err={err}% best={best['syllable_err']}%@{best['step']} "
              f"no_gain={since}/{args.patience}", flush=True)
        if since >= args.patience and pid is not None and (pid := trainer_pid(args.run)):
            os.kill(pid, signal.SIGTERM)
            print("[stop] score stopped improving; training stopped", flush=True)
            break
    print(f"[done] best {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
