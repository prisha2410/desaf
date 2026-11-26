#!/usr/bin/env python3
"""
Runs the slide-11 examples, the embedding clue on PAN, and the embedding joining rule in one go.

Each step's console output is also saved to logs/<step>.log. A failing step is reported and the rest still run.
Commit the pre-registered predictions (construction_experiment.py E1-E6, embedding_clue_pan.py P1-P5) BEFORE this.

From the repository root:
    pip install sentence-transformers
    python scripts/run_new_experiments.py --c50-dir "C:\\Users\\Admin\\Downloads\\reuter+50+50"
Without --c50-dir the C50 step is skipped.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
KINDS = "random,content_splice,topic_style,embed_splice"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/raw/pan2025_full")
    p.add_argument("--c50-dir", default=None)
    p.add_argument("--embed-model", default=MODEL)
    a = p.parse_args()

    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        sys.exit("sentence-transformers is not installed. Run:  pip install sentence-transformers")

    py = sys.executable
    steps = [
        ("hard_examples", [py, "scripts/hard_examples.py", "--data-root", a.data_root, "--tier", "hard",
                           "--split", "test"]),
        ("embedding_clue_pan2025", [py, "scripts/embedding_clue_pan.py", "--data-root", a.data_root,
                                    "--name", "pan2025", "--embed-model", a.embed_model]),
        ("construction_reddit2025test_emb", [py, "scripts/construction_experiment.py", "--source", "pan",
                                             "--data-root", a.data_root, "--source-split", "test",
                                             "--name", "reddit2025test_emb", "--constructions", KINDS,
                                             "--embed-model", a.embed_model]),
    ]
    names = ["reddit2025test_emb"]
    if a.c50_dir:
        steps.append(("construction_c50_emb", [py, "scripts/construction_experiment.py", "--source", "c50",
                                               "--c50-dir", a.c50_dir, "--name", "c50_emb",
                                               "--constructions", KINDS, "--embed-model", a.embed_model]))
        names.append("c50_emb")
    else:
        print("No --c50-dir given: skipping the C50 construction step.")
    steps.append(("construction_profile_emb", [py, "scripts/construction_profile_check.py",
                                               "--names", ",".join(names), "--kinds", KINDS,
                                               "--out", "results/construction/profile_check_emb.json"]))

    (ROOT / "logs").mkdir(exist_ok=True)
    status = []
    for name, cmd in steps:
        log = ROOT / "logs" / f"{name}.log"
        print(f"\n{'#' * 100}\n# {name}\n# {' '.join(cmd)}\n# log: {log}\n{'#' * 100}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                fh.write(line)
            rc = proc.wait()
        status.append((name, rc, time.time() - t0))

    print(f"\n{'=' * 60}\nSummary")
    for name, rc, sec in status:
        print(f"  {'OK    ' if rc == 0 else 'FAILED'} {name:36s} {sec / 60:6.1f} min   logs/{name}.log")
    print("Slide examples: results/slide_examples/hard_examples.md")
    sys.exit(0 if all(rc == 0 for _, rc, _ in status) else 1)


if __name__ == "__main__":
    main()
