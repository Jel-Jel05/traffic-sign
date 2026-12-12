"""Pre-submission check that mimics the autograder. Run before every push to main.
Usage: python check_submission.py --input-dir some_folder_with_pngs
Runs predict.py twice (determinism), then validates the CSV format.
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
VALID = {"0", "1", "2", "3", "4", "5", "6"}


def run_predict(input_dir, out_csv, model=None):
    cmd = [sys.executable, os.path.join(ROOT, "predict.py"),
           "--input-dir", input_dir, "--output-csv", out_csv]
    if model:
        cmd += ["--model", model]
    res = subprocess.run(cmd, cwd=tempfile.gettempdir(), capture_output=True, text=True)
    return res


def validate(csv_path, input_dir):
    """Return a list of problems (empty list = valid)."""
    problems = []
    if not os.path.isfile(csv_path):
        return ["output CSV was not created"]
    expected = sorted(f for f in os.listdir(input_dir) if f.endswith(".png"))
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["file_name", "class"]:
        problems.append(f"header must be file_name,class; got {rows[0] if rows else 'empty file'}")
    body = rows[1:]
    names = [r[0] for r in body if r]
    if any(len(r) != 2 for r in body):
        problems.append("some rows do not have exactly 2 columns")
    if len(names) != len(set(names)):
        problems.append("duplicate file names in CSV")
    if set(names) != set(expected):
        missing = sorted(set(expected) - set(names))[:5]
        extra = sorted(set(names) - set(expected))[:5]
        problems.append(f"file names differ from the .png files (missing {missing}, extra {extra})")
    bad = [r for r in body if len(r) == 2 and r[1] not in VALID]
    if bad:
        problems.append(f"{len(bad)} rows have a class outside 0-6, e.g. {bad[:3]}")
    return problems

def score(csv_path, labels_csv):
    """Compare predictions with the answer key and print the evaluate.py report."""
    sys.path.insert(0, ROOT)
    from evaluate import report

    def read(path):
        with open(path, newline="") as f:
            return {r["file_name"]: int(r["class"]) for r in csv.DictReader(f)}

    truth, pred = read(labels_csv), read(csv_path)
    missing = sorted(set(truth) - set(pred))
    if missing:
        print(f"SCORE: {len(missing)} labeled images have no prediction, e.g. {missing[:3]}")
    names = sorted(set(truth) & set(pred))
    return report([truth[n] for n in names], [pred[n] for n in names],
                  f"holdout test ({len(names)} images)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--labels", default=None, help="labels.csv answer key: also score the run")
    ap.add_argument("--model", default=None, help="model .joblib passed to predict.py")
    args = ap.parse_args()
    input_dir = os.path.abspath(args.input_dir)
    model = os.path.abspath(args.model) if args.model else None
    if args.labels and not model:
        print("WARNING: scoring models/model.joblib, which was trained on ALL of data/; "
              "if these images come from data/, the score is meaningless. Pass --model.")

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        outs = []
        for i in (1, 2):
            out = os.path.join(tmp, f"run{i}", "predictions.csv")
            res = run_predict(input_dir, out, model)
            print(f"run {i}: exit code {res.returncode}")
            if res.returncode != 0:
                print(res.stderr)
                ok = False
            if "WARNING" in res.stderr:
                print("  stderr warnings (the fallback may have been used):")
                for line in res.stderr.splitlines():
                    if "WARNING" in line:
                        print("   ", line)
                ok = False
            outs.append(out)

        problems = validate(outs[0], input_dir)
        for p in problems:
            print("FORMAT:", p)
        ok = ok and not problems

        if os.path.isfile(outs[0]) and os.path.isfile(outs[1]):
            with open(outs[0], "rb") as a, open(outs[1], "rb") as b:
                same = a.read() == b.read()
            print("determinism:", "OK (two runs identical)" if same else "FAILED (runs differ)")
            ok = ok and same

        # Must stay inside the `with` block: the temp folder (and the CSV) is deleted after it.
        if args.labels:
            if os.path.isfile(outs[0]):
                score(outs[0], os.path.abspath(args.labels))
            else:
                print("SCORE: skipped, predict.py wrote no CSV")
                ok = False

    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
