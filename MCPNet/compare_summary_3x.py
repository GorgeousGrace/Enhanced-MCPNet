#!/usr/bin/env python3
import argparse
import os
import re

VAL_RE = re.compile(r"\[VAL\]\[(?P<tag>[^\]]+)\]\s+top1=(?P<top1>\d+\.\d+)\s+top5=(?P<top5>\d+\.\d+)")


def read_vals(path):
    vals = []
    if not os.path.exists(path):
        return vals
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = VAL_RE.search(line)
            if not m:
                continue
            vals.append((float(m.group("top1")), float(m.group("top5"))))
    return vals


def mean(vals):
    if not vals:
        return None
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="base index (e.g. 1)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--basic_model", required=True)
    ap.add_argument("--saved_dir", default=".")
    args = ap.parse_args()

    model = args.model.lower()
    basic = args.basic_model.lower()

    # collect per-epoch values for each run
    base_runs = []
    div_runs = []
    max_epochs = 0
    for run in [1, 2, 3]:
        base_log = os.path.join(args.saved_dir, "pkl", f"{args.index}_base_r{run}", f"{model}_{basic}", "logging.txt")
        div_log = os.path.join(args.saved_dir, "pkl", f"{args.index}_div_r{run}", f"{model}_{basic}", "logging.txt")
        b = read_vals(base_log)
        d = read_vals(div_log)
        base_runs.append(b)
        div_runs.append(d)
        max_epochs = max(max_epochs, len(b), len(d))

    if max_epochs == 0:
        print("No [VAL] lines found in any logs.")
        return

    print("epoch\tbase_top1_mean\tbase_top5_mean\tdiv_top1_mean\tdiv_top5_mean")
    for i in range(max_epochs):
        b1s = [r[i][0] for r in base_runs if len(r) > i]
        b5s = [r[i][1] for r in base_runs if len(r) > i]
        d1s = [r[i][0] for r in div_runs if len(r) > i]
        d5s = [r[i][1] for r in div_runs if len(r) > i]

        b1 = mean(b1s)
        b5 = mean(b5s)
        d1 = mean(d1s)
        d5 = mean(d5s)

        def fmt(x):
            return "-" if x is None else f"{x:.4f}"

        print(f"{i+1}\t{fmt(b1)}\t{fmt(b5)}\t{fmt(d1)}\t{fmt(d5)}")


if __name__ == "__main__":
    main()
