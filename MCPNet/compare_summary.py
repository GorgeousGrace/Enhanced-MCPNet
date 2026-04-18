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
            vals.append((m.group("tag"), float(m.group("top1")), float(m.group("top5"))))
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="base index (e.g. 1)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--basic_model", required=True)
    ap.add_argument("--saved_dir", default=".")
    args = ap.parse_args()

    model = args.model.lower()
    basic = args.basic_model.lower()

    base_log = os.path.join(args.saved_dir, "pkl", f"{args.index}_base", f"{model}_{basic}", "logging.txt")
    div_log = os.path.join(args.saved_dir, "pkl", f"{args.index}_div", f"{model}_{basic}", "logging.txt")

    base_vals = read_vals(base_log)
    div_vals = read_vals(div_log)

    n = max(len(base_vals), len(div_vals))
    if n == 0:
        print("No [VAL] lines found in either log.")
        print(f"Checked: {base_log}")
        print(f"Checked: {div_log}")
        return

    print("epoch\tbase_top1\tbase_top5\tdiv_top1\tdiv_top5")
    for i in range(n):
        b1 = b5 = d1 = d5 = "-"
        if i < len(base_vals):
            _, b1f, b5f = base_vals[i]
            b1 = f"{b1f:.4f}"
            b5 = f"{b5f:.4f}"
        if i < len(div_vals):
            _, d1f, d5f = div_vals[i]
            d1 = f"{d1f:.4f}"
            d5 = f"{d5f:.4f}"
        print(f"{i+1}\t{b1}\t{b5}\t{d1}\t{d5}")


if __name__ == "__main__":
    main()
