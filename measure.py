import argparse
import csv
from collections import defaultdict


def percentile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize(values):
    s = sorted(values)
    n = len(s)
    mean = sum(s) / n if n else float("nan")
    var = sum((x - mean) ** 2 for x in s) / n if n else float("nan")
    return {
        "count": n,
        "mean": mean,
        "std": var ** 0.5,
        "min": s[0] if n else float("nan"),
        "p50": percentile(s, 50),
        "p95": percentile(s, 95),
        "p99": percentile(s, 99),
        "max": s[-1] if n else float("nan"),
    }


def load(path):
    by_cond = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_cond[row["condition"]].append(float(row["latency_ms"]))
    return by_cond


def fmt(x):
    return "nan" if x != x else f"{x:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="data/latencies.csv")
    p.add_argument("--plot", default=None)
    args = p.parse_args()

    by_cond = load(args.inp)
    stats = {c: summarize(v) for c, v in by_cond.items()}

    cols = ["count", "mean", "std", "min", "p50", "p95", "p99", "max"]
    header = "condition  " + "  ".join(f"{c:>10}" for c in cols)
    print(header)
    print("-" * len(header))
    for cond in sorted(stats):
        s = stats[cond]
        line = f"{cond:<10} " + "  ".join(
            f"{s[c]:>10}" if c == "count" else f"{fmt(s[c]):>10}" for c in cols
        )
        print(line)

    if "baseline" in stats and "contended" in stats:
        print("\ncontended / baseline ratio:")
        for c in ("p50", "p95", "p99"):
            b = stats["baseline"][c]
            t = stats["contended"][c]
            ratio = t / b if b else float("nan")
            print(f"  {c}: {fmt(ratio)}x")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot")
            return
        conds = [c for c in ("baseline", "contended") if c in stats]
        pcts = ["p50", "p95", "p99"]
        x = range(len(pcts))
        width = 0.35
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, cond in enumerate(conds):
            vals = [stats[cond][pp] for pp in pcts]
            ax.bar([xi + i * width for xi in x], vals, width, label=cond)
        ax.set_xticks([xi + width / 2 for xi in x])
        ax.set_xticklabels(pcts)
        ax.set_ylabel("latency (ms)")
        ax.set_title("Compute-kernel latency percentiles: baseline vs contended")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print("wrote plot to", args.plot)


if __name__ == "__main__":
    main()