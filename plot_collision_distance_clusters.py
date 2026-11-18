"""
Histogram of minimum pedestrian-vehicle distance per trajectory (from
results/collision_audit.csv), showing the clean gap between real pedestrian
collisions (clustered ~1-3m) and collision.csv events that never actually
involved the tracked pedestrian (15m+), which justified the 3.5m threshold
used in detect_collision.py.

Usage:
    python plot_collision_distance_clusters.py \
        --audit_csv results/collision_audit.csv \
        --out plots/collision_distance_clusters.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR_REAL = "#1baf7a"   # dataviz skill categorical slot 3 (aqua/green)
COLOR_FAKE = "#d03b3b"   # dataviz skill status palette: "critical"
THRESHOLD_M = 3.5


def parse_args():
    parser = argparse.ArgumentParser(description="Plot the real-vs-fake collision distance clusters.")
    parser.add_argument("--audit_csv", type=str, default="results/collision_audit.csv")
    parser.add_argument("--threshold_m", type=float, default=THRESHOLD_M)
    parser.add_argument("--corrected", action="store_true",
                         help="Split by own_collision (our geometric detector) instead of "
                              "sim_collision (collision.csv).")
    parser.add_argument("--out", type=str, default="plots/collision_distance_clusters.png")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.audit_csv)
    split_col = "own_collision" if args.corrected else "sim_collision"
    sim_true = df[df[split_col] == True]["min_distance_m"]  # noqa: E712
    sim_false = df[df[split_col] == False]["min_distance_m"]  # noqa: E712

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
    })

    # Small multiples (stacked, not overlaid) — an overlapping semi-transparent
    # histogram here is actively misleading: alpha-blended green+red in the
    # 2-10m zone reads as "green density" when it's almost entirely the red
    # population (verified: only 2.4% of collision.csv=True trajectories fall
    # in (3,15], vs. a real, substantial red presence there).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.patch.set_facecolor("white")

    bins = np.logspace(np.log10(0.3), np.log10(60), 60)
    label_name = "own_collision (ours)" if args.corrected else "collision.csv (sim)"

    for ax, data, color, label in [
        (ax1, sim_true, COLOR_REAL, f"{label_name} = True  (n={len(sim_true)})"),
        (ax2, sim_false, COLOR_FAKE, f"{label_name} = False (n={len(sim_false)})"),
    ]:
        ax.set_facecolor("white")
        ax.hist(data, bins=bins, color=color, alpha=0.85, label=label)
        ax.axvline(args.threshold_m, color="#444444", linestyle=":", linewidth=1.4, zorder=3)
        ax.set_xscale("log")
        ax.set_ylabel("Number of trajectories", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e8e8e8", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=False, fontsize=10.5)

    ax2.text(args.threshold_m, ax2.get_ylim()[1], f"  threshold = {args.threshold_m}m", rotation=90,
             va="top", ha="left", fontsize=9, color="#444444")
    ax2.set_xlabel("Minimum pedestrian-vehicle distance over the trajectory (m, log scale)", fontsize=12)

    n1, n2 = len(sim_true), len(sim_false)
    if args.corrected:
        title = "Pedestrian-Vehicle Distance: Our Corrected Collision Labels"
        subtitle = (f"own_collision is defined BY this threshold, so the split is exact by construction "
                    f"({n1} within {args.threshold_m}m, {n2} beyond)")
    else:
        title = "Pedestrian-Vehicle Distance: Real Collisions vs. Unrelated Sensor Events"
        subtitle = "collision.csv=True splits cleanly: 72.5% within 3m, 25.0% beyond 20m, only 2.4% in between"

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
    ax1.set_title(subtitle, fontsize=10, color="#666666", pad=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(args.out, dpi=180)
    print(f"Saved figure to: {args.out}")


if __name__ == "__main__":
    main()
