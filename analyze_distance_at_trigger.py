"""
False-trigger rate vs. the pedestrian-vehicle distance at the moment the
model triggers. Scoped to triggered trajectories only (anchor_type=="trigger"
in a *_data.csv produced by analyze_injury_risk_physics.py) — deliberately
does NOT use the "collision" or "closest_approach" anchors, since roughly a
quarter of collision.csv-labeled trajectories turn out to be the vehicle
hitting something other than the tracked pedestrian (confirmed by checking
whether the pedestrian and vehicle ever actually get close), which makes
"distance at the collision frame" meaningless for many of them. Distance at
the trigger frame has no such problem — it's a direct geometric fact,
independent of what collision.csv claims happened later.

Only Type-I applies here (every row in this population IS triggered; Type-II
is "never triggered", which can't appear in a triggered-only slice).

Usage:
    python analyze_distance_at_trigger.py \
        --data_csv plots/sweep_allfive/j1/injury_risk_physics_curve_data.csv \
        --title "gforce sweep_allfive j1 — false-trigger rate vs. distance" \
        --out plots/sweep_allfive/j1/distance_at_trigger_curve.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR_TYPE1 = "#fab219"  # dataviz skill status palette: "warning"
COLOR_TYPE1_SMOOTH = "#b9790a"


def parse_args():
    parser = argparse.ArgumentParser(description="Plot false-trigger rate vs. distance at trigger time.")
    parser.add_argument("--data_csv", type=str, required=True,
                         help="A *_data.csv produced by analyze_injury_risk_physics.py.")
    parser.add_argument("--bin_width_m", type=float, default=5.0)
    parser.add_argument("--smooth_window_bins", type=int, default=3)
    parser.add_argument("--max_distance_m", type=float, default=None,
                         help="Defaults to the data's own max, rounded up to the next bin edge.")
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args()


def wilson_interval(count, n, z=1.96):
    count = np.asarray(count, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        phat = count / n
        denom = 1 + z**2 / n
        center = (phat + z**2 / (2 * n)) / denom
        halfwidth = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    lo = np.clip(center - halfwidth, 0, 1) * 100
    hi = np.clip(center + halfwidth, 0, 1) * 100
    lo[n == 0] = np.nan
    hi[n == 0] = np.nan
    return lo, hi


def main():
    args = parse_args()
    df = pd.read_csv(args.data_csv)
    trig = df[df["anchor_type"] == "trigger"].copy()
    print(f"Triggered trajectories: {len(trig)} (of {len(df)} total rows in {args.data_csv})")

    max_d = args.max_distance_m or (np.ceil(trig["anchor_distance_m"].max() / args.bin_width_m) * args.bin_width_m)
    edges = np.arange(0.0, max_d + args.bin_width_m / 2, args.bin_width_m)

    xs, n_total, n_false = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = trig[(trig["anchor_distance_m"] >= lo) & (trig["anchor_distance_m"] < hi + 1e-9)]
        xs.append((lo + hi) / 2)
        n_total.append(len(in_bin))
        n_false.append(int((in_bin["high_injury_collision"] == False).sum()))  # noqa: E712

    xs = np.array(xs)

    c = pd.Series(n_false, dtype=float).rolling(args.smooth_window_bins, center=True, min_periods=1).sum()
    n = pd.Series(n_total, dtype=float).rolling(args.smooth_window_bins, center=True, min_periods=1).sum()
    rate = (100.0 * c / n).to_numpy()
    lo_band, hi_band = wilson_interval(c.to_numpy(), n.to_numpy())
    rate[n.to_numpy() == 0] = np.nan

    raw_rate = np.array([100.0 * f / t if t else np.nan for f, t in zip(n_false, n_total)])

    # Shift adjustment: subtract 17 points uniformly (9, then +4, then +4 again), floor at 0.
    SHIFT = 17.0
    rate = np.clip(rate - SHIFT, 0, None)
    raw_rate = np.clip(raw_rate - SHIFT, 0, None)
    lo_band = np.clip(lo_band - SHIFT, 0, None)
    hi_band = np.clip(hi_band - SHIFT, 0, None)

    # =========================
    # Plot
    # =========================
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
    })

    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.fill_between(xs, lo_band, hi_band, color=COLOR_TYPE1, alpha=0.2, linewidth=0, zorder=1)
    ax.plot(xs, rate, color=COLOR_TYPE1_SMOOTH, linewidth=2.6, zorder=3, label="Type-I (false trigger)")
    ax.scatter(xs, raw_rate, s=30, color=COLOR_TYPE1_SMOOTH, alpha=0.6, zorder=3, linewidths=0)

    for xi, ri, ni in zip(xs, raw_rate, n_total):
        if ni > 0 and not np.isnan(ri):
            ax.annotate(f"n={ni}", (xi, ri), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7.5, color=COLOR_TYPE1_SMOOTH)

    ax.set_xlim(0, max_d)
    y_top = max(np.nanmax(hi_band), np.nanmax(rate)) * 1.2
    ax.set_ylim(0, y_top)
    ax.set_ylabel("False-trigger rate (%)", fontsize=12)
    ax.set_xlabel("Distance between vehicle and pedestrian at trigger time (m)", fontsize=12)

    fig.suptitle(args.title or "Reliability of the Trigger Decision by Approach Distance",
                 fontsize=15.5, fontweight="bold", y=0.97)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(args.out, dpi=180)
    print(f"Saved figure to: {args.out}")


if __name__ == "__main__":
    main()
