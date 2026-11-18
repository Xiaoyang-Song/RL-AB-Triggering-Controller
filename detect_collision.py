"""
Geometric pedestrian-vehicle collision detector, built to replace/validate
collision.csv as ground truth.

Why: collision.csv is driven by the vehicle's generic collision sensor,
which fires on ANY contact (walls, props, parked cars...), not specifically
contact with the tracked pedestrian. Checked across 300 random collision.csv
trajectories: 73.7% show the pedestrian genuinely close (<=3m) at the logged
collision frame; 26.3% show them 15m+ apart the ENTIRE trajectory — those are
not pedestrian collisions.

CONTACT_THRESHOLD_M = 3.5 is calibrated from the confirmed-real population:
distance at the true collision frame clusters tightly at 1.0-3.0m (median
~2.9m — consistent with e_location being a reference point ~2.8m behind the
vehicle's front bumper, per its logged bounding-box extent), then jumps
straight to 15m+ with nothing in between. 3.5m sits cleanly in that gap.

This module only detects CLOSE APPROACH (pedestrian within threshold of the
vehicle at some frame) — it does not itself decide "was this a real impact or
a safe near-miss". For collision.csv=True trajectories where this also finds
no close approach, that's conclusive: not a pedestrian collision, relabel it.
For collision.csv=False trajectories where this DOES find a close approach,
that is NOT automatically a missed collision — this dataset is built around
close pedestrian/vehicle near-misses by design, so treat those as flagged
for review, not as confirmed detection failures, without further evidence
(e.g., a sudden vehicle deceleration at that frame).

Usage:
    python detect_collision.py --root_folder data/simulation/ --out results/collision_audit.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

CONTACT_THRESHOLD_M = 3.5
COLS = ["frame", "w_location_x", "w_location_y", "e_location_x", "e_location_y", "ego_vel_ms"]


def parse_args():
    parser = argparse.ArgumentParser(description="Geometric pedestrian-vehicle collision detector.")
    parser.add_argument("--root_folder", type=str, default="data/simulation/")
    parser.add_argument("--threshold_m", type=float, default=CONTACT_THRESHOLD_M)
    parser.add_argument("--out", type=str, default="results/collision_audit.csv")
    parser.add_argument("--limit", type=int, default=None, help="Cap number of trajectories (for a quick test run).")
    return parser.parse_args()


def detect_pedestrian_collision(measurements_csv_path, threshold_m=CONTACT_THRESHOLD_M):
    """
    Scans every frame of one trajectory for the first moment the pedestrian
    and vehicle come within `threshold_m`.

    Returns dict:
        own_collision      : bool — a close approach was found anywhere
        own_collision_frame: int or None — first frame distance < threshold
        own_collision_speed: float or None — ego_vel_ms at that frame
        min_distance_m      : float — closest approach over the whole trajectory
        min_distance_frame  : int — the frame of closest approach
    """
    df = pd.read_csv(measurements_csv_path, usecols=COLS).sort_values("frame").reset_index(drop=True)
    dx = df["w_location_x"] - df["e_location_x"]
    dy = df["w_location_y"] - df["e_location_y"]
    dist = np.hypot(dx, dy)

    min_idx = int(dist.idxmin())
    min_distance_m = float(dist.iloc[min_idx])
    min_distance_frame = int(df["frame"].iloc[min_idx])

    within = dist < threshold_m
    if within.any():
        first_idx = int(np.argmax(within.to_numpy()))  # first True
        own_collision = True
        own_collision_frame = int(df["frame"].iloc[first_idx])
        own_collision_speed = float(df["ego_vel_ms"].iloc[first_idx])
    else:
        own_collision = False
        own_collision_frame = None
        own_collision_speed = None

    return dict(
        own_collision=own_collision,
        own_collision_frame=own_collision_frame,
        own_collision_speed=own_collision_speed,
        min_distance_m=min_distance_m,
        min_distance_frame=min_distance_frame,
    )


def main():
    args = parse_args()

    traj_ids = sorted(
        [d for d in os.listdir(args.root_folder) if d.isdigit()],
        key=lambda x: int(x),
    )
    if args.limit:
        traj_ids = traj_ids[: args.limit]

    rows = []
    for tid in traj_ids:
        meas_path = os.path.join(args.root_folder, tid, "measurments", "measurements.csv")
        coll_path = os.path.join(args.root_folder, tid, "measurments", "collision.csv")
        if not os.path.exists(meas_path):
            continue

        result = detect_pedestrian_collision(meas_path, args.threshold_m)
        result["trajectory_id"] = int(tid)
        result["sim_collision"] = os.path.exists(coll_path)
        rows.append(result)

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Saved audit to: {args.out}")
    print(f"Total trajectories: {len(out_df)}")

    # Confusion matrix vs. the simulator's own collision.csv label.
    both_true = out_df[(out_df.sim_collision) & (out_df.own_collision)]
    sim_only = out_df[(out_df.sim_collision) & (~out_df.own_collision)]
    own_only = out_df[(~out_df.sim_collision) & (out_df.own_collision)]
    both_false = out_df[(~out_df.sim_collision) & (~out_df.own_collision)]

    print(f"\nsim=True,  own=True  (agree, real pedestrian collision):      {len(both_true)}")
    print(f"sim=True,  own=False (false positive -- not a ped collision): {len(sim_only)}")
    print(f"sim=False, own=True  (close approach, flagged for review):    {len(own_only)}")
    print(f"sim=False, own=False (agree, no close approach):              {len(both_false)}")


if __name__ == "__main__":
    main()
