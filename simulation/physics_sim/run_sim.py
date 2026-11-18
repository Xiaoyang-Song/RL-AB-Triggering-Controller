"""
CLI for the pure-physics AEB simulation (CARLA-free re-implementation of
simulation/ref/SD4_v3_patched_v2.py).

    cd simulation
    python -m physics_sim.run_sim                          # defaults: 50 km/h, 1.6 m/s, 30 m, TTC 1000 ms, 0.7 g
    python -m physics_sim.run_sim --velocityv 60 --actor_distance 35 --gif
    python -m physics_sim.run_sim --brake_flag 0           # no-AEB baseline
    python -m physics_sim.run_sim --sensing                # AEB needs TTC<=thr AND ped seen

Outputs (in --out, default simulation/physics_sim/out/<tag>/):
    summary.json     scenario + simulator result + closed-form prediction
    trajectory.csv   1 ms log (t, ego_x, ego_v, ped_x, ped_y, gap_eff, ttc_live, ttc, braking, clearance, vis)
    scene.png        static dashboard (snapshot at impact / end)
    demo.gif         animation (with --gif)
"""
import argparse
import csv
import json
import os
from dataclasses import asdict

from .scenario import Scenario
from .engine import simulate
from .predictor import predict


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Scenario()
    for name in ("velocityv", "velocitww", "actor_distance", "bus_offset", "ped_lateral", "bus_lateral",
                 "ped_start_delay", "ttc_threshold", "gforce", "brake_delay_ms", "sim_time", "dt",
                 "cam1_vis_threshold", "cam4_vis_threshold", "perception_delay_ms"):
        ap.add_argument(f"--{name}", type=float, default=getattr(d, name))
    ap.add_argument("--sensing", action="store_true",
                    help="AEB requires the pedestrian to be seen (line of sight past the bus)")
    ap.add_argument("--no_cam4", action="store_true", help="disable the bumper camera")
    ap.add_argument("--brake_flag", type=int, default=d.brake_flag)
    ap.add_argument("--corridor_gate", action="store_true", help="enable ref's in_corridor trigger gate")
    ap.add_argument("--ego_length", type=float, default=d.ego.length)
    ap.add_argument("--ego_width", type=float, default=d.ego.width)
    ap.add_argument("--ped_radius", type=float, default=d.ped.radius)
    ap.add_argument("--bus_length", type=float, default=d.bus.length)
    ap.add_argument("--bus_width", type=float, default=d.bus.width)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--no_plot", action="store_true")
    return ap


def scenario_from_args(a) -> Scenario:
    sc = Scenario(**{k: getattr(a, k) for k in (
        "velocityv", "velocitww", "actor_distance", "bus_offset", "ped_lateral", "bus_lateral",
        "ped_start_delay", "ttc_threshold", "gforce", "brake_delay_ms", "brake_flag", "corridor_gate",
        "sim_time", "dt", "sensing", "cam1_vis_threshold", "cam4_vis_threshold", "perception_delay_ms")})
    sc.use_cam4 = not a.no_cam4
    sc.ego.length, sc.ego.width = a.ego_length, a.ego_width
    sc.ped.radius = a.ped_radius
    sc.bus.length, sc.bus.width = a.bus_length, a.bus_width
    return sc


def main():
    a = build_parser().parse_args()
    sc = scenario_from_args(a)
    res = simulate(sc)
    pred = predict(sc)
    print(res.summary())
    print(f"closed-form  collision={pred.collision}"
          + (f"  t_trigger={pred.t_trigger*1000:.1f} ms" if pred.t_trigger is not None else "  no trigger")
          + (f"  t_hit={pred.t_hit*1000:.1f} ms  impact={pred.impact_speed_kmh:.3f} km/h" if pred.collision else ""))

    tag = (f"v{sc.velocityv:g}_w{sc.velocitww:g}_d{sc.actor_distance:g}_ttc{sc.ttc_threshold:g}"
           f"_g{sc.gforce:g}_b{sc.brake_flag}" + ("_sense" if sc.sensing else ""))
    out = a.out or os.path.join(os.path.dirname(__file__), "out", tag)
    os.makedirs(out, exist_ok=True)
    keys = [k for k in asdict(res) if k not in ("scenario", "log")]
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"scenario": sc.to_dict(),
                   "simulation": {k: getattr(res, k) for k in keys},
                   "prediction": asdict(pred)}, f, indent=2, default=float)
    cols = list(res.log)
    with open(os.path.join(out, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        w.writerows(zip(*[res.log[c] for c in cols]))
    if not a.no_plot:
        from .render import save_static, save_gif
        save_static(res, os.path.join(out, "scene.png"))
        if a.gif:
            save_gif(res, os.path.join(out, "demo.gif"))
    print("outputs ->", out)


if __name__ == "__main__":
    main()
