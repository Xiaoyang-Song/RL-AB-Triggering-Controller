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
from .predictor import predict, state_at, predict_risk_flag, MeasurementNoise, measured_state, FRAME_DT
from .injury import InjuryParams, assess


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
    ap.add_argument("--cams", default="windshield,bumper",
                    help="cameras used for sensing, comma list of windshield,bumper,front_left,front_right")
    ap.add_argument("--th_fl", type=float, default=d.cam_fl_vis_threshold, help="front-left camera threshold")
    ap.add_argument("--th_fr", type=float, default=d.cam_fr_vis_threshold, help="front-right camera threshold")
    ap.add_argument("--seen_rule", choices=["all", "any"], default=d.seen_rule,
                    help="pedestrian counts as seen when all / any selected cameras meet their thresholds")
    ap.add_argument("--brake_flag", type=int, default=d.brake_flag)
    ap.add_argument("--corridor_gate", action="store_true", help="enable ref's in_corridor trigger gate")
    ap.add_argument("--ego_length", type=float, default=d.ego.length)
    ap.add_argument("--ego_width", type=float, default=d.ego.width)
    ap.add_argument("--ped_radius", type=float, default=d.ped.radius)
    ap.add_argument("--bus_length", type=float, default=d.bus.length)
    ap.add_argument("--bus_width", type=float, default=d.bus.width)
    # injury model inputs
    ip = InjuryParams()
    ap.add_argument("--height", type=float, default=ip.height)
    ap.add_argument("--sex", choices=["M", "F"], default=ip.sex)
    ap.add_argument("--bmi", type=float, default=ip.bmi)
    ap.add_argument("--age", type=float, default=ip.age)
    ap.add_argument("--vtype", choices=["Sedan", "SUV", "Pickup"], default=ip.vtype)
    ap.add_argument("--vstiffness", type=float, default=ip.vstiffness)
    ap.add_argument("--orientation", type=float, default=ip.orientation)
    ap.add_argument("--offset", type=float, default=ip.offset)
    ap.add_argument("--offset_from_contact", action="store_true",
                    help="use the lateral contact position from the physics as the impact offset")
    ap.add_argument("--ped_speed_mode", choices=["fixed", "scenario"], default=ip.ped_speed_mode,
                    help="pedestrian speed fed to the injury model: fixed (--fixed_ped_speed) or the simulated one")
    ap.add_argument("--fixed_ped_speed", type=float, default=ip.fixed_ped_speed)
    ap.add_argument("--eta", type=float, default=ip.eta, help="moderate-risk band starts at this pjoint")
    ap.add_argument("--high", type=float, default=ip.high, help="high-risk band starts at this pjoint")
    ap.add_argument("--no_injury", action="store_true", help="skip the injury model")
    ap.add_argument("--decisions", type=float, nargs="?", const=0.1, default=None, metavar="DT",
                    help="per-frame risk flags every DT s (default 0.1): print a table and write risk_flags.csv")
    ap.add_argument("--noise", type=float, nargs=4, default=None, metavar=("DX", "DY", "VEGO_KMH", "VPED"),
                    help="1-sigma measurement noise on dx [m], dy [m], ego speed [km/h], pedestrian speed [m/s]")
    ap.add_argument("--seed", type=int, default=1, help="noise seed (one draw per 10 ms frame)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--no_plot", action="store_true")
    return ap


def scenario_from_args(a) -> Scenario:
    sc = Scenario(**{k: getattr(a, k) for k in (
        "velocityv", "velocitww", "actor_distance", "bus_offset", "ped_lateral", "bus_lateral",
        "ped_start_delay", "ttc_threshold", "gforce", "brake_delay_ms", "brake_flag", "corridor_gate",
        "sim_time", "dt", "sensing", "cam1_vis_threshold", "cam4_vis_threshold", "perception_delay_ms")})
    cams = {c.strip() for c in a.cams.split(",") if c.strip()}
    bad = cams - {"windshield", "bumper", "front_left", "front_right"}
    if bad:
        raise SystemExit(f"unknown camera(s): {', '.join(sorted(bad))}")
    sc.use_cam1, sc.use_cam4 = "windshield" in cams, "bumper" in cams and not a.no_cam4
    sc.use_cam_fl, sc.use_cam_fr = "front_left" in cams, "front_right" in cams
    sc.cam_fl_vis_threshold, sc.cam_fr_vis_threshold, sc.seen_rule = a.th_fl, a.th_fr, a.seen_rule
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

    injury = {}
    if not a.no_injury:
        ip = InjuryParams(height=a.height, sex=a.sex, bmi=a.bmi, age=a.age, vtype=a.vtype, vstiffness=a.vstiffness,
                          orientation=a.orientation, offset=a.offset, offset_from_contact=a.offset_from_contact,
                          ped_speed_mode=a.ped_speed_mode, fixed_ped_speed=a.fixed_ped_speed, eta=a.eta, high=a.high)
        injury["simulation"] = assess(sc, res.collision, res.impact_speed_ms, res.contact_point, res.contact_face, ip)
        injury["prediction"] = assess(sc, pred.collision, pred.impact_speed_ms, pred.contact_point, pred.contact_face, ip)
        r = injury["prediction"]
        if r["collision"]:
            note = ""
            if r["out_of_domain"]:
                note += f"  [outside GP training range: {', '.join(r['out_of_domain'])}]"
            if r["frontal_model_caveat"]:
                note += f"  [{r['contact_face']} contact: model assumes a frontal impact]"
            print(f"injury risk  pjoint={r['pjoint']:.4f} ({r['flag'].upper()} risk; bands {ip.eta:g}/{ip.high:g})"
                  f"  head={r['head']:.3f} chest={r['chest']:.3f} femur={r['femur']:.3f} tibia={r['tibia']:.3f}{note}")
        else:
            print("injury risk  0 (no collision, green flag)")

    tag = (f"v{sc.velocityv:g}_w{sc.velocitww:g}_d{sc.actor_distance:g}_ttc{sc.ttc_threshold:g}"
           f"_g{sc.gforce:g}_b{sc.brake_flag}" + ("_sense" if sc.sensing else ""))
    out = a.out or os.path.join(os.path.dirname(__file__), "out", tag)
    os.makedirs(out, exist_ok=True)
    keys = [k for k in asdict(res) if k not in ("scenario", "log")]
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"scenario": sc.to_dict(),
                   "simulation": {k: getattr(res, k) for k in keys},
                   "prediction": asdict(pred),
                   "injury": injury}, f, indent=2, default=float)
    cols = list(res.log)
    with open(os.path.join(out, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        w.writerows(zip(*[res.log[c] for c in cols]))
    if not a.no_plot:
        from .render import save_static, save_gif
        save_static(res, os.path.join(out, "scene.png"))
        if a.gif:
            save_gif(res, os.path.join(out, "demo.gif"))
    if a.decisions is not None and not a.no_injury:
        t_last = pred.t_hit if pred.collision else sc.sim_time
        noise = MeasurementNoise(*a.noise, seed=a.seed) if a.noise else None
        true_flag = injury["prediction"]["flag"]
        rows, k = [], 0
        while k * a.decisions < t_last - 1e-9:
            t = k * a.decisions
            fk = int(round(t / FRAME_DT))          # noise frame index (10 ms grid)
            st = measured_state(state_at(sc, t, pred), fk, noise)
            d = predict_risk_flag(sc, st, ip)
            phase = ("braking" if st.brake_command_at is not None else "ttc-low" if st.ttc_flag_at is not None else "armed")
            rows.append(dict(t=t, dx=st.dx, dy=st.dy, v_ego_kmh=st.v_ego * 3.6, v_ped=st.v_ped, aeb=phase,
                             collision=d["collision"], time_to_impact=d["time_to_impact"], impact_kmh=d["impact_speed_kmh"],
                             pjoint=d["pjoint"], flag=d["flag"], true_flag=true_flag))
            k += 1
        with open(os.path.join(out, "risk_flags.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"risk flags (every {a.decisions:g} s, predicted from each frame's "
              + (f"MEASURED state, noise {a.noise} seed {a.seed}" if noise else "true state") + f"; true flag: {true_flag}):")
        print("   t[s]    dx     dy   v_ego  AEB      | predicted outcome          pjoint | flag")
        for r in rows:
            o = f"hit in {r['time_to_impact']:.3f} s @ {r['impact_kmh']:5.2f}" if r["collision"] else "no collision"
            print(f"  {r['t']:5.2f} {r['dx']:6.2f} {r['dy']:6.2f} {r['v_ego_kmh']:6.1f}  {r['aeb']:8s} | {o:26s} {r['pjoint']:.3f} | {r['flag']}")
    print("outputs ->", out)


if __name__ == "__main__":
    main()
