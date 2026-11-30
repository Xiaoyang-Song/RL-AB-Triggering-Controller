"""
One-off (compute node): extract the GP *mean* parameters from GP_pred/GP_*.json
(~1.2 GB, mostly Sigma_chol/Sigmainv which predict_injury never uses) into
simulation/physics_sim/injury_gp.json, then verify physics_sim.injury against
the original GP_pred/ford_ped_backend_single.py on random inputs.

    sbatch simulation/physics_sim/tools/extract_injury_gp.sbatch
"""
import json
import os
import random
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "simulation"))
import numpy as np

METRICS = ("hic", "lacc", "ln", "racc", "rn", "sternum")
OUT = os.path.join(ROOT, "simulation", "physics_sim", "injury_gp.json")
SIG = 12  # significant digits kept


def r(v):
    return float(f"{v:.{SIG}g}")


def extract():
    out = {"meta": {"source": "GP_pred/GP_*.json (mean-only extraction)", "significant_digits": SIG,
                    "model_index": "vehicle_type*2 + (sex=='F'); Sedan 0, SUV 1, Pickup 2",
                    "inputs": ["height", "bmi", "offset", "orientation-90", "v_ped_kmh", "v_ego_kmh", "stiffness"]},
           "models": {}, "domain": {}}
    for m in METRICS:
        t0 = time.time()
        with open(f"GP_pred/GP_{m}.json") as f:
            raw = json.load(f)
        lst = []
        for k, item in enumerate(raw):
            if not item:
                lst.append(None)
                continue
            X = np.array([list(d.values()) for d in item["Xrescaled"]], float)
            xo, xs = np.asarray(item["xoffset"], float), np.asarray(item["xscale"], float)
            lst.append({
                "xoffset": [r(v) for v in xo], "xscale": [r(v) for v in xs],
                "Xrescaled": [[r(v) for v in row] for row in X],
                "thetaMAP": [r(v) for v in item["thetaMAP"]],
                "mu": [r(v) for v in np.ravel(item["mu"])],
                "pw": [r(v) for v in np.ravel(item["pw"])],
            })
            Xo = X * xs + xo
            dom = out["domain"].setdefault(str(k), {"min": Xo.min(0).tolist(), "max": Xo.max(0).tolist()})
            dom["min"] = np.minimum(dom["min"], Xo.min(0)).tolist()
            dom["max"] = np.maximum(dom["max"], Xo.max(0)).tolist()
            if m == "hic":
                print(f"  {m}[{k}] n={X.shape[0]} keys={list(item['Xrescaled'][0].keys())}")
        out["models"][m] = lst
        del raw
        print(f"{m}: {len(lst)} models, {time.time() - t0:.1f}s", flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB)")
    for k, d in sorted(out["domain"].items()):
        print(f"domain model {k}: " + ", ".join(f"{n}[{lo:.3g},{hi:.3g}]" for n, lo, hi in
                                                 zip(out["meta"]["inputs"], d["min"], d["max"])))
    return out


def verify(out, n=400):
    sys.path.insert(0, os.path.join(ROOT, "GP_pred"))
    from ford_ped_backend_single import ford_ped_calc_service, pjoint   # loads the full 1.2 GB set
    from physics_sim.injury import InjuryModel, InjuryParams
    svc, mdl = ford_ped_calc_service(), InjuryModel(OUT)
    rng = random.Random(0)
    worst = dict(pjoint=0.0, head=0.0, chest=0.0, femur=0.0, tibia=0.0)
    for i in range(n):
        vtype, sex = rng.choice(["Sedan", "SUV", "Pickup"]), rng.choice(["M", "F"])
        d = out["domain"][str(InjuryModel.model_index(vtype, sex))]
        u = lambda j: rng.uniform(d["min"][j], d["max"][j])
        p = InjuryParams(height=u(0), bmi=u(1), offset=u(2), orientation=u(3) + 90, vstiffness=u(6),
                         sex=sex, vtype=vtype, age=rng.uniform(15, 85))
        v_ped, v_ego = u(4), (u(5) if i % 4 else rng.uniform(0, 15))   # also probe low impact speeds
        ref = svc.predict_injury(np.array([0, p.height, p.sex, p.bmi, p.offset, p.orientation, v_ped,
                                           p.vstiffness, p.vtype, p.age, v_ego], dtype=object))
        mine = mdl.predict(v_ego, v_ped, p)
        for k, a, b in zip(("head", "chest", "femur", "tibia"), ref, (mine["head"], mine["chest"], mine["femur"], mine["tibia"])):
            worst[k] = max(worst[k], abs(float(a) - b))
        worst["pjoint"] = max(worst["pjoint"], abs(float(pjoint(ref)) - mine["pjoint"]))
    print(f"verify {n} random inputs, max |original - extracted|: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    # pipeline defaults, impact-speed sweep
    p = InjuryParams()
    print("pipeline defaults (F, 1.65 m, BMI 27.13, age 30, SUV, v_ped 1.2 m/s): v_ego km/h -> pjoint (orig / extracted)")
    for v in (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70):
        ref = pjoint(svc.predict_injury(np.array([0, 1.65, "F", 27.13, 0.0, -90.0, 4.32, 0.956, "SUV", 30.0, v], dtype=object)))
        print(f"  {v:3d}: {float(ref):.6f} / {mdl.predict(v, 4.32, p)['pjoint']:.6f}")


if __name__ == "__main__":
    verify(extract())
