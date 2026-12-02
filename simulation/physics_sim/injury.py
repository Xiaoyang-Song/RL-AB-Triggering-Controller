"""
Pedestrian injury risk from the Ford GP surrogate (GP_pred/ford_ped_backend_single.py),
re-implemented WITHOUT the 1.2 GB parameter files.

predict_injury() in the original only uses the GP posterior MEAN:
    yhat(x) = sum_i  w_i * prod_d exp(-(|x~_d - X_id| / e^{3 th_2d})^{a_d})  + mu,
    x~ = (x - xoffset) / xscale,   a_d = 1 + (th_{2d+1} + 1)/2 * 0.95
which needs only Xrescaled (n x 7), pw (n), thetaMAP (14), xoffset/xscale (7), mu.
The huge Sigma_chol / Sigmainv matrices are only used for the predictive
variance, which predict_injury() never reads.  extract_injury_gp.py dumps the
mean-only parameters to injury_gp.json (a few MB) and verifies this module
against the original on random inputs.

Inputs (same order / units as the original):
    GP input x = [height m, BMI, offset m, orientation-90 deg, v_ped km/h, v_ego km/h, stiffness]
    model index = vehicle_type * 2 + (1 if sex == 'F' else 0),  Sedan 0 / SUV 1 / Pickup 2
Outputs: P(head), P(chest), P(femur), P(tibia) and pjoint = 1 - prod(1 - p).
Risk flags: "none" (no collision), "low" (pjoint < eta = 0.2), "moderate" (eta..high), "high" (>= high = 0.5).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

VEHICLE_TYPES = {"Sedan": 0, "SUV": 1, "Pickup": 2}
METRICS = ("hic", "lacc", "ln", "racc", "rn", "sternum")      # pelvis is computed upstream but unused in pjoint
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "injury_gp.json")


@dataclass
class InjuryParams:
    """Default injury-model inputs.  Same as data/transform_reward_corrected.py except the impact
    orientation: 0 deg here (inside the GP training range -45..45), -90 there (outside it)."""
    height: float = 1.65          # m
    sex: str = "F"                # "M" / "F"
    bmi: float = 27.13
    age: float = 30.0             # years
    vtype: str = "SUV"            # Sedan / SUV / Pickup
    vstiffness: float = 0.956
    orientation: float = 0.0      # deg; the GP sees orientation - 90 (trained on -135..-45)
    offset: float = 0.0           # m, lateral impact location
    offset_from_contact: bool = False   # True: use lateral contact position from the physics
    ped_speed_mode: str = "fixed"       # "fixed" (fixed_ped_speed) or "scenario" (simulated walking speed)
    fixed_ped_speed: float = 1.2  # m/s
    eta: float = 0.2              # moderate-risk band starts here (pjoint)
    high: float = 0.5             # high-risk band starts here (pjoint)

    def to_dict(self):
        return asdict(self)


def _norm_cdf(x, loc, scale):
    return 0.5 * math.erfc(-(x - loc) / (scale * math.sqrt(2.0)))


class InjuryModel:
    def __init__(self, path: str = DEFAULT_PATH):
        with open(path) as f:
            raw = json.load(f)
        self.meta = raw.get("meta", {})
        self.gp = {}
        for m in METRICS:
            models = []
            for item in raw["models"][m]:
                if item is None:
                    models.append(None)
                    continue
                th = np.asarray(item["thetaMAP"], float)
                models.append(dict(
                    xoffset=np.asarray(item["xoffset"], float),
                    xscale=np.asarray(item["xscale"], float),
                    X=np.asarray(item["Xrescaled"], float),
                    pw=np.asarray(item["pw"], float).reshape(-1),
                    mu=float(np.asarray(item["mu"], float).reshape(-1)[0]),
                    ls=np.exp(3.0 * th[0::2]),
                    alpha=1.0 + (th[1::2] + 1.0) / 2.0 * (1.95 - 1.0),
                ))
            self.gp[m] = models
        self.domain = raw.get("domain", {})

    # ---- GP posterior mean ----------------------------------------------------
    def gp_mean(self, metric: str, idx: int, x) -> float:
        g = self.gp[metric][idx]
        xs = (np.asarray(x, float) - g["xoffset"]) / g["xscale"]
        h = np.abs(xs[None, :] - g["X"]) / g["ls"][None, :]
        C = np.exp(-np.sum(h ** g["alpha"][None, :], axis=1))   # prod_d exp(-h_d^a_d)
        return float(C @ g["pw"] + g["mu"])

    @staticmethod
    def model_index(vtype: str, sex: str) -> int:
        return VEHICLE_TYPES[vtype] * 2 + (1 if sex == "F" else 0)

    def predict(self, v_ego_kmh, v_ped_kmh, p: InjuryParams, offset: Optional[float] = None):
        """Same arithmetic as ford_ped_calc_service.predict_injury + pjoint."""
        off = p.offset if offset is None else offset
        x = np.array([p.height, p.bmi, off, p.orientation - 90.0, v_ped_kmh, v_ego_kmh, p.vstiffness], float)
        i = self.model_index(p.vtype, p.sex)
        y = {m: self.gp_mean(m, i, x) for m in METRICS}
        weight = p.height ** 2 * p.bmi
        tti = 1.4 * p.age + math.exp(y["sternum"]) * 0.101972 * weight / 75
        head = _norm_cdf(y["hic"], 7.5, 0.25)
        chest = 1 / (1 + math.exp(7.2448 - 0.048657 * tti))
        lfemur = 1 / (1 + math.exp(18.956 - (1.987 * math.exp(y["ln"]) / 1000)))
        rfemur = 1 / (1 + math.exp(18.956 - (1.987 * math.exp(y["rn"]) / 1000)))
        ltibi = _norm_cdf(math.log(math.exp(y["lacc"]) * 0.101972 * 10), 7.8, 0.28)
        rtibi = _norm_cdf(math.log(math.exp(y["racc"]) * 0.101972 * 10), 7.8, 0.28)
        ir = np.array([head, chest, max(lfemur, rfemur), max(ltibi, rtibi)])
        return dict(head=ir[0], chest=ir[1], femur=ir[2], tibia=ir[3],
                    pjoint=float(1 - np.prod(1 - ir)), x=x.tolist(), model_index=i)

    def out_of_domain(self, x, idx):
        """Names of GP inputs outside the training range (the GP reverts toward its mean there)."""
        d = self.domain.get(str(idx))
        if not d:
            return []
        names = ["height", "bmi", "offset", "orientation-90", "v_ped_kmh", "v_ego_kmh", "stiffness"]
        return [n for n, v, lo, hi in zip(names, x, d["min"], d["max"]) if v < lo - 1e-9 or v > hi + 1e-9]


_MODEL = None


def get_model(path: str = DEFAULT_PATH) -> InjuryModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = InjuryModel(path)
    return _MODEL


def risk_flag(collision: bool, pjoint: Optional[float], p: Optional[InjuryParams] = None) -> str:
    """none / low / moderate / high."""
    p = p or InjuryParams()
    if not collision:
        return "none"
    hi = max(p.eta, p.high)
    return "high" if pjoint >= hi else "moderate" if pjoint >= p.eta else "low"


def assess(sc, collision: bool, impact_speed_ms: Optional[float], contact_point=None,
           face: Optional[str] = None, p: Optional[InjuryParams] = None, model: Optional[InjuryModel] = None):
    """Injury risk for one scenario outcome (simulator SimResult or predictor Prediction)."""
    p = p or InjuryParams()
    if not collision:
        return dict(collision=False, pjoint=0.0, flag="none", head=0.0, chest=0.0, femur=0.0, tibia=0.0,
                    params=p.to_dict())
    m = model or get_model()
    v_ped_kmh = (p.fixed_ped_speed if p.ped_speed_mode == "fixed" else sc.velocitww) * 3.6
    off = contact_point[1] if (p.offset_from_contact and contact_point is not None) else None
    r = m.predict(impact_speed_ms * 3.6, v_ped_kmh, p, offset=off)
    r.update(collision=True, flag=risk_flag(True, r["pjoint"], p), contact_face=face,
             out_of_domain=m.out_of_domain(r["x"], r["model_index"]),
             frontal_model_caveat=face in ("side", "rear"), params=p.to_dict())
    return r
