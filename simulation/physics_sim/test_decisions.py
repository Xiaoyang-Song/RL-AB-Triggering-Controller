"""Every frame's state-only prediction must equal the full-trajectory outcome.

    python -m physics_sim.test_decisions      (from simulation/)
"""
import random

from .test_consistency import random_scenario
from .predictor import predict, state_at, predict_from_state, predict_risk_flag
from .injury import InjuryParams, assess, risk_flag


def main(n=150, frames=12, seed=1):
    rng = random.Random(seed)
    ip = InjuryParams()
    worst_t = worst_v = worst_p = 0.0
    n_frames = mism = 0
    for i in range(n):
        sc = random_scenario(rng)
        g = predict(sc)
        g_risk = assess(sc, g.collision, g.impact_speed_ms, g.contact_point, g.contact_face, ip)["pjoint"]
        t_last = g.t_hit if g.collision else sc.sim_time - 0.5
        for k in range(frames):
            t = t_last * k / frames
            st = state_at(sc, t, g)
            p = predict_from_state(sc, st)
            d = predict_risk_flag(sc, st, ip)
            n_frames += 1
            if p.collision != g.collision or d["flag"] != risk_flag(g.collision, g_risk, ip):
                mism += 1
                print("MISMATCH", i, k, sc, st, p.collision, g.collision)
                continue
            if g.collision:
                worst_t = max(worst_t, abs((p.t_hit + t) - g.t_hit))
                worst_v = max(worst_v, abs(p.impact_speed_kmh - g.impact_speed_kmh))
                worst_p = max(worst_p, abs(d["pjoint"] - g_risk))
    print(f"{n} scenarios x {frames} frames = {n_frames} restarts | mismatches {mism} | "
          f"max |dt_hit| {worst_t:.1e} s | max |dv| {worst_v:.1e} km/h | max |dpjoint| {worst_p:.1e}")


if __name__ == "__main__":
    main()
