"""Cross-check: time-stepping simulator vs closed-form predictor on random scenarios.

    python -m physics_sim.test_consistency      (from simulation/)
"""
import random

from .scenario import Scenario
from .engine import simulate
from .predictor import predict


def random_scenario(rng):
    return Scenario(
        velocityv=rng.uniform(10, 90), velocitww=rng.uniform(0.5, 4.0),
        actor_distance=rng.uniform(8, 60), bus_offset=rng.uniform(2.5, 6),
        ped_start_delay=rng.choice([0.0, rng.uniform(0, 1.5)]),
        ttc_threshold=rng.choice([1000.0, rng.uniform(200, 2500)]),
        gforce=rng.choice([0.7, rng.uniform(0.3, 1.0)]),
        brake_delay_ms=rng.choice([0.0, rng.uniform(0, 300)]),
        brake_flag=rng.choice([1, 1, 1, 0]),
        corridor_gate=rng.choice([False, True]),
        sensing=rng.choice([False, True]),
        use_cam4=rng.choice([True, False]),
        use_cam1=rng.choice([True, True, False]),
        use_cam_fl=rng.choice([False, True]), cam_fl_vis_threshold=rng.uniform(0.1, 1.0),
        use_cam_fr=rng.choice([False, True]), cam_fr_vis_threshold=rng.uniform(0.1, 1.0),
        seen_rule=rng.choice(["all", "any"]),
        perception_delay_ms=rng.choice([0.0, rng.uniform(0, 300)]),
        bus_lateral=rng.choice([3.2, rng.uniform(2.6, 3.6)]),
        sim_time=8.0,
    )


def main(n=300, seed=0):
    rng = random.Random(seed)
    worst_t = worst_v = 0.0
    n_col = n_sense_trig = 0
    faces = {}
    for i in range(n):
        sc = random_scenario(rng)
        s = simulate(sc, record=False, record_visibility=False)
        p = predict(sc)
        if sc.sensing and s.t_first_visible is not None and p.t_seen is not None and not s.collision:
            assert abs(s.t_first_visible - p.t_seen) < 1e-9, (i, s.t_first_visible, p.t_seen)
        assert s.collision == p.collision, (i, sc, s.summary(), p)
        assert (s.t_trigger is None) == (p.t_trigger is None), (i, sc, s.t_trigger, p.t_trigger)
        if s.t_trigger is not None:
            n_sense_trig += sc.sensing
            assert abs(s.t_trigger - p.t_trigger) < 1e-9, (i, s.t_trigger, p.t_trigger)
        if s.collision:
            n_col += 1
            faces[s.contact_face] = faces.get(s.contact_face, 0) + 1
            assert s.contact_face == p.contact_face, (i, s.contact_face, p.contact_face)
            worst_t = max(worst_t, abs(s.t_hit - p.t_hit))
            worst_v = max(worst_v, abs(s.impact_speed_kmh - p.impact_speed_kmh))
    print(f"{n} scenarios OK | sensing-gated triggers {n_sense_trig} | collisions {n_col} {faces} | max |dt_hit| {worst_t:.2e} s | "
          f"max |dv_impact| {worst_v:.2e} km/h")


if __name__ == "__main__":
    main()
