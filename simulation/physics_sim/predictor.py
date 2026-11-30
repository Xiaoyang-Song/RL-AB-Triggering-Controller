"""
Closed-form (no time stepping) collision detector + impact-speed predictor.

Given only the initial scenario, it returns whether the ego will hit the
pedestrian and at what speed, by:

1. AEB trigger time, exactly.  Before braking v_ego = v0 is constant, so
        TTC(t) = gap0/v0 - t          ->  t* = gap0/v0 - T_thr
   (clamped at 0).  With the optional corridor gate, the predicted lateral
   offset y + v_y*TTC is piecewise constant (it only changes when the
   pedestrian starts/stops), so the trigger is the first phase start >= t*
   where the gate passes.
2. Piecewise-polynomial motion.  Between breakpoints {ped start, brake onset,
   ego stop, ped stop} the ego x(t) is quadratic and the ped y(t) linear.
3. First contact = smallest real root, over all phases, of the contact
   features of a circle vs an axis-aligned box:
       front/rear faces   x_p -/+ r = x_e +/- L/2      (quadratic)
       side faces         y_p -/+ r = +/- W/2          (linear)
       4 corners          |p - corner(t)|^2 = r^2      (quartic)
   A root counts only if the exact signed distance there is ~0 (i.e. the
   contact point really lies on that feature).
   With sensing=True the brake instant is max(t_ttc, t_seen + delay), where
   t_seen is the first instant the pedestrian is seen (line of sight past the
   bus) on the no-brake trajectories - exact up to bisection precision, and
   valid because the ego cannot brake before it has seen the pedestrian.
4. Impact speed = ego speed at the contact time (plus relative / normal
   closing speed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.polynomial import polynomial as P

from .scenario import Scenario, signed_dist_circle_box, first_seen_time


@dataclass
class Prediction:
    collision: bool
    t_trigger: Optional[float]
    t_brake: Optional[float]
    t_hit: Optional[float]
    impact_speed_ms: Optional[float]
    impact_speed_kmh: Optional[float]
    rel_speed_ms: Optional[float] = None
    normal_closing_speed_ms: Optional[float] = None
    contact_face: Optional[str] = None
    contact_point: Optional[tuple] = None
    gap_at_trigger: Optional[float] = None
    speed_at_trigger_kmh: Optional[float] = None
    t_ttc_flag: Optional[float] = None
    t_seen: Optional[float] = None


class Kinematics:
    """Exact closed-form trajectories for a given trigger time."""

    def __init__(self, sc: Scenario, t_brake: Optional[float]):
        self.sc = sc
        self.v0, self.a = sc.v0, sc.decel
        self.tb = math.inf if t_brake is None else t_brake
        self.t_es = self.tb + (self.v0 / self.a if self.a > 0 else math.inf)   # ego stop
        self.t_ps = sc.ped_start_delay
        vp = sc.velocitww
        self.t_pe = (self.t_ps + (sc.ped_lateral - sc.ped_stop_y) / vp
                     if vp > 0 and sc.ped_lateral > sc.ped_stop_y else math.inf)

    def ego(self, t):
        """(x, v, a) of ego centre at time t."""
        v0, a, tb = self.v0, self.a, self.tb
        if t <= tb:
            return v0 * t, v0, 0.0
        xb = v0 * tb
        if t >= self.t_es:
            return xb + v0 * v0 / (2 * a), 0.0, 0.0
        s = t - tb
        return xb + v0 * s - 0.5 * a * s * s, v0 - a * s, -a

    def ped(self, t):
        """(y, vy) of pedestrian at time t (x is constant)."""
        sc = self.sc
        if t <= self.t_ps:
            return sc.ped_lateral, 0.0
        if t >= self.t_pe:
            return sc.ped_stop_y, 0.0
        return sc.ped_lateral - sc.velocitww * (t - self.t_ps), -sc.velocitww

    def breakpoints(self, t_end):
        bps = {0.0, t_end}
        for b in (self.t_ps, self.tb, self.t_es, self.t_pe):
            if 0.0 < b < t_end:
                bps.add(b)
        return sorted(bps)


def trigger_time(sc: Scenario) -> Optional[float]:
    if sc.brake_flag != 1 or sc.v0 <= 0.1:
        return None
    gap0 = sc.actor_distance - (sc.ego.half_l + sc.ped.radius)
    if gap0 <= 0:
        return None
    t_star = max(0.0, gap0 / sc.v0 - sc.ttc_threshold / 1000.0)
    t_gap0 = gap0 / sc.v0                 # gap_eff reaches 0 (trigger requires gap > 0)
    if not sc.corridor_gate:
        return t_star if t_star < t_gap0 else None
    kin = Kinematics(sc, None)
    band = sc.ego.half_w + sc.ped.radius + 0.2
    # predicted lateral at TTC is constant inside each ped phase
    for t0 in sorted({t_star, *[b for b in (kin.t_ps, kin.t_pe) if t_star < b < t_gap0]}):
        tm = t0 + 1e-9
        y, vy = kin.ped(tm)
        ttc = (gap0 - sc.v0 * t0) / sc.v0
        if abs(y + vy * ttc) <= band:
            return t0
    return None


def _contact_roots(sc: Scenario, kin: Kinematics, t0: float, t1: float):
    """Candidate contact times in [t0, t1] (polynomial roots, local time)."""
    hl, hw, r = sc.ego.half_l, sc.ego.half_w, sc.ped.radius
    xp = sc.actor_distance
    tm = 0.5 * (t0 + t1)
    # ego x(t0+s) = ex0 + ev0 s + 0.5 ea s^2 (ea evaluated mid-phase)
    ex0, ev0, _ = kin.ego(t0)
    ea = kin.ego(tm)[2]
    py0, _ = kin.ped(t0)
    pvy = kin.ped(tm)[1]
    X = np.array([ex0, ev0, 0.5 * ea])              # ego centre x(s)
    Y = np.array([py0, pvy])                         # ped y(s)
    polys = [
        P.polysub([xp - r - hl], X),                 # front face
        P.polysub([xp + r + hl], X),                 # rear face
        P.polysub(Y, [r + hw]),                      # near(+y) side
        P.polyadd(Y, [r + hw]),                      # far(-y) side
    ]
    for sx in (+1, -1):
        for sy in (+1, -1):
            dx = P.polysub([xp - sx * hl], X)
            dy = P.polysub(Y, [sy * hw])
            polys.append(P.polysub(P.polyadd(P.polymul(dx, dx), P.polymul(dy, dy)), [r * r]))
    L = t1 - t0
    out = []
    for c in polys:
        c = np.trim_zeros(np.asarray(c, float), "b")
        if c.size <= 1:
            continue
        for z in P.polyroots(c):
            if abs(z.imag) < 1e-7 and -1e-9 <= z.real <= L + 1e-9:
                out.append(t0 + min(max(z.real, 0.0), L))
    return out


def predict(sc: Scenario, t_end: Optional[float] = None) -> Prediction:
    t_end = sc.sim_time if t_end is None else t_end
    t_ttc = trigger_time(sc)
    t_seen = None
    if t_ttc is not None and t_ttc > t_end:
        t_ttc = None
    t_trig = t_ttc
    if sc.sensing:
        k0 = Kinematics(sc, None)
        t_seen = first_seen_time(sc, lambda t: k0.ego(t)[0], lambda t: k0.ped(t)[0], t_end)
        if t_ttc is not None:
            t_trig = None if t_seen is None else max(t_ttc, t_seen + sc.perception_delay_ms / 1000.0)
            if t_trig is not None and t_trig > t_end:
                t_trig = None
    t_brake = None if t_trig is None else t_trig + sc.brake_delay_ms / 1000.0
    kin = Kinematics(sc, t_brake)
    hl, hw, r = sc.ego.half_l, sc.ego.half_w, sc.ped.radius
    xp = sc.actor_distance

    def clearance(t):
        return signed_dist_circle_box(xp, kin.ped(t)[0], r, kin.ego(t)[0], 0.0, hl, hw)

    t_hit = 0.0 if clearance(0.0)[0] <= 0 else None
    if t_hit is None:
        bps = kin.breakpoints(t_end)
        for t0, t1 in zip(bps[:-1], bps[1:]):
            cands = sorted(t for t in _contact_roots(sc, kin, t0, t1) if abs(clearance(t)[0]) < 1e-6)
            if cands:
                t_hit = cands[0]
                break

    # contact before the trigger instant -> AEB never fires (same as simulator)
    if t_hit is not None and t_trig is not None and t_hit < t_trig:
        t_trig = t_brake = None

    pred = Prediction(collision=t_hit is not None, t_trigger=t_trig, t_brake=t_brake,
                      t_hit=t_hit, impact_speed_ms=None, impact_speed_kmh=None,
                      t_ttc_flag=t_ttc, t_seen=t_seen)
    if t_trig is not None:
        gap0 = xp - (hl + r)
        pred.gap_at_trigger = gap0 - sc.v0 * t_trig
        pred.speed_at_trigger_kmh = sc.v0 * 3.6
    if t_hit is not None:
        ex, ev, _ = kin.ego(t_hit)
        py, pvy = kin.ped(t_hit)
        _, (nx, ny) = signed_dist_circle_box(xp, py, r, ex, 0.0, hl, hw)
        pred.impact_speed_ms, pred.impact_speed_kmh = ev, ev * 3.6
        pred.rel_speed_ms = math.hypot(ev, -pvy)
        pred.normal_closing_speed_ms = ev * nx - pvy * ny
        pred.contact_point = (xp - nx * r, py - ny * r)
        if abs(nx) > 0.999 and abs(ny) < 1e-3:
            pred.contact_face = "front" if nx > 0 else "rear"
        elif abs(ny) > 0.999 and abs(nx) < 1e-3:
            pred.contact_face = "side"
        else:
            pred.contact_face = "corner"
    return pred
