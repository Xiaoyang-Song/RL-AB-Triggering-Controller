"""
Deterministic time-stepping simulator (no CARLA).

Physics rules
-------------
* Ego: point-mass longitudinal model.  Constant speed v0 until the brake is
  applied, then constant deceleration a = gforce * g until v = 0.
* Pedestrian: constant velocity (0, -velocitww) after `ped_start_delay`;
  stops once it is `ped_stop_margin` past the far side of the ego lane (ref
  behaviour), or at impact.
* AEB: TTC is computed exactly as in the ref script
      gap_eff = (x_ped - x_ego) - (EGO_HALF_L + PED_R)
      TTC     = 1000 * gap_eff / max(v_close, 0.1)   [ms]
  A TTC flag latches the instant TTC <= ttc_threshold (and gap_eff > 0, plus
  the optional ref 'in_corridor' gate).
    - sensing=False: the brake is commanded at that instant ("anyway").
    - sensing=True : the pedestrian must also have been seen (latched,
      line-of-sight past the bus, see scenario.is_seen); the brake is
      commanded at max(t_ttc, t_seen + perception_delay).  The instant of
      first sight is located by bisection inside the step (exact).
* Collision: ego is an AABB, pedestrian a circle.  Contact = signed distance
  <= 0.  The contact instant is located by bisection on the exact
  (closed-form) motion inside the step, so results are independent of dt.

Each step of length dt is split at every discrete event (trigger, brake onset,
ego stop, pedestrian start/stop) so the integration is exact, not Euler.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict

from .scenario import Scenario, signed_dist_circle_box, visible_fraction, bumper_fraction, is_seen, camera_fraction, cameras

INF = float("inf")


@dataclass
class State:
    t: float = 0.0
    ego_x: float = 0.0
    ego_v: float = 0.0
    ego_a: float = 0.0            # 0 or -decel
    ped_x: float = 0.0
    ped_y: float = 0.0
    ped_vy: float = 0.0
    walking: bool = False
    ttc_flag: bool = False
    triggered: bool = False
    braking: bool = False
    hit: bool = False


@dataclass
class SimResult:
    scenario: Scenario
    collision: bool = False
    t_hit: Optional[float] = None
    impact_speed_ms: Optional[float] = None       # ego speed at contact
    impact_speed_kmh: Optional[float] = None
    rel_speed_ms: Optional[float] = None          # |v_ego - v_ped|
    normal_closing_speed_ms: Optional[float] = None
    contact_face: Optional[str] = None            # front / side / corner / rear
    contact_point: Optional[tuple] = None
    t_trigger: Optional[float] = None
    ttc_at_trigger_ms: Optional[float] = None
    gap_at_trigger: Optional[float] = None
    speed_at_trigger_kmh: Optional[float] = None
    t_brake: Optional[float] = None
    t_first_visible: Optional[float] = None       # first "seen" (sensor rule), exact
    t_ttc_flag: Optional[float] = None            # TTC <= threshold first reached
    ego_stop_x: Optional[float] = None
    t_ego_stop: Optional[float] = None
    min_clearance: float = INF                    # min signed distance (no-collision margin)
    log: Dict[str, list] = field(default_factory=dict)

    def summary(self) -> str:
        s = self.scenario
        lines = [
            f"ego {s.velocityv:.1f} km/h | ped {s.velocitww:.2f} m/s | actor_distance {s.actor_distance:.1f} m"
            f" | TTC thr {s.ttc_threshold:.0f} ms | {s.gforce:.2f} g | trigger: {'TTC+sensing' if s.sensing else 'TTC only'}",
        ]
        if self.t_trigger is not None:
            lines.append(f"AEB trigger  t={self.t_trigger*1000:8.1f} ms  TTC={self.ttc_at_trigger_ms:.1f} ms"
                         f"  gap={self.gap_at_trigger:.3f} m  v={self.speed_at_trigger_kmh:.2f} km/h")
        else:
            lines.append("AEB trigger  never")
        if self.t_first_visible is not None:
            role = "AEB gate" if s.sensing else "info only"
            rule = f" {s.seen_rule} of: " + ", ".join(f"{c[0]}>={c[3]:.2f}" for c in cameras(s))
            lines.append(f"ped seen     t={self.t_first_visible*1000:8.1f} ms ({rule}; {role})")
        elif s.sensing:
            lines.append("ped seen     never -> AEB cannot fire")
        if self.collision:
            lines.append(f"COLLISION    t={self.t_hit*1000:8.1f} ms  face={self.contact_face}"
                         f"  impact speed={self.impact_speed_kmh:.3f} km/h ({self.impact_speed_ms:.3f} m/s)"
                         f"  rel={self.rel_speed_ms:.3f} m/s  normal={self.normal_closing_speed_ms:.3f} m/s")
        else:
            lines.append(f"NO COLLISION min clearance={self.min_clearance:.3f} m")
        if self.ego_stop_x is not None:
            lines.append(f"ego stopped  t={self.t_ego_stop*1000:8.1f} ms at x={self.ego_stop_x:.3f} m")
        return "\n".join(lines)


class Simulator:
    def __init__(self, sc: Scenario, record: bool = True, record_visibility: bool = True):
        self.sc = sc
        self.record = record
        self.record_vis = record_visibility
        self.res = SimResult(scenario=sc)
        st = State()
        st.ego_v = sc.v0
        st.ped_x, st.ped_y = sc.ped_xy0
        st.walking = sc.ped_start_delay <= 0
        st.ped_vy = -sc.velocitww if st.walking else 0.0
        self.st = st
        self.ttc_frozen = None
        self.t_brake_cmd = INF
        self.push = False
        self.t_seen = None
        self.track_seen = sc.sensing or record_visibility
        self.log = {k: [] for k in ("t", "ego_x", "ego_v", "ped_x", "ped_y", "gap_eff",
                                    "ttc_live", "ttc", "braking", "clearance", "vis", "vis4", "vis_fl", "vis_fr", "seen")}

    # ---- helpers ------------------------------------------------------------
    def gap_eff(self, st):
        return (st.ped_x - st.ego_x) - (self.sc.ego.half_l + self.sc.ped.radius)

    def ttc_ms(self, st):
        return 1000.0 * self.gap_eff(st) / max(st.ego_v, 0.1)   # ped has no x-velocity

    def clearance(self, st):
        e = self.sc.ego
        return signed_dist_circle_box(st.ped_x, st.ped_y, self.sc.ped.radius,
                                      st.ego_x, 0.0, e.half_l, e.half_w)

    def corridor_ok(self, st):
        if not self.sc.corridor_gate:
            return True
        lat_at_ttc = st.ped_y + st.ped_vy * self.ttc_ms(st) / 1000.0
        return abs(lat_at_ttc) <= self.sc.ego.half_w + self.sc.ped.radius + 0.2

    @staticmethod
    def propagate(st: State, s: float) -> State:
        """Exact motion over s seconds assuming no event inside (accel constant,
        ego does not reach v=0 strictly inside)."""
        n = State(**st.__dict__)
        n.t = st.t + s
        n.ego_x = st.ego_x + st.ego_v * s + 0.5 * st.ego_a * s * s
        n.ego_v = max(0.0, st.ego_v + st.ego_a * s)
        n.ped_y = st.ped_y + st.ped_vy * s
        return n

    def next_event(self, st: State, t_end: float) -> float:
        sc = self.sc
        c = [t_end]
        if st.ego_a < 0 and st.ego_v > 0:
            c.append(st.t + st.ego_v / -st.ego_a)                       # ego stops
        if not st.walking and not st.hit and st.t < sc.ped_start_delay:
            c.append(sc.ped_start_delay)                                 # ped starts
        if st.walking and st.ped_vy < 0 and st.ped_y > sc.ped_stop_y:
            c.append(st.t + (st.ped_y - sc.ped_stop_y) / -st.ped_vy)     # ped stops
        if st.triggered and not st.braking:
            c.append(self.t_brake_cmd)                                   # brake onset
        if st.ttc_flag and not st.triggered and sc.sensing and self.t_seen is not None:
            c.append(self.t_seen + sc.perception_delay_ms / 1000.0)     # perception delay ends
        if (not st.ttc_flag and sc.brake_flag == 1 and st.ego_a == 0 and st.ego_v > 0.1):
            # TTC(t) = gap(t)/v decreases linearly at 1 s/s -> exact crossing
            t_star = st.t + self.gap_eff(st) / st.ego_v - sc.ttc_threshold / 1000.0
            c.append(t_star)
        return min(x for x in c if x > st.t + 1e-12 or x == t_end)

    def handle_events(self, st: State):
        sc = self.sc
        eps = 1e-12
        if st.ego_a < 0 and st.ego_v <= 1e-12:
            st.ego_v, st.ego_a = 0.0, 0.0
            if self.res.t_ego_stop is None:
                self.res.t_ego_stop, self.res.ego_stop_x = st.t, st.ego_x
        if not st.walking and not st.hit and st.t >= sc.ped_start_delay - eps and st.ped_y > sc.ped_stop_y:
            st.walking, st.ped_vy = True, -sc.velocitww
        if st.walking and st.ped_y <= sc.ped_stop_y + 1e-12:
            st.walking, st.ped_vy = False, 0.0
        if (not st.ttc_flag and sc.brake_flag == 1 and not st.hit):
            g = self.gap_eff(st)
            if g > 0 and self.ttc_ms(st) <= sc.ttc_threshold + 1e-6 and self.corridor_ok(st):
                st.ttc_flag = True
                self.ttc_frozen = self.ttc_ms(st)
                self.res.t_ttc_flag = st.t
        if st.ttc_flag and not st.triggered and not st.hit:
            ready = (not sc.sensing) or (self.t_seen is not None and
                                         st.t >= self.t_seen + sc.perception_delay_ms / 1000.0 - eps)
            if ready:
                st.triggered = True
                r = self.res
                r.t_trigger, r.ttc_at_trigger_ms, r.gap_at_trigger = st.t, self.ttc_ms(st), self.gap_eff(st)
                r.speed_at_trigger_kmh = st.ego_v * 3.6
                self.t_brake_cmd = st.t + sc.brake_delay_ms / 1000.0
        if st.triggered and not st.braking and st.t >= self.t_brake_cmd - eps:
            st.braking = True
            self.res.t_brake = st.t
            if st.ego_v > 0:
                st.ego_a = -sc.decel

    def on_hit(self, st: State):
        sc, r = self.sc, self.res
        d, (nx, ny) = self.clearance(st)
        e = sc.ego
        r.collision, r.t_hit = True, st.t
        r.impact_speed_ms = st.ego_v
        r.impact_speed_kmh = st.ego_v * 3.6
        rvx, rvy = st.ego_v - 0.0, 0.0 - st.ped_vy                 # ego minus ped
        r.rel_speed_ms = math.hypot(rvx, rvy)
        r.normal_closing_speed_ms = rvx * nx + rvy * ny             # along box->ped normal
        r.contact_point = (st.ped_x - nx * sc.ped.radius, st.ped_y - ny * sc.ped.radius)
        if abs(nx) > 0.999 and abs(ny) < 1e-3:
            r.contact_face = "front" if nx > 0 else "rear"
        elif abs(ny) > 0.999 and abs(nx) < 1e-3:
            r.contact_face = "side"
        else:
            r.contact_face = "corner"
        self.push = nx > 0.5          # frontal-ish hit: ped is carried by the bumper
        st.hit, st.walking, st.ped_vy = True, False, 0.0
        # ref: after impact CARLA physics takes over with full brake
        if st.ego_v > 0:
            st.braking, st.ego_a = True, -sc.decel

    def _record(self, st: State):
        if not self.record:
            return
        L, sc = self.log, self.sc
        d, _ = self.clearance(st)
        L["t"].append(st.t); L["ego_x"].append(st.ego_x); L["ego_v"].append(st.ego_v)
        L["ped_x"].append(st.ped_x); L["ped_y"].append(st.ped_y)
        L["gap_eff"].append(self.gap_eff(st)); L["ttc_live"].append(self.ttc_ms(st))
        L["ttc"].append(self.ttc_frozen if self.ttc_frozen is not None else self.ttc_ms(st))
        L["braking"].append(int(st.braking)); L["clearance"].append(d)
        nan = float("nan")
        L["vis"].append(visible_fraction(sc, st.ego_x, st.ped_x, st.ped_y) if self.record_vis else nan)
        L["vis4"].append(bumper_fraction(sc, st.ego_x, st.ped_x, st.ped_y) if self.record_vis else nan)
        L["vis_fl"].append(camera_fraction(sc, "front_left", st.ego_x, st.ped_x, st.ped_y) if self.record_vis else nan)
        L["vis_fr"].append(camera_fraction(sc, "front_right", st.ego_x, st.ped_x, st.ped_y) if self.record_vis else nan)
        L["seen"].append(int(self.t_seen is not None))

    def seen_now(self, st: State) -> bool:
        return is_seen(self.sc, st.ego_x, st.ped_x, st.ped_y)

    def mark_seen(self, st: State):
        self.t_seen = st.t
        self.res.t_first_visible = st.t

    def _bisect(self, st: State, span: float, pred) -> float:
        """Smallest s in (0, span] with pred(propagate(st, s)) true (pred false at 0)."""
        lo, hi = 0.0, span
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if pred(self.propagate(st, mid)):
                hi = mid
            else:
                lo = mid
        return hi

    # ---- main loop ----------------------------------------------------------
    def run(self) -> SimResult:
        sc, st = self.sc, self.st
        if self.track_seen and self.seen_now(st):
            self.mark_seen(st)
        self.handle_events(st)
        self._record(st)
        n_steps = int(round(sc.sim_time / sc.dt))
        for k in range(1, n_steps + 1):
            t_end = k * sc.dt
            while st.t < t_end - 1e-15:
                t_next = self.next_event(st, t_end)
                nxt = self.propagate(st, t_next - st.t)
                if not st.hit:
                    span = t_next - st.t
                    d1, _ = self.clearance(nxt)
                    s_hit = None
                    if d1 <= 0.0:                       # contact inside [st.t, t_next]
                        s_hit = self._bisect(st, span, lambda x: self.clearance(x)[0] <= 0.0)
                    s_vis = None
                    if self.track_seen and self.t_seen is None and self.seen_now(nxt):
                        s_vis = self._bisect(st, span, self.seen_now)
                    if s_vis is not None and (s_hit is None or s_vis < s_hit):
                        self.st = st = self.propagate(st, s_vis)
                        self.mark_seen(st)
                        self.handle_events(st)
                        continue
                    if s_hit is not None:
                        self.st = st = self.propagate(st, s_hit)
                        self.on_hit(st)
                        continue
                    self.res.min_clearance = min(self.res.min_clearance, d1)
                else:
                    # post-impact: ped is pushed along by the ego front face
                    front = nxt.ego_x + sc.ego.half_l + sc.ped.radius
                    if self.push and nxt.ped_x < front:
                        nxt.ped_x = front
                self.st = st = nxt
                self.handle_events(st)
            self._record(st)
        if self.res.t_ego_stop is None and st.ego_v == 0.0:
            self.res.t_ego_stop, self.res.ego_stop_x = st.t, st.ego_x
        self.res.log = self.log
        return self.res


def simulate(sc: Scenario, record=True, record_visibility=True) -> SimResult:
    return Simulator(sc, record, record_visibility).run()
