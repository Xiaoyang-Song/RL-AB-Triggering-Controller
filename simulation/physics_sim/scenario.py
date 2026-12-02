"""
Scenario definition + geometry for the pure-physics "pedestrian steps out from
behind a parked bus" AEB scenario.  Mirrors simulation/ref/SD4_v3_patched_v2.py
(CARLA) but with no engine: everything is closed-form 2-D rigid-body kinematics.

World frame (top-down, metres)
------------------------------
    +y  ^         pedestrian start (x = actor_distance, y = ped_lateral)
        |         | walks in -y
        |   [ BUS ]  <- parked, centre (actor_distance - bus_offset, bus_lateral)
        |
  y = 0 +--[ EGO ]-----> +x   (ego centre starts at x = 0, drives in +x)

Mapping to the CARLA script:
    ego spawn (51.5, 7.8), yaw 0       -> ego centre (0, 0)
    walker y = 12                      -> ped_lateral = 12 - 7.8 = 4.2
    walker x = ego_x + actor_distance  -> actor_distance
    bus y = 11, x = walker_x - offset  -> bus_lateral = 3.2, bus_offset
    walker direction (0,-1,0)          -> ped velocity (0, -ped_speed)

Colliders ("normal" sizes, all editable):
    ego  : oriented box 5.20 m x 2.00 m   (full-size SUV, ~Nissan Patrol 2021)
    ped  : vertical cylinder r = 0.25 m   (adult shoulder breadth ~0.5 m)
    bus  : box 5.20 m x 2.60 m            (CARLA 'carlacola' truck used in ref)
Only the ego-pedestrian pair can collide; the bus is a static occluder.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

G = 9.81  # m/s^2


@dataclass
class EgoSpec:
    length: float = 5.20
    width: float = 2.00
    camera_x: float = 0.60     # camera1 in ref: x=0.6 (fwd of centre), z=1.636
    # camera4 in ref sits at the front bumper (x=3 on a 5.56 m car); here: front face

    @property
    def bumper_cam_x(self):
        return 0.5 * self.length

    @property
    def half_l(self):
        return 0.5 * self.length

    @property
    def half_w(self):
        return 0.5 * self.width


@dataclass
class PedSpec:
    radius: float = 0.25


@dataclass
class BusSpec:
    length: float = 5.20
    width: float = 2.60


@dataclass
class Scenario:
    # --- kinematics (same names as the CARLA CLI where possible) -------------
    velocityv: float = 50.0        # ego speed [km/h]
    velocitww: float = 1.6         # pedestrian speed [m/s]
    actor_distance: float = 30.0   # ped x minus ego-centre x at t=0 [m]
    bus_offset: float = 4.0        # bus centre is this far behind ped in x [m]
    ped_lateral: float = 4.2       # ped start y relative to ego centreline [m]
    bus_lateral: float = 3.2       # bus centre y relative to ego centreline [m]
    ped_start_delay: float = 0.0   # ped stands still for this long [s]
    # --- AEB ------------------------------------------------------------------
    ttc_threshold: float = 1000.0  # [ms] AEB fires when TTC <= this
    gforce: float = 0.7            # braking deceleration [g]
    brake_delay_ms: float = 0.0    # actuation latency after trigger [ms]
    brake_flag: int = 1            # 0 = never brake (baseline)
    corridor_gate: bool = False    # ref's 'in_corridor' check (off: trigger "anyway")
    # --- sensing (optional) -----------------------------------------------------
    # sensing=False : AEB fires as soon as TTC <= ttc_threshold ("anyway").
    # sensing=True  : ref logic - TTC flag latches at TTC <= threshold, the
    #                 pedestrian must also have been SEEN (latched), and the brake
    #                 is applied at max(t_ttc, t_seen + perception_delay).
    #                 "Seen" = line-of-sight geometry past the bus, BOTH cameras
    #                 at the same instant: windshield visible fraction >=
    #                 cam1_vis_threshold AND bumper fraction >= cam4_vis_threshold
    #                 (windshield only if use_cam4=False).  Note: the CARLA ref
    #                 used OR; this model deliberately requires both.
    sensing: bool = False
    cam1_vis_threshold: float = 0.25   # ref --visibility_on_cam1
    use_cam4: bool = True              # ref camera4 (bumper height, front of car)
    cam4_vis_threshold: float = 0.7    # ref --visibility_on_cam4
    use_cam1: bool = True              # windshield camera
    use_cam_fl: bool = False           # front-left corner camera (x = front face, y = +half width)
    cam_fl_vis_threshold: float = 0.5
    use_cam_fr: bool = False           # front-right corner camera (x = front face, y = -half width)
    cam_fr_vis_threshold: float = 0.5
    seen_rule: str = "all"             # "all": every selected camera must see; "any": one is enough
    perception_delay_ms: float = 0.0   # ref --time_delay
    n_rays: int = 9                    # rays across the pedestrian silhouette
    # --- misc -----------------------------------------------------------------
    ped_stop_margin: float = 0.5   # ped stops once past far side of ego by this [m]
    sim_time: float = 6.0          # [s]
    dt: float = 1e-3               # [s] (ref: fixed_delta_seconds = 1 ms)
    ego: EgoSpec = field(default_factory=EgoSpec)
    ped: PedSpec = field(default_factory=PedSpec)
    bus: BusSpec = field(default_factory=BusSpec)

    # derived -----------------------------------------------------------------
    @property
    def v0(self) -> float:
        return self.velocityv / 3.6

    @property
    def decel(self) -> float:
        return self.gforce * G

    @property
    def ped_xy0(self):
        return (self.actor_distance, self.ped_lateral)

    @property
    def bus_xy(self):
        return (self.actor_distance - self.bus_offset, self.bus_lateral)

    @property
    def ped_stop_y(self) -> float:
        """Ref: walker stops when lat_offset < -(EGO_HALF_W + WALKER_R + 0.5)."""
        return -(self.ego.half_w + self.ped.radius + self.ped_stop_margin)

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------------
def signed_dist_circle_box(px, py, r, cx, cy, hx, hy):
    """Signed distance between a circle (px,py,r) and an axis-aligned box
    centred (cx,cy) with half extents (hx,hy).  > 0 separated, <= 0 contact /
    penetration.  Also returns the unit normal pointing box -> circle."""
    dx, dy = px - cx, py - cy
    qx, qy = abs(dx) - hx, abs(dy) - hy
    if qx > 0 or qy > 0:                       # centre outside box
        ox, oy = max(qx, 0.0), max(qy, 0.0)
        d = math.hypot(ox, oy)
        nx = math.copysign(ox, dx) / d if d > 0 else 0.0
        ny = math.copysign(oy, dy) / d if d > 0 else 0.0
        return d - r, (nx, ny)
    # centre inside box: distance to nearest face (negative)
    if qx > qy:
        return qx - r, (math.copysign(1.0, dx), 0.0)
    return qy - r, (0.0, math.copysign(1.0, dy))


def segment_hits_box(ax, ay, bx, by, cx, cy, hx, hy):
    """Liang-Barsky: does segment A->B intersect the AABB?"""
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    t0, t1 = 0.0, 1.0
    dx, dy = bx - ax, by - ay
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if p == 0:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def visible_fraction_from(sc: Scenario, cam_x, ped_x, ped_y, n=None, cam_y=0.0):
    """Fraction of the pedestrian's silhouette (n points across its diameter,
    perpendicular to the sight line) visible from a camera at (cam_x, cam_y) past
    the bus (2-D: the bus is taller than the pedestrian, so it fully blocks)."""
    n = sc.n_rays if n is None else n
    bx, by = sc.bus_xy
    hx, hy = 0.5 * sc.bus.length, 0.5 * sc.bus.width
    vx, vy = ped_x - cam_x, ped_y - cam_y
    L = math.hypot(vx, vy)
    if L < 1e-9 or vx <= 0:          # behind the camera
        return 0.0
    nx, ny = -vy / L, vx / L
    seen = 0
    for k in range(n):
        s = sc.ped.radius * (2 * k / (n - 1) - 1)
        if not segment_hits_box(cam_x, cam_y, ped_x + s * nx, ped_y + s * ny, bx, by, hx, hy):
            seen += 1
    return seen / n


def visible_fraction(sc: Scenario, ego_x, ped_x, ped_y, n=None):
    """Windshield camera (ref camera1)."""
    return visible_fraction_from(sc, ego_x + sc.ego.camera_x, ped_x, ped_y, n)


def bumper_fraction(sc: Scenario, ego_x, ped_x, ped_y, n=None):
    """Bumper camera (ref camera4)."""
    return visible_fraction_from(sc, ego_x + sc.ego.bumper_cam_x, ped_x, ped_y, n)


CAMERA_NAMES = ("windshield", "bumper", "front_left", "front_right")


def cameras(sc: Scenario, enabled_only: bool = True):
    """(name, x offset from ego centre, y, threshold, enabled) for each camera."""
    e = sc.ego
    cams = [("windshield", e.camera_x, 0.0, sc.cam1_vis_threshold, sc.use_cam1),
            ("bumper", e.half_l, 0.0, sc.cam4_vis_threshold, sc.use_cam4),
            ("front_left", e.half_l, e.half_w, sc.cam_fl_vis_threshold, sc.use_cam_fl),
            ("front_right", e.half_l, -e.half_w, sc.cam_fr_vis_threshold, sc.use_cam_fr)]
    return [c for c in cams if c[4] or not enabled_only]


def camera_fraction(sc: Scenario, name: str, ego_x, ped_x, ped_y) -> float:
    c = next(c for c in cameras(sc, enabled_only=False) if c[0] == name)
    return visible_fraction_from(sc, ego_x + c[1], ped_x, ped_y, cam_y=c[2])


def is_seen(sc: Scenario, ego_x, ped_x, ped_y) -> bool:
    """Seen = the selected cameras meet their thresholds at this instant:
    all of them (seen_rule "all") or at least one ("any").  No camera selected -> never seen."""
    cams = cameras(sc)
    if not cams:
        return False
    ok = (visible_fraction_from(sc, ego_x + cx, ped_x, ped_y, cam_y=cy) >= th for _, cx, cy, th, _ in cams)
    return all(ok) if sc.seen_rule == "all" else any(ok)


def first_seen_time(sc: Scenario, ego_x_of_t, ped_y_of_t, t_end, h=1e-3):
    """Earliest t in [0, t_end] at which the pedestrian is seen, given closed-
    form trajectories.  1 ms scan + 80-step bisection on the first bracket."""
    xp = sc.actor_distance
    cams = cameras(sc)
    if not cams:
        return None
    seen = lambda t: is_seen(sc, ego_x_of_t(t), xp, ped_y_of_t(t))
    if seen(0.0):
        return 0.0
    # Pre-brake the ego moves at constant speed and a camera cannot see points behind it.
    # "all": once the rearmost selected camera passes the pedestrian's x it can never be seen;
    # "any": once the frontmost one passes.
    v0 = sc.v0
    if v0 > 0:
        xs = [c[1] for c in cams]
        x_cut = min(xs) if sc.seen_rule == "all" else max(xs)
        t_end = min(t_end, max(0.0, (xp - x_cut) / v0) + h)
    n = int(math.floor(t_end / h + 1e-9))
    prev = 0.0
    for k in range(1, n + 2):
        t = min(k * h, t_end)
        if seen(t):
            lo, hi = prev, t
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if seen(mid):
                    hi = mid
                else:
                    lo = mid
            return hi
        prev = t
        if t >= t_end:
            break
    return None
