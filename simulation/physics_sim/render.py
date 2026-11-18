"""Matplotlib rendering: top-down scene + time-series dashboard, static PNG and
animated GIF (Pillow writer, no ffmpeg needed)."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, Polygon
from matplotlib.animation import FuncAnimation, PillowWriter

from .engine import SimResult

C = dict(road="#3b3f45", lane="#e9e9e9", walk="#9aa0a6", grass="#6f8f5a", ego="#2f6fde",
         ego_glass="#0d1b2a", bus="#f2b418", ped="#e8473c", ok="#3ecf8e", occl="#ff5c5c",
         brake="#ff2d2d", text="#111", trig="#8a5cf6", hit="#ff2d2d", grid="#d9d9d9")


def _arrays(res: SimResult):
    return {k: np.asarray(v, float) for k, v in res.log.items()}


class SceneArtist:
    def __init__(self, ax, res: SimResult, show_fov=True):
        self.ax, self.res, self.sc = ax, res, res.scenario
        sc = self.sc
        e, b = sc.ego, sc.bus
        L = _arrays(res)
        x_min = -e.half_l - 3
        x_max = max(sc.actor_distance + 6, np.nanmax(L["ego_x"]) + e.half_l + 3)
        hw_lane = 1.75
        y_min, y_max = -hw_lane * 3, sc.ped_lateral + 2.2
        ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor(C["grass"])
        # road: ego lane + oncoming lane + parking strip on +y side, sidewalk beyond
        road_top = sc.bus_lateral + 0.5 * b.width + 0.2
        ax.add_patch(Rectangle((x_min, -hw_lane * 2.6), x_max - x_min, road_top + hw_lane * 2.6,
                               color=C["road"], zorder=0))
        ax.add_patch(Rectangle((x_min, road_top), x_max - x_min, y_max - road_top, color=C["walk"], zorder=0))
        for xx in np.arange(x_min, x_max, 4.0):
            ax.plot([xx, xx + 2.0], [hw_lane, hw_lane], color=C["lane"], lw=1.2, zorder=1)
        ax.plot([x_min, x_max], [-hw_lane * 0.9 - 1.0] * 2, color="#f6d55c", lw=1.5, zorder=1)
        # zebra-ish marking at the crossing line
        for yy in np.arange(-hw_lane * 2.4, road_top, 0.7):
            ax.add_patch(Rectangle((sc.actor_distance - 1.0, yy), 2.0, 0.35, color="white", alpha=0.08, zorder=1))
        # bus
        bx, by = sc.bus_xy
        ax.add_patch(FancyBboxPatch((bx - b.length / 2, by - b.width / 2), b.length, b.width,
                                    boxstyle="round,pad=0.02,rounding_size=0.25", fc=C["bus"], ec="#7a5a00",
                                    lw=1.2, zorder=3))
        ax.text(bx, by, "PARKED BUS", ha="center", va="center", fontsize=7, weight="bold", color="#5b4300", zorder=4)
        # ego
        self.ego_body = FancyBboxPatch((0, 0), e.length, e.width, boxstyle="round,pad=0.02,rounding_size=0.35",
                                       fc=C["ego"], ec="#123a7a", lw=1.2, zorder=5)
        self.ego_glass = Rectangle((0, 0), 0.7, e.width * 0.8, fc=C["ego_glass"], zorder=6)
        self.brake_l = Rectangle((0, 0), 0.18, 0.45, fc="#550000", zorder=6)
        self.brake_r = Rectangle((0, 0), 0.18, 0.45, fc="#550000", zorder=6)
        for p in (self.ego_body, self.ego_glass, self.brake_l, self.brake_r):
            ax.add_patch(p)
        # pedestrian
        r = sc.ped.radius
        self.ped = Circle((0, 0), r, fc=C["ped"], ec="white", lw=1.0, zorder=7)
        self.ped_head = Circle((0, 0), r * 0.45, fc="#ffd7c4", ec="none", zorder=8)
        ax.add_patch(self.ped); ax.add_patch(self.ped_head)
        self.ped_trail, = ax.plot([], [], color=C["ped"], lw=1, ls=":", zorder=2)
        self.ego_trail, = ax.plot([], [], color=C["ego"], lw=1, ls=":", zorder=2)
        # sightline
        self.sight, = ax.plot([], [], lw=1.4, zorder=4)
        # markers for trigger / impact
        self.trig_mark = ax.axvline(np.nan, color=C["trig"], lw=1, ls="--", zorder=2)
        self.hit_mark = Polygon(self._star(0, 0, 0.9), closed=True, fc="#ffe14d", ec=C["hit"], lw=1.5,
                                zorder=9, visible=False)
        ax.add_patch(self.hit_mark)
        self.hud = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", ha="left", fontsize=9,
                           family="monospace", color="white", zorder=10,
                           bbox=dict(fc="#000000aa", ec="none", boxstyle="round,pad=0.4"))
        self.L = L

    @staticmethod
    def _star(cx, cy, R, n=8):
        ang = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
        rad = np.where(np.arange(2 * n) % 2 == 0, R, R * 0.45)
        return np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)]

    def update(self, i):
        sc, L, res = self.sc, self.L, self.res
        e = sc.ego
        t = L["t"][i]; ex = L["ego_x"][i]; px, py = L["ped_x"][i], L["ped_y"][i]
        self.ego_body.set_bounds(ex - e.half_l, -e.half_w, e.length, e.width)
        self.ego_glass.set_xy((ex + e.half_l - 1.6, -e.half_w * 0.8))
        brk = L["braking"][i] > 0
        col = C["brake"] if brk else "#550000"
        self.brake_l.set_xy((ex - e.half_l - 0.05, e.half_w - 0.5)); self.brake_l.set_facecolor(col)
        self.brake_r.set_xy((ex - e.half_l - 0.05, -e.half_w + 0.05)); self.brake_r.set_facecolor(col)
        self.ped.center = (px, py); self.ped_head.center = (px, py)
        self.ped_trail.set_data(L["ped_x"][: i + 1], L["ped_y"][: i + 1])
        cam = ex + e.camera_x
        vis = L["vis"][i]
        self.sight.set_data([cam, px], [0, py])
        self.sight.set_color(C["ok"] if L["seen"][i] > 0 else C["occl"])
        self.sight.set_alpha(0.9)
        if res.t_trigger is not None and t >= res.t_trigger:
            self.trig_mark.set_xdata([np.interp(res.t_trigger, L["t"], L["ego_x"]) + e.half_l] * 2)
        else:
            self.trig_mark.set_xdata([np.nan, np.nan])
        hit_now = res.collision and t >= res.t_hit
        if hit_now:
            cx, cy = res.contact_point
            self.hit_mark.set_xy(self._star(cx, cy, 0.9))
        self.hit_mark.set_visible(hit_now)
        ttc = L["ttc_live"][i]
        status = ("IMPACT %.2f km/h" % res.impact_speed_kmh) if hit_now else ("AEB BRAKING" if brk else "cruising")
        self.hud.set_text(f"t = {t*1000:7.0f} ms\n"
                          f"v_ego = {L['ego_v'][i]*3.6:6.2f} km/h\n"
                          f"TTC = {ttc:8.0f} ms\n"
                          f"ped visible {vis*100:4.0f}%\n"
                          f"{status}")
        return [self.ego_body, self.ego_glass, self.brake_l, self.brake_r, self.ped, self.ped_head,
                self.ped_trail, self.sight, self.trig_mark, self.hit_mark, self.hud]


def _setup_figure(res: SimResult):
    sc = res.scenario
    fig = plt.figure(figsize=(13, 7.6), dpi=100, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.28, wspace=0.25,
                          left=0.04, right=0.98, top=0.93, bottom=0.07)
    ax_scene = fig.add_subplot(gs[0, :])
    axs = [fig.add_subplot(gs[1, k]) for k in range(3)]
    title = (f"Pure-physics AEB scenario  |  ego {sc.velocityv:.0f} km/h, ped {sc.velocitww:.1f} m/s, "
             f"actor_distance {sc.actor_distance:.0f} m  |  AEB @ TTC≤{sc.ttc_threshold:.0f} ms"
             f"{' + seen' if sc.sensing else ''}, {sc.gforce:.2f} g")
    fig.suptitle(title, fontsize=12, weight="bold")
    L = _arrays(res)
    t = L["t"]
    specs = [("ego speed [km/h]", L["ego_v"] * 3.6, None),
             ("TTC [ms] (live)", np.clip(L["ttc_live"], -500, 4000), sc.ttc_threshold),
             ("clearance ego↔ped [m]", L["clearance"], 0.0)]
    cursors = []
    for ax, (lab, y, hl) in zip(axs, specs):
        ax.plot(t, y, color="#2f6fde", lw=1.8)
        if hl is not None:
            ax.axhline(hl, color="#999", ls="--", lw=1)
        if res.t_trigger is not None:
            ax.axvline(res.t_trigger, color=C["trig"], ls="--", lw=1, label="AEB trigger")
        if res.t_first_visible is not None:
            ax.axvline(res.t_first_visible, color=C["ok"], ls=":", lw=1.2, label="ped seen")
        if res.collision:
            ax.axvline(res.t_hit, color=C["hit"], lw=1.4, label="impact")
        ax.set_title(lab, fontsize=10); ax.set_xlabel("time [s]", fontsize=9)
        ax.grid(color=C["grid"], lw=0.6); ax.tick_params(labelsize=8)
        ax.set_xlim(t[0], t[min(trim_index(res), len(t) - 1)])
        cursors.append(ax.axvline(t[0], color="k", lw=1, alpha=0.6))
    axs[0].legend(fontsize=7, loc="lower left")
    if res.collision:
        axs[0].annotate(f"{res.impact_speed_kmh:.2f} km/h", (res.t_hit, res.impact_speed_kmh),
                        xytext=(8, 12), textcoords="offset points", color=C["hit"], fontsize=9, weight="bold")
    scene = SceneArtist(ax_scene, res)
    return fig, scene, cursors


def trim_index(res: SimResult, tail=0.8):
    t = np.asarray(res.log["t"])
    t_end = t[-1]
    if res.t_ego_stop is not None:
        t_end = min(t_end, res.t_ego_stop + tail)
    elif res.collision:
        t_end = min(t_end, res.t_hit + 1.5)
    return int(np.searchsorted(t, t_end))


def save_static(res: SimResult, path):
    fig, scene, cursors = _setup_figure(res)
    L = scene.L
    i = int(np.searchsorted(L["t"], res.t_hit)) if res.collision else trim_index(res) - 1
    i = min(i, len(L["t"]) - 1)
    # ghost snapshots of the ego at trigger / impact
    for tt, a in ((res.t_trigger, 0.25), (res.t_first_visible, 0.18)):
        if tt is not None:
            ex = np.interp(tt, L["t"], L["ego_x"]); e = res.scenario.ego
            scene.ax.add_patch(Rectangle((ex - e.half_l, -e.half_w), e.length, e.width, fc="none",
                                         ec="white", ls="--", lw=1, alpha=0.8, zorder=4))
    scene.update(i)
    for c in cursors:
        c.set_xdata([L["t"][i]] * 2)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_gif(res: SimResult, path, fps=25, speed=1.0, slowmo_around_hit=0.25):
    """speed=1 is real time.  Frames within ±0.3 s of impact are slowed by
    `slowmo_around_hit` (set 1.0 to disable)."""
    fig, scene, cursors = _setup_figure(res)
    L = scene.L
    t = L["t"]
    n = trim_index(res)
    frames, tf = [], 0.0
    while tf <= t[n - 1]:
        frames.append(int(np.searchsorted(t, tf)))
        step = speed / fps
        if res.collision and abs(tf - res.t_hit) < 0.3:
            step *= slowmo_around_hit
        tf += step
    frames += [frames[-1]] * fps  # hold last frame 1 s

    def upd(k):
        i = frames[k]
        arts = scene.update(i)
        for c in cursors:
            c.set_xdata([t[i]] * 2)
        return arts + cursors

    anim = FuncAnimation(fig, upd, frames=len(frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)
