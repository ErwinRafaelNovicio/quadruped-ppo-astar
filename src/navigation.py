"""Path following, collision geometry and run metrics for the Go1 navigation (Phase 5).

Pure NumPy: the path follower and the analysis do not depend on MuJoCo or JAX, so they can be tested and tuned with the
KinematicSim below before running the real robot. The MuJoCo/Playground simulator wrapper lives in the notebook.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ============================================================================================ path
class Path2D:
    """Polyline with arc length, projection and interpolation."""

    def __init__(self, xy):
        xy = np.asarray(xy, float)
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9]   # drop duplicate points
        self.xy = xy[keep]
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.r_[0.0, np.cumsum(self.seg_len)]
        self.length = float(self.s[-1])
        self.heading = np.arctan2(seg[:, 1], seg[:, 0])

    def point_at(self, s):
        s = np.clip(s, 0.0, self.length)
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def heading_at(self, s):
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.heading) - 1))
        return float(self.heading[i])

    def project(self, p, s_min=0.0, s_max=None):
        """Closest point on the path to p, searching only segments that overlap [s_min, s_max].
        Returns (s of the closest point, signed cross-track error: + = p is left of the path)."""
        s_max = self.length if s_max is None else s_max
        best = (math.inf, 0.0, 0.0)
        for i in range(len(self.seg_len)):
            if self.s[i + 1] < s_min or self.s[i] > s_max:
                continue
            a, d = self.xy[i], self.xy[i + 1] - self.xy[i]
            t = float(np.clip(np.dot(p - a, d) / max(self.seg_len[i] ** 2, 1e-12), 0.0, 1.0))
            q = a + t * d
            dist = float(np.linalg.norm(p - q))
            if dist < best[0]:
                side = np.sign(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) or 1.0
                best = (dist, self.s[i] + t * self.seg_len[i], side * dist)
        return best[1], best[2]

    def turn_ahead(self, s, distance):
        """Total absolute heading change [rad] of the path between s and s + distance."""
        i0 = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.heading) - 1))
        i1 = int(np.clip(np.searchsorted(self.s, s + distance, side="right") - 1, 0, len(self.heading) - 1))
        if i1 <= i0:
            return 0.0
        return float(np.abs(wrap(np.diff(self.heading[i0:i1 + 1]))).sum())


# ======================================================================================== follower
@dataclass
class FollowerParams:
    v_cruise: float = 0.5        # [m/s] forward speed on straight segments
    v_min: float = 0.15          # [m/s] lowest forward speed while following (except turn-in-place / goal)
    v_max: float = 1.2           # [m/s] hard cap (Phase 2 limit)
    w_max: float = 0.96          # [rad/s] hard cap (Phase 2 limit)
    vy_max: float = 0.2          # [m/s] cap on the sideways correction
    lookahead: float = 0.5       # [m] pure-pursuit lookahead distance
    k_heading: float = 1.5       # [1/s] turn rate per rad of heading error
    k_lateral: float = 0.5       # [1/s] sideways speed per m of cross-track error (0 = off)
    turn_preview: float = 1.0    # [m] how far ahead to look for upcoming turns
    k_turn: float = 1.0          # slow-down per rad of upcoming turn: v = v_cruise / (1 + k_turn * turn)
    turn_in_place_deg: float = 60.0   # heading error above which the robot stops and turns on the spot
    d_slow: float = 0.6          # [m] start slowing down this far from the goal
    goal_tol: float = 0.20       # [m] goal reached when the base is this close
    acc_lin: float = 1.0         # [m/s^2] command rate limit (forward and sideways)
    acc_ang: float = 2.0         # [rad/s^2] command rate limit (turning)
    search_back: float = 0.3     # [m] progress search window behind ...
    search_ahead: float = 1.5    # [m] ... and ahead of the current progress


class PathFollower:
    """Pure pursuit with speed shaping, sideways cross-track correction and command rate limits."""

    def __init__(self, waypoints, params: FollowerParams | None = None, dt: float = 0.02):
        self.path = Path2D(waypoints)
        self.p = params or FollowerParams()
        self.dt = dt
        self.s_prog = 0.0
        self.cmd = np.zeros(3)

    def command(self, x, y, yaw):
        p, P = np.array([x, y]), self.p
        s_c, e_ct = self.path.project(p, self.s_prog - P.search_back, self.s_prog + P.search_ahead)
        self.s_prog = max(self.s_prog, s_c)                               # progress never goes backwards
        goal = self.path.xy[-1]
        d_goal = float(np.linalg.norm(goal - p))
        target = self.path.point_at(self.s_prog + P.lookahead)
        if d_goal < P.lookahead:
            target = goal
        psi_err = float(wrap(math.atan2(target[1] - y, target[0] - x) - yaw))
        turn = self.path.turn_ahead(self.s_prog, P.turn_preview)
        reached = d_goal < P.goal_tol

        if reached:
            raw = np.zeros(3)
        elif abs(psi_err) > math.radians(P.turn_in_place_deg):         # facing the wrong way: turn on the spot
            raw = np.array([0.0, 0.0, math.copysign(P.w_max, psi_err)])
        else:
            v = P.v_cruise / (1.0 + P.k_turn * turn)                      # slow down before turns
            v *= max(0.0, math.cos(psi_err))                              # and while the heading is off
            v *= min(1.0, d_goal / P.d_slow)                              # and near the goal
            v = float(np.clip(v, P.v_min if d_goal > P.d_slow else 0.05, P.v_max))
            w = float(np.clip(P.k_heading * psi_err, -P.w_max, P.w_max))
            dpsi = float(wrap(yaw - self.path.heading_at(self.s_prog)))
            vy = float(np.clip(-P.k_lateral * e_ct * math.cos(dpsi), -P.vy_max, P.vy_max))
            raw = np.array([v, vy, w])

        lim = np.array([P.acc_lin, P.acc_lin, P.acc_ang]) * self.dt       # rate limits (smooth commands)
        self.cmd = self.cmd + np.clip(raw - self.cmd, -lim, lim)
        info = {"s": self.s_prog, "e_ct": e_ct, "psi_err": psi_err, "turn_ahead": turn, "d_goal": d_goal,
                "target": target, "reached": reached}
        return self.cmd.copy(), info


# ================================================================================ kinematic dry run
class KinematicSim:
    """Simple stand-in for the robot to tune the follower without MuJoCo: the body velocity follows the command
    with a first-order lag (time constant ~0.15 s, Phase 2: 0.2-0.3 s rise), a small slowdown (Phase 2: ~0.04 m/s),
    and gait sway noise. It does not model falls or contacts."""

    def __init__(self, dt=0.02, tau=0.15, speed_scale=0.93, sway=0.05, seed=0):
        self.dt, self.tau, self.k, self.sway = dt, tau, speed_scale, sway
        self.rng = np.random.default_rng(seed)

    def reset(self, x, y, yaw, seed=0):
        self.s = np.array([x, y, yaw], float); self.v = np.zeros(3); self.t = 0.0
        return self.pose()

    def pose(self):
        return {"x": self.s[0], "y": self.s[1], "yaw": self.s[2], "z": 0.30, "vx": self.v[0], "vy": self.v[1],
                "wz": self.v[2], "done": False}

    def step(self, cmd):
        a = self.dt / self.tau
        noise = self.rng.normal(0, self.sway, 3) * np.array([1.0, 1.0, 1.5])
        self.v += a * (self.k * np.asarray(cmd) - self.v) + a * noise
        c, s = math.cos(self.s[2]), math.sin(self.s[2])
        self.s += self.dt * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])
        self.s[2] = float(wrap(self.s[2])); self.t += self.dt
        return self.pose()


# ======================================================================================== episodes
def run_episode(sim, follower: PathFollower, start, start_yaw, max_time=60.0, settle_time=1.0, hold_time=1.0,
                fall_height=0.18, seed=0):
    """Stand still for settle_time, then follow the path until the goal is reached (then hold), a fall or timeout."""
    dt = follower.dt
    pose = sim.reset(start[0], start[1], start_yaw, seed=seed)
    keys = ["t", "x", "y", "yaw", "z", "vx", "vy", "wz", "cmd_vx", "cmd_vy", "cmd_wz", "s", "e_ct", "psi_err",
            "d_goal", "tx", "ty"]
    log = {k: [] for k in keys}
    outcome, t_goal, hold_left = "timeout", None, int(round(hold_time / dt))
    n_settle = int(round(settle_time / dt))
    for k in range(int(round((settle_time + max_time) / dt))):
        if k < n_settle:
            cmd, info = np.zeros(3), {"s": 0.0, "e_ct": 0.0, "psi_err": 0.0, "d_goal": np.nan, "target": (np.nan, np.nan),
                                      "reached": False}
        else:
            cmd, info = follower.command(pose["x"], pose["y"], pose["yaw"])
        pose = sim.step(cmd)
        t = (k + 1) * dt - settle_time
        for key, val in [("t", t), ("x", pose["x"]), ("y", pose["y"]), ("yaw", pose["yaw"]), ("z", pose["z"]),
                         ("vx", pose["vx"]), ("vy", pose["vy"]), ("wz", pose["wz"]), ("cmd_vx", cmd[0]),
                         ("cmd_vy", cmd[1]), ("cmd_wz", cmd[2]), ("s", info["s"]), ("e_ct", info["e_ct"]),
                         ("psi_err", info["psi_err"]), ("d_goal", info["d_goal"]), ("tx", info["target"][0]),
                         ("ty", info["target"][1])]:
            log[key].append(float(val))
        if pose["done"] or pose["z"] < fall_height:
            outcome = "fall"; break
        if info["reached"]:
            t_goal = t if t_goal is None else t_goal
            hold_left -= 1
            if hold_left <= 0:
                outcome = "goal"; break
    out = {k: np.asarray(v) for k, v in log.items()}
    out["outcome"], out["t_goal"] = outcome, t_goal
    return out


# ============================================================================== collision geometry
def rect_corners(cx, cy, yaw, hx, hy):
    """Corners (..., 4, 2) of rectangles with centre (cx, cy), yaw and half sizes (hx, hy); inputs may be arrays."""
    cx, cy, yaw = np.broadcast_arrays(np.asarray(cx, float), np.asarray(cy, float), np.asarray(yaw, float))
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    lx = np.array([-hx, hx, hx, -hx]); ly = np.array([-hy, -hy, hy, hy])
    return np.stack([cx[..., None] + c * lx - s * ly, cy[..., None] + s * lx + c * ly], axis=-1)


def _point_seg_dist(p, a, b):
    """Distance from points p (..., 2) to segments a->b (..., 2) with broadcasting."""
    d = b - a
    t = np.clip(np.sum((p - a) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * d), axis=-1)


def rect_overlap(A, B):
    """Separating-axis test. A: (T, 4, 2) rectangles, B: (4, 2) one rectangle. Returns (T,) bool: True if they overlap."""
    axes = []
    for P in (A, np.broadcast_to(B, A.shape)):
        e = np.roll(P, -1, axis=-2) - P
        axes.append(np.stack([-e[..., 1], e[..., 0]], -1)[..., :2, :])     # 2 edge normals per rectangle
    axes = np.concatenate(axes, axis=-2)                                     # (T, 4, 2)
    pa = np.einsum("tkd,tjd->tkj", axes, A)                                  # projections (T, axes, corners)
    pb = np.einsum("tkd,jd->tkj", axes, B)
    separated = (pa.max(-1) < pb.min(-1)) | (pb.max(-1) < pa.min(-1))
    return ~separated.any(-1)


def rect_distance(A, B):
    """Minimum distance between rectangles A (T, 4, 2) and one rectangle B (4, 2); 0 where they overlap."""
    a0, a1 = A, np.roll(A, -1, axis=-2)
    b0, b1 = B, np.roll(B, -1, axis=-2)
    d1 = _point_seg_dist(A[:, :, None, :], b0[None, None], b1[None, None]).min(axis=(1, 2))   # A corners to B edges
    d2 = _point_seg_dist(B[None, :, None, :], a0[:, None], a1[:, None]).min(axis=(1, 2))      # B corners to A edges
    d = np.minimum(d1, d2)
    d[rect_overlap(A, B)] = 0.0
    return d


def footprint_clearance(x, y, yaw, boxes, half_length=0.30, half_width=0.15):
    """Per time step: minimum distance between the robot footprint and any obstacle box, and whether any overlaps."""
    A = rect_corners(x, y, yaw, half_length, half_width)
    dmin = np.full(len(A), np.inf)
    for b in boxes:
        B = rect_corners(b["center"][0], b["center"][1], b["yaw"], b["half"][0], b["half"][1])
        dmin = np.minimum(dmin, rect_distance(A, B))
    return dmin, dmin <= 0.0


def distance_to_polyline(px, py, path_xy):
    P = np.stack([px, py], -1)[:, None, :]
    a, b = path_xy[None, :-1], path_xy[None, 1:]
    return _point_seg_dist(P, a, b).min(axis=1)


# =========================================================================================== metrics
def episode_metrics(log, planned_xy, goal, boxes, goal_tol=0.20, footprint=(0.30, 0.15)):
    moving = log["t"] >= 0
    x, y, yaw = log["x"][moving], log["y"][moving], log["yaw"][moving]
    clr, coll = footprint_clearance(x, y, yaw, boxes, *footprint)
    xte = distance_to_polyline(x, y, np.asarray(planned_xy))
    executed = float(np.linalg.norm(np.diff(np.c_[x, y], axis=0), axis=1).sum())
    planned = float(np.linalg.norm(np.diff(np.asarray(planned_xy), axis=0), axis=1).sum())
    final_err = float(np.hypot(x[-1] - goal[0], y[-1] - goal[1]))
    success = (log["outcome"] == "goal") and not coll.any()
    return {"outcome": log["outcome"], "success": bool(success),
            "time to goal [s]": log["t_goal"] if log["t_goal"] is not None else np.nan,
            "final goal error [m]": final_err, "planned length [m]": planned, "executed length [m]": executed,
            "path ratio": executed / planned if planned > 0 else np.nan,
            "mean cross-track [m]": float(xte.mean()), "max cross-track [m]": float(xte.max()),
            "min footprint clearance [m]": float(clr.min()), "collision steps": int(coll.sum()),
            "first collision [s]": float(log["t"][moving][coll][0]) if coll.any() else np.nan,
            "mean speed [m/s]": float(np.hypot(log["vx"][moving], log["vy"][moving]).mean())}, clr, xte


# ===================================================================================== batched runs
class KinematicBatchSim:
    """Batched KinematicSim: N independent simplified robots. Optional fall_prob makes random robots 'fall'
    (only to test failure handling; the real falls come from MuJoCo)."""

    def __init__(self, n, dt=0.02, tau=0.15, speed_scale=0.93, sway=0.05, seed=0, fall_prob=0.0):
        self.n, self.dt, self.tau, self.k, self.sway, self.fall_prob = n, dt, tau, speed_scale, sway, fall_prob
        self.rng = np.random.default_rng(seed)

    def reset(self, starts, yaws, seeds=None):
        self.s = np.c_[np.asarray(starts, float), np.asarray(yaws, float)]
        self.v = np.zeros((self.n, 3)); self.done = np.zeros(self.n, bool)
        return self._pose()

    def _pose(self):
        return {"x": self.s[:, 0].copy(), "y": self.s[:, 1].copy(), "yaw": self.s[:, 2].copy(),
                "z": np.where(self.done, 0.05, 0.30), "vx": self.v[:, 0].copy(), "vy": self.v[:, 1].copy(),
                "wz": self.v[:, 2].copy(), "done": self.done.copy()}

    def step(self, cmds):
        a = self.dt / self.tau
        noise = self.rng.normal(0, self.sway, (self.n, 3)) * np.array([1.0, 1.0, 1.5])
        self.v += a * (self.k * np.asarray(cmds) - self.v) + a * noise
        c, s = np.cos(self.s[:, 2]), np.sin(self.s[:, 2])
        self.s[:, 0] += self.dt * (c * self.v[:, 0] - s * self.v[:, 1])
        self.s[:, 1] += self.dt * (s * self.v[:, 0] + c * self.v[:, 1])
        self.s[:, 2] = wrap(self.s[:, 2] + self.dt * self.v[:, 2])
        if self.fall_prob:
            self.done |= self.rng.random(self.n) < self.fall_prob
        return self._pose()


LOG_KEYS = ["x", "y", "yaw", "z", "vx", "vy", "wz", "cmd_vx", "cmd_vy", "cmd_wz", "e_ct", "d_goal"]


def run_batch(sim, followers, starts, yaws, max_times, dt=0.02, settle_time=1.0, hold_time=1.0, fall_height=0.18,
              progress_every=10.0):
    """Run N robots at once, each with its own follower. Every robot stands still for settle_time, then follows its path
    until: goal reached (+ hold_time standing), fall, or its own timeout. Finished robots get zero commands and their
    later steps are ignored. Returns a dict of (T, N) arrays plus per-robot outcome, goal time and finish step."""
    N = len(followers)
    max_times = np.broadcast_to(np.asarray(max_times, float), (N,))
    pose = sim.reset(np.asarray(starts, float), np.asarray(yaws, float))
    n_settle, n_hold = int(round(settle_time / dt)), int(round(hold_time / dt))
    max_steps = n_settle + int(round(max_times.max() / dt))
    status = np.zeros(N, int)                        # 0 running, 1 goal, 2 fall, 3 timeout
    finish = np.full(N, -1); t_goal = np.full(N, np.nan); hold = np.full(N, n_hold)
    logs = {k: [] for k in LOG_KEYS}
    t_wall, next_report = __import__("time").time(), progress_every
    for k in range(max_steps):
        t = (k + 1) * dt - settle_time
        cmds = np.zeros((N, 3)); e_ct = np.zeros(N); d_goal = np.full(N, np.nan); reached = np.zeros(N, bool)
        if k >= n_settle:
            for i in np.flatnonzero(status == 0):
                cmds[i], info = followers[i].command(pose["x"][i], pose["y"][i], pose["yaw"][i])
                e_ct[i], d_goal[i], reached[i] = info["e_ct"], info["d_goal"], info["reached"]
        pose = sim.step(cmds)
        for key, val in [("x", pose["x"]), ("y", pose["y"]), ("yaw", pose["yaw"]), ("z", pose["z"]),
                         ("vx", pose["vx"]), ("vy", pose["vy"]), ("wz", pose["wz"]), ("cmd_vx", cmds[:, 0]),
                         ("cmd_vy", cmds[:, 1]), ("cmd_wz", cmds[:, 2]), ("e_ct", e_ct), ("d_goal", d_goal)]:
            logs[key].append(np.asarray(val, float).copy())
        run = status == 0
        fell = run & (np.asarray(pose["done"], bool) | (np.asarray(pose["z"]) < fall_height))
        status[fell], finish[fell] = 2, k
        arrived = run & ~fell & reached
        t_goal[arrived & np.isnan(t_goal)] = t
        hold[arrived] -= 1
        done_goal = arrived & (hold <= 0)
        status[done_goal], finish[done_goal] = 1, k
        late = (status == 0) & (t > max_times)
        status[late], finish[late] = 3, k
        if progress_every and t >= next_report:
            print(f"  t = {t:5.1f} s | running {int((status == 0).sum()):3d} | goal {int((status == 1).sum()):3d} | "
                  f"fall {int((status == 2).sum()):3d} | timeout {int((status == 3).sum()):3d} | "
                  f"{__import__('time').time() - t_wall:.0f} s wall")
            next_report += progress_every
        if (status != 0).all():
            break
    finish[status == 0] = k; status[status == 0] = 3
    out = {key: np.stack(v) for key, v in logs.items()}
    out["t"] = (np.arange(len(out["x"])) + 1) * dt - settle_time
    out["status"], out["finish"], out["t_goal"] = status, finish, t_goal
    return out


OUTCOMES = {1: "goal", 2: "fall", 3: "timeout"}


def robot_log(batch, i):
    """Per-robot log (the format episode_metrics expects), cut at the robot's finish step."""
    end = int(batch["finish"][i]) + 1
    log = {k: batch[k][:end, i] for k in LOG_KEYS}
    log["t"] = batch["t"][:end]
    log["outcome"] = OUTCOMES[int(batch["status"][i])]
    log["t_goal"] = None if np.isnan(batch["t_goal"][i]) else float(batch["t_goal"][i])
    return log


def wilson_ci(successes, n, z=1.96):
    """95% Wilson confidence interval for a success rate."""
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))
