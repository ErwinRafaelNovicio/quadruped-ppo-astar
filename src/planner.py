"""A* path planning on the Phase 3 occupancy grids.

Grid convention (from Phase 3): arrays are indexed [iy, ix];
cell centre x = x0 + (ix + 0.5) * res, y = y0 + (iy + 0.5) * res.

Two planning modes:
  "shortest": edge cost = metric length (classic A*)
  "safe":     edge cost = length * clearance multiplier, so the path keeps away from obstacles
              where there is room (the multiplier is >= 1, so the octile heuristic stays admissible)
"""
from __future__ import annotations

import heapq
import json
import math
import time
from pathlib import Path

import numpy as np

SQRT2 = math.sqrt(2.0)
NEIGHBOURS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]


# ---------------------------------------------------------------------------------------------- maps
def load_map(results: Path, name: str) -> dict:
    """Load one Phase 3 map: grid arrays, parameters, start and goal.

    `results` is the folder that holds phase3/ (the repo's results/ folder).
    """
    results = Path(results)
    meta = json.loads((results / "phase3" / "maps.json").read_text())
    m = meta["maps"][name]
    g = np.load(results / m["grid_npz"].replace("\\", "/"))
    return {"name": name, "occ": g["occ"], "inflated": g["inflated"], "dist": g["dist"],
            "free": ~g["inflated"], "origin": g["origin"].astype(float), "res": float(g["res"]),
            "inflation": float(g["inflation"]), "start": tuple(m["start"]), "start_yaw": m["start_yaw"],
            "goal": tuple(m["goal"]), "boxes": m["boxes"], "scene_xml": m["scene_xml"].replace("\\", "/")}


def world_to_cell(gmap: dict, x: float, y: float) -> tuple[int, int]:
    ix = int(math.floor((x - gmap["origin"][0]) / gmap["res"]))
    iy = int(math.floor((y - gmap["origin"][1]) / gmap["res"]))
    return iy, ix


def cell_to_world(gmap: dict, iy: int, ix: int) -> tuple[float, float]:
    return (gmap["origin"][0] + (ix + 0.5) * gmap["res"], gmap["origin"][1] + (iy + 0.5) * gmap["res"])


def clearance_at(gmap: dict, xy: np.ndarray) -> np.ndarray:
    """Distance to the nearest obstacle [m] at world points (nearest-cell lookup); 0 outside the grid."""
    xy = np.atleast_2d(xy)
    ix = np.floor((xy[:, 0] - gmap["origin"][0]) / gmap["res"]).astype(int)
    iy = np.floor((xy[:, 1] - gmap["origin"][1]) / gmap["res"]).astype(int)
    ny, nx = gmap["dist"].shape
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.zeros(len(xy))
    out[inside] = gmap["dist"][iy[inside], ix[inside]]
    return out


def is_free_at(gmap: dict, xy: np.ndarray) -> np.ndarray:
    xy = np.atleast_2d(xy)
    ix = np.floor((xy[:, 0] - gmap["origin"][0]) / gmap["res"]).astype(int)
    iy = np.floor((xy[:, 1] - gmap["origin"][1]) / gmap["res"]).astype(int)
    ny, nx = gmap["free"].shape
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.zeros(len(xy), dtype=bool)
    out[inside] = gmap["free"][iy[inside], ix[inside]]
    return out


# --------------------------------------------------------------------------------------------- costs
def clearance_multiplier(gmap: dict, weight: float = 3.0, d_safe: float = 0.8) -> np.ndarray:
    """Per-cell cost multiplier >= 1: 1 + weight at the inflation boundary, falling linearly to 1 at d_safe."""
    d0 = gmap["inflation"]
    if d_safe <= d0 or weight <= 0:
        return np.ones_like(gmap["dist"])
    t = np.clip((d_safe - gmap["dist"]) / (d_safe - d0), 0.0, 1.0)
    return 1.0 + weight * t


# ---------------------------------------------------------------------------------------------- A*
def astar(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int], res: float,
          cost_mult: np.ndarray | None = None, heuristic: str = "octile") -> dict:
    """A* on an 8-connected grid. heuristic="zero" turns it into Dijkstra.

    Diagonal moves may not cut obstacle corners (both orthogonal neighbours must be free).
    Returns cells of the path, its cost [m-equivalent], number of expanded cells and the expanded mask.
    """
    ny, nx = free.shape
    if not (0 <= start[0] < ny and 0 <= start[1] < nx and free[start]):
        raise ValueError(f"start cell {start} is not free")
    if not (0 <= goal[0] < ny and 0 <= goal[1] < nx and free[goal]):
        raise ValueError(f"goal cell {goal} is not free")
    gy, gx = goal

    def h(iy, ix):
        if heuristic == "zero":
            return 0.0
        dy, dx = abs(iy - gy), abs(ix - gx)
        return res * (max(dy, dx) + (SQRT2 - 1.0) * min(dy, dx))   # octile distance: exact without obstacles

    g_cost = np.full(free.shape, np.inf)
    parent = np.full(free.shape + (2,), -1, dtype=np.int32)
    closed = np.zeros(free.shape, dtype=bool)
    g_cost[start] = 0.0
    counter = 0
    heap = [(h(*start), 0.0, counter, start)]          # (f, h for tie-breaking, insertion order, cell)
    t0 = time.perf_counter()
    while heap:
        f, _, _, cell = heapq.heappop(heap)
        if closed[cell]:
            continue                                     # stale queue entry
        closed[cell] = True
        if cell == goal:
            break
        iy, ix = cell
        for dy, dx, step in NEIGHBOURS:
            jy, jx = iy + dy, ix + dx
            if not (0 <= jy < ny and 0 <= jx < nx) or not free[jy, jx] or closed[jy, jx]:
                continue
            if dy and dx and not (free[iy + dy, ix] and free[iy, ix + dx]):
                continue                                 # no corner cutting
            c = step * res
            if cost_mult is not None:
                c *= 0.5 * (cost_mult[iy, ix] + cost_mult[jy, jx])
            new_g = g_cost[iy, ix] + c
            if new_g < g_cost[jy, jx]:
                g_cost[jy, jx] = new_g
                parent[jy, jx] = (iy, ix)
                counter += 1
                hj = h(jy, jx)
                heapq.heappush(heap, (new_g + hj, hj, counter, (jy, jx)))
    elapsed = time.perf_counter() - t0
    if not closed[goal]:
        return {"found": False, "cells": [], "cost": math.inf, "expanded": int(closed.sum()),
                "expanded_mask": closed, "time_s": elapsed}
    cells, cur = [], goal
    while cur != start:
        cells.append(cur)
        cur = tuple(parent[cur])
    cells.append(start)
    cells.reverse()
    return {"found": True, "cells": cells, "cost": float(g_cost[goal]), "expanded": int(closed.sum()),
            "expanded_mask": closed, "time_s": elapsed}


# ------------------------------------------------------------------------------- smoothing, resampling
def cells_on_segment(gmap: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Every grid cell the segment a->b passes through (exact grid traversal, Amanatides & Woo 1987).

    When the segment passes exactly through a cell corner, both side cells are included as well (conservative).
    Returns an array of (iy, ix); cells outside the grid are kept, so callers can reject them.
    """
    x0, y0 = gmap["origin"]; res = gmap["res"]
    ax, ay = (a[0] - x0) / res, (a[1] - y0) / res          # positions in cell units
    bx, by = (b[0] - x0) / res, (b[1] - y0) / res
    ix, iy = int(math.floor(ax)), int(math.floor(ay))
    ex, ey = int(math.floor(bx)), int(math.floor(by))
    dx, dy = bx - ax, by - ay
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    t_dx = abs(1.0 / dx) if dx != 0 else math.inf
    t_dy = abs(1.0 / dy) if dy != 0 else math.inf
    t_mx = ((ix + (sx > 0)) - ax) / dx if dx != 0 else math.inf
    t_my = ((iy + (sy > 0)) - ay) / dy if dy != 0 else math.inf
    cells = [(iy, ix)]
    for _ in range(abs(ex - ix) + abs(ey - iy) + 2):
        if (ix, iy) == (ex, ey):
            break
        if abs(t_mx - t_my) < 1e-12:                      # exactly through a corner: add both side cells
            cells += [(iy, ix + sx), (iy + sy, ix)]
            ix += sx; iy += sy; t_mx += t_dx; t_my += t_dy
        elif t_mx < t_my:
            ix += sx; t_mx += t_dx
        else:
            iy += sy; t_my += t_dy
        cells.append((iy, ix))
    return np.array(cells)


def _cells_ok(gmap: dict, cells: np.ndarray, min_clearance: float) -> bool:
    ny, nx = gmap["free"].shape
    iy, ix = cells[:, 0], cells[:, 1]
    if ((iy < 0) | (iy >= ny) | (ix < 0) | (ix >= nx)).any():
        return False
    if not gmap["free"][iy, ix].all():
        return False
    return min_clearance <= 0 or gmap["dist"][iy, ix].min() >= min_clearance - 1e-9


def segment_ok(gmap: dict, a: np.ndarray, b: np.ndarray, min_clearance: float = 0.0) -> bool:
    """True if every cell crossed by the segment a->b is free and keeps at least min_clearance."""
    return _cells_ok(gmap, cells_on_segment(gmap, np.asarray(a, float), np.asarray(b, float)), min_clearance)


def polyline_cells(gmap: dict, xy: np.ndarray) -> np.ndarray:
    return np.concatenate([cells_on_segment(gmap, xy[i], xy[i + 1]) for i in range(len(xy) - 1)]) if len(xy) > 1 \
        else np.array([world_to_cell(gmap, *xy[0])])


def smooth_path(gmap: dict, xy: np.ndarray, keep_clearance: bool = True) -> np.ndarray:
    """Line-of-sight shortcutting: from each kept point, jump to the farthest later point reachable in a straight line.

    keep_clearance=True only accepts a shortcut whose minimum clearance is at least the minimum clearance of the
    raw path it replaces, so smoothing never brings the path closer to obstacles than the planner chose.
    """
    if len(xy) <= 2:
        return xy.copy()
    clr = clearance_at(gmap, xy)                     # raw path points are cell centres (plus exact endpoints)
    out, i = [xy[0]], 0
    while i < len(xy) - 1:
        j_best = i + 1
        for j in range(len(xy) - 1, i + 1, -1):
            need = clr[i:j + 1].min() if keep_clearance else 0.0
            if segment_ok(gmap, xy[i], xy[j], need):
                j_best = j
                break
        out.append(xy[j_best])
        i = j_best
    return np.array(out)


def resample_path(xy: np.ndarray, spacing: float = 0.25) -> np.ndarray:
    """Points every `spacing` metres along the polyline, always ending exactly at the last point."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] == 0:
        return xy[:1].copy()
    stations = np.r_[np.arange(0.0, s[-1], spacing), s[-1]]
    return np.c_[np.interp(stations, s, xy[:, 0]), np.interp(stations, s, xy[:, 1])]


# ----------------------------------------------------------------------------------------- top level
def path_metrics(gmap: dict, xy: np.ndarray) -> dict:
    seg = np.diff(xy, axis=0)
    length = float(np.linalg.norm(seg, axis=1).sum())
    cells = polyline_cells(gmap, xy)
    ny, nx = gmap["free"].shape
    inside = (cells[:, 0] >= 0) & (cells[:, 0] < ny) & (cells[:, 1] >= 0) & (cells[:, 1] < nx)
    all_free = bool(inside.all() and gmap["free"][cells[inside, 0], cells[inside, 1]].all())
    clr = gmap["dist"][cells[inside, 0], cells[inside, 1]]
    headings = np.arctan2(seg[:, 1], seg[:, 0]) if len(seg) else np.zeros(0)
    turns = np.abs(np.angle(np.exp(1j * np.diff(headings)))) if len(headings) > 1 else np.zeros(0)
    return {"length_m": length, "min_clearance_m": float(clr.min()), "mean_clearance_m": float(clr.mean()),
            "total_turning_deg": float(np.degrees(turns.sum())), "points": int(len(xy)),
            "all_free": all_free}


def plan(gmap: dict, start_xy, goal_xy, mode: str = "safe", heuristic: str = "octile",
         clearance_weight: float = 3.0, d_safe: float = 0.8, spacing: float = 0.25) -> dict:
    """Plan start -> goal: A* on the grid, smoothing, resampling. Returns paths (world coordinates) and statistics."""
    s_cell, g_cell = world_to_cell(gmap, *start_xy), world_to_cell(gmap, *goal_xy)
    mult = clearance_multiplier(gmap, clearance_weight, d_safe) if mode == "safe" else None
    res = astar(gmap["free"], s_cell, g_cell, gmap["res"], mult, heuristic)
    out = {"mode": mode, "heuristic": heuristic, "found": res["found"], "expanded": res["expanded"],
           "expanded_mask": res["expanded_mask"], "search_time_s": res["time_s"], "cost": res["cost"]}
    if not res["found"]:
        return out
    raw = np.array([cell_to_world(gmap, *c) for c in res["cells"]])
    raw[0], raw[-1] = start_xy, goal_xy                   # exact endpoints instead of cell centres
    smooth = smooth_path(gmap, raw, keep_clearance=(mode == "safe"))
    out.update(raw=raw, smooth=smooth, waypoints=resample_path(smooth, spacing),
               raw_metrics=path_metrics(gmap, raw), smooth_metrics=path_metrics(gmap, smooth))
    return out
