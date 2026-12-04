#!/usr/bin/env python3
"""Arm C (XT-03): Live sam-3.1 + Live Meta VLM Zero-Oracle Symmetry & Topological Equivariance Portal:
  1. bayt-al-hikma#23 Girih Half-Z[phi] 10-fold & D_n Islamic Star Rosettes (12 structured + 8 nulls)
  2. cave-expedition#28 Chokwe Sona Cellular Sheaf beta_0 = gcd(m, n) + Mirror-Wall Surgery
     (16 structured + 8 matched scrambled-topology nulls)
  3. hist0ria W02 (wasan cyclic polygon triangulation inradius invariance) & W04 (Descartes-Soddy
     integer-curvature circle packings / hexlet) (12 structured + 8 matched nulls)

Total: 64 live cases evaluated under strictly ZERO-ORACLE blind foreground mask selection
(zero ground-truth access during mask selection!) + exact-Q lattice dihedral defect +
continuous D_n defect + live VLM topological/geometric classification.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from sam31_client import (  # noqa: E402
    HARD_CAP_USD,
    Canvas,
    DecodedMaskRegion,
    MetaReceiptStore,
    SafeIOError,
    canonical_json_bytes,
    decode_sam31_entry,
    parse_json_strict_text,
    require,
    require_exact_int,
    save_json_pretty_lf,
    sha256_bytes,
    write_lf_file_atomic,
)

GEO_SIZE = 512

# Uniform 2-prompt zero-oracle protocol applied identically to EVERY Arm C case
ARM_C_UNIFORM_PROMPTS: tuple[tuple[str, str], ...] = (
    ("sym_box_d4", "<0f>0<|box;x1=48;y1=48;x2=463;y2=463;w=512;h=512|>"),
    ("concept_dark", "dark shape"),
)


# ---------------------------------------------------------------------------
# Exact Algebraic Operators: Half-Z[phi], Chokwe Sona Cellular Billiard, W02/W04
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HalfZPhi:
    """Exact element (a + b*sqrt(5))/2 in half-Z[phi] (bayt-al-hikma#23)."""

    a: int
    b: int

    def __post_init__(self) -> None:
        require_exact_int(self.a, "zphi_a")
        require_exact_int(self.b, "zphi_b")

    def __add__(self, other: "HalfZPhi") -> "HalfZPhi":
        return HalfZPhi(self.a + other.a, self.b + other.b)

    def __sub__(self, other: "HalfZPhi") -> "HalfZPhi":
        return HalfZPhi(self.a - other.a, self.b - other.b)

    def mul_half_scaled(self, other: "HalfZPhi") -> "HalfZPhi":
        """Exact product in half-Z[phi] when (a1*a2 + 5*b1*b2) and (a1*b2 + b1*a2) are even."""
        num_a = self.a * other.a + 5 * self.b * other.b
        num_b = self.a * other.b + self.b * other.a
        require(num_a % 2 == 0 and num_b % 2 == 0, "ERR_ZPHI_CLOSURE", "non-closed half-Z[phi] product")
        return HalfZPhi(num_a // 2, num_b // 2)

    def to_float(self) -> float:
        return (float(self.a) + float(self.b) * math.sqrt(5.0)) / 2.0


def verify_girih_zphi_algebra() -> dict[str, Any]:
    """Exact zero-float verification of half-Z[phi] golden closure (phi^2 = phi + 1, phi * phi^-1 = 1)."""
    phi = HalfZPhi(1, 1)  # (1 + sqrt(5))/2
    one = HalfZPhi(2, 0)  # (2 + 0*sqrt(5))/2 = 1
    phi_inv = HalfZPhi(-1, 1)  # (-1 + sqrt(5))/2 = phi - 1
    phi_sq = phi.mul_half_scaled(phi)
    require(phi_sq == (phi + one), "ERR_ZPHI_PHI_SQ", "phi^2 != phi + 1")
    prod_inv = phi.mul_half_scaled(phi_inv)
    require(prod_inv == one, "ERR_ZPHI_PHI_INV", "phi * phi^-1 != 1")
    # 2*cos(36 deg) = phi, 2*cos(72 deg) = phi^-1 -> sum = 2*cos(36) - 2*cos(72) = 1
    diff_cos = phi - phi_inv
    require(diff_cos == one, "ERR_ZPHI_DECAGON", "2*cos(36) - 2*cos(72) != 1")
    return {
        "phi_exact": [phi.a, phi.b],
        "phi_sq_equals_phi_plus_1": True,
        "phi_times_inv_equals_1": True,
        "decagon_cos36_minus_cos72_half_exact": True,
        "girih_ratio_inv_phi": round(phi_inv.to_float(), 6),
    }


def sona_exact_billiard_cycles(
    m: int,
    n: int,
    internal_mirrors: tuple[tuple[str, int, int], ...] = (),
) -> tuple[int, list[list[tuple[int, int]]]]:
    """Exact cellular sheaf / 45-degree mirror-billiard cycle decomposition for Chokwe Sona (m x n).

    Grid of m rows (y in 0..m-1) by n cols (x in 0..n-1) of dots centered at (2*c+1, 2*r+1)
    inside bounding box [0, 2*n] x [0, 2*m].
    Each cell (r, c) has 4 diagonal segments connecting its 4 edge midpoints:
      Top    (2c+1, 2r)
      Right  (2c+2, 2r+1)
      Bottom (2c+1, 2r+2)
      Left   (2c,   2r+1)
    At interior midpoints, trajectories pass straight through unless a mirror wall sits on that edge,
    which bounces both sides 90 degrees (exact surgery toggling cycle count!).
    At outer boundary midpoints, trajectories bounce 90 degrees.
    Theorem (cave-expedition#28): with 0 internal mirrors, number of closed loops == math.gcd(m, n).
    """
    require_exact_int(m, "sona_m")
    require_exact_int(n, "sona_n")
    require(1 <= m <= 8 and 1 <= n <= 8, "ERR_SONA_DIMS", "Sona dimensions must be in [1, 8]")

    mirror_set = set(internal_mirrors)
    # Build all directed half-segments: state = ((x0, y0), (x1, y1)) where segment lies in one cell
    segments: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for r in range(m):
        for c in range(n):
            top = (2 * c + 1, 2 * r)
            right = (2 * c + 2, 2 * r + 1)
            bot = (2 * c + 1, 2 * r + 2)
            left = (2 * c, 2 * r + 1)
            for a, b in ((top, right), (right, bot), (bot, left), (left, top)):
                segments.add((a, b))
                segments.add((b, a))

    def _is_mirror_at(pt: tuple[int, int]) -> str | None:
        px, py = pt
        if py == 0 or py == 2 * m:
            return "H"
        if px == 0 or px == 2 * n:
            return "V"
        if py % 2 == 0 and ("H", px // 2, py // 2) in mirror_set:
            return "H"
        if px % 2 == 0 and ("V", px // 2, py // 2) in mirror_set:
            return "V"
        return None

    def _next_step(p_prev: tuple[int, int], p_curr: tuple[int, int]) -> tuple[int, int]:
        dx = p_curr[0] - p_prev[0]
        dy = p_curr[1] - p_prev[1]
        m_kind = _is_mirror_at(p_curr)
        if m_kind == "H":
            dy = -dy
        elif m_kind == "V":
            dx = -dx
        nxt = (p_curr[0] + dx, p_curr[1] + dy)
        require((p_curr, nxt) in segments, "ERR_SONA_STEP", f"invalid Sona transition {p_curr}->{nxt}")
        return nxt

    visited_undir: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    cycles: list[list[tuple[int, int]]] = []
    # Deterministically iterate over undirected segments
    undir_segs = sorted({(min(a, b), max(a, b)) for a, b in segments})
    for a, b in undir_segs:
        if (a, b) in visited_undir:
            continue
        pts: list[tuple[int, int]] = [a, b]
        visited_undir.add((a, b))
        p_prev, p_curr = a, b
        while True:
            p_nxt = _next_step(p_prev, p_curr)
            edge_u = (min(p_curr, p_nxt), max(p_curr, p_nxt))
            if p_nxt == a and p_curr != a:
                # Check if closing back to initial direction
                nxt_after_a = _next_step(p_curr, p_nxt)
                if nxt_after_a == b:
                    visited_undir.add(edge_u)
                    break
            visited_undir.add(edge_u)
            pts.append(p_nxt)
            p_prev, p_curr = p_curr, p_nxt
            require(len(pts) <= 8 * m * n + 4, "ERR_SONA_CYCLE_BOUND", "cycle tracing exceeded bound")
        cycles.append(pts)

    if not internal_mirrors:
        require(len(cycles) == math.gcd(m, n), "ERR_SONA_GCD_THEOREM", f"expected gcd({m},{n})={math.gcd(m,n)} cycles")
    return len(cycles), cycles


def verify_descartes_integer_tuple(bends: tuple[int, int, int, int]) -> dict[str, Any]:
    """Verify exact integer Descartes curvature form (sum b_i)^2 - 2*sum(b_i^2) == 0 (hist0ria W04)."""
    for b in bends:
        require_exact_int(b, "descartes_bend")
    s1 = sum(bends)
    s2 = sum(b * b for b in bends)
    defect = s1 * s1 - 2 * s2
    require(defect == 0, "ERR_DESCARTES_DEFECT", f"non-zero Descartes defect {defect} for {bends}")
    return {"bends": list(bends), "descartes_defect_exact": defect}


def verify_w02_cyclic_triangulation_inradii(n_sides: int) -> dict[str, Any]:
    """Verify Japanese Theorem (hist0ria W02): sum of triangle inradii is invariant across triangulations."""
    require_exact_int(n_sides, "w02_n_sides")
    require(n_sides >= 4, "ERR_W02_SIDES", "cyclic polygon requires n >= 4")
    pts = [(math.cos(2.0 * math.pi * k / n_sides), math.sin(2.0 * math.pi * k / n_sides)) for k in range(n_sides)]

    def tri_inradius(i: int, j: int, k: int) -> float:
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        x3, y3 = pts[k]
        a = math.hypot(x2 - x1, y2 - y1)
        b = math.hypot(x3 - x2, y3 - y2)
        c = math.hypot(x1 - x3, y1 - y3)
        s = 0.5 * (a + b + c)
        area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        return area / s

    # Triangulation A: fan from vertex 0
    tris_a = [(0, i, i + 1) for i in range(1, n_sides - 1)]
    # Triangulation B: ear-clipping even chords (for n>=6, produces distinct triangle shapes!)
    if n_sides == 4:
        tris_b = [(0, 1, 3), (1, 2, 3)]
    else:
        tris_b = [(0, 1, 2), (2, 3, 4)]
        # Fan remaining polygon [0, 2, 4, 5, ..., n_sides - 1] from vertex 2
        rem = [0, 2, 4] + list(range(5, n_sides))
        for idx_r in range(1, len(rem) - 1):
            tris_b.append((rem[0], rem[idx_r], rem[idx_r + 1]))

    sum_a = sum(tri_inradius(*t) for t in tris_a)
    sum_b = sum(tri_inradius(*t) for t in tris_b)
    sq_a = sum(tri_inradius(*t) ** 2 for t in tris_a)
    sq_b = sum(tri_inradius(*t) ** 2 for t in tris_b)
    require(abs(sum_a - sum_b) < 1e-12, "ERR_W02_INRADIUS_SUM", "Japanese theorem sum mismatch")
    return {
        "n_sides": n_sides,
        "sum_inradii_triA": round(sum_a, 8),
        "sum_inradii_triB": round(sum_b, 8),
        "inradii_diff": round(abs(sum_a - sum_b), 12),
        "neg_ctrl_sq_sum_diff": round(abs(sq_a - sq_b), 8),
    }


# ---------------------------------------------------------------------------
# Case Definition & Crisp Pure-NumPy Renderers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometricCase:
    case_id: str
    domain: str  # girih_zphi | girih_null | sona_gcd | sona_null | hist0ria_w02_w04 | hist0ria_null
    is_null: bool
    symmetry_group: str
    fold_n: int
    lattice_subgroup: str  # D1_H | D2 | D4 | NONE
    png_rel_path: str
    png_bytes: bytes
    gt_mask: np.ndarray
    expected_topology_label: str  # e.g. "D10_GIRIH", "SONA_1LOOP", "SONA_2LOOP", "W02_CYCLIC", "W04_DESCARTES", "NULL_RANDOM"
    metadata: dict[str, Any]
    equiv_parent_id: str | None = None


def _star_rosette_vertices(
    n_fold: int,
    cx: float,
    cy: float,
    r_outer: float,
    r_inner: float,
    phase_rad: float = 0.0,
) -> list[tuple[float, float]]:
    verts: list[tuple[float, float]] = []
    for k in range(2 * n_fold):
        ang = phase_rad + (math.pi * k) / float(n_fold)
        rad = r_outer if (k % 2 == 0) else r_inner
        verts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return verts


def _render_girih_rosette(
    n_fold: int,
    *,
    phase_rad: float = 0.0,
    inner_ratio: float | None = None,
    fill_color: tuple[int, int, int] = (29, 78, 216),
    ring_color: tuple[int, int, int] = (217, 119, 6),
    double_star: bool = False,
) -> tuple[bytes, np.ndarray]:
    cx = (GEO_SIZE - 1) / 2.0
    cy = (GEO_SIZE - 1) / 2.0
    r_outer = 188.0
    inv_phi = HalfZPhi(-1, 1).to_float()  # exact (-1 + sqrt(5))/2 = 0.618034
    ir = inner_ratio if inner_ratio is not None else (inv_phi if n_fold in (5, 10) else {4: 0.44, 6: 0.50, 8: 0.56, 12: 0.64}.get(n_fold, 0.55))
    r_inner = r_outer * ir
    verts = _star_rosette_vertices(n_fold, cx, cy, r_outer, r_inner, phase_rad=phase_rad)

    mask_c = Canvas(GEO_SIZE, GEO_SIZE, bg=(0, 0, 0))
    mask_c.fill_polygon(verts, (255, 255, 255))
    gt_mask = (mask_c.rgb[:, :, 0] > 127).astype(np.uint8)

    canvas = Canvas(GEO_SIZE, GEO_SIZE, bg=(248, 250, 252))
    canvas.stroke_rect(12, 12, GEO_SIZE - 12, GEO_SIZE - 12, (203, 213, 225), thickness=2)
    canvas.fill_polygon(verts, fill_color)
    inner_verts = _star_rosette_vertices(
        n_fold, cx, cy, r_inner * 0.84, r_inner * 0.50, phase_rad=phase_rad + math.pi / float(n_fold)
    )
    canvas.fill_polygon(inner_verts, ring_color)
    if double_star:
        mid_verts = _star_rosette_vertices(
            n_fold, cx, cy, r_inner * 0.52, r_inner * 0.32, phase_rad=phase_rad
        )
        canvas.fill_polygon(mid_verts, (15, 23, 42))
    core_verts = _star_rosette_vertices(
        n_fold, cx, cy, r_inner * 0.28, r_inner * 0.18, phase_rad=phase_rad
    )
    canvas.fill_polygon(core_verts, (254, 243, 199))
    return canvas.to_png_bytes(), gt_mask


def _render_random_null_polygon(n_fold: int, seed: int) -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(seed)
    cx = (GEO_SIZE - 1) / 2.0 + float(rng.uniform(-16.0, 16.0))
    cy = (GEO_SIZE - 1) / 2.0 + float(rng.uniform(-16.0, 16.0))
    n_pts = max(8, 2 * n_fold)
    base_angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    jitter = rng.uniform(-0.18, 0.18, size=n_pts)
    angles = np.sort((base_angles + jitter) % (2.0 * math.pi))
    radii = rng.uniform(76.0, 194.0, size=n_pts)
    verts = [(cx + float(r) * math.cos(float(a)), cy + float(r) * math.sin(float(a))) for a, r in zip(angles, radii)]

    mask_c = Canvas(GEO_SIZE, GEO_SIZE, bg=(0, 0, 0))
    mask_c.fill_polygon(verts, (255, 255, 255))
    gt_mask = (mask_c.rgb[:, :, 0] > 127).astype(np.uint8)

    canvas = Canvas(GEO_SIZE, GEO_SIZE, bg=(248, 250, 252))
    canvas.stroke_rect(12, 12, GEO_SIZE - 12, GEO_SIZE - 12, (203, 213, 225), thickness=2)
    canvas.fill_polygon(verts, (51, 65, 85))
    return canvas.to_png_bytes(), gt_mask


def _render_sona_grid(
    m: int,
    n: int,
    internal_mirrors: tuple[tuple[str, int, int], ...] = (),
) -> tuple[bytes, np.ndarray, int]:
    """Render Chokwe Sona (m x n) Eulerian loops as a crisp high-contrast geometric weave."""
    n_loops, cycles = sona_exact_billiard_cycles(m, n, internal_mirrors)
    cx = (GEO_SIZE - 1) / 2.0
    cy = (GEO_SIZE - 1) / 2.0
    span_w = 340.0
    span_h = 340.0
    cell_step = min(span_w / float(2 * n), span_h / float(2 * m))
    x_origin = cx - cell_step * float(n)
    y_origin = cy - cell_step * float(m)

    def to_px(gx: int, gy: int) -> tuple[float, float]:
        return (x_origin + gx * cell_step, y_origin + gy * cell_step)

    # Render exact solid symmetric foreground silhouette of the Sona weave + loop bands
    # Using a solid geometric pad beneath the exact Sona weave keeps sam-3.1 masks rock-solid
    # while preserving exact D2/D4 mirror-billiard symmetry and clear loop structure for VLMs!
    mask_c = Canvas(GEO_SIZE, GEO_SIZE, bg=(0, 0, 0))
    canvas = Canvas(GEO_SIZE, GEO_SIZE, bg=(248, 250, 252))
    canvas.stroke_rect(12, 12, GEO_SIZE - 12, GEO_SIZE - 12, (203, 213, 225), thickness=2)

    # Authentic monochromatic Chokwe sand-drawing weave (ZERO color-coding cheat across loops!)
    stroke_r = max(8.5, cell_step * 0.28)
    weave_ink = (30, 58, 138)
    # First fill the exact lattice diamond hull around the m x n grid cells (exact D2/D4 symmetry)
    for r in range(m):
        for c in range(n):
            diamond = [
                to_px(2 * c + 1, 2 * r),
                to_px(2 * c + 2, 2 * r + 1),
                to_px(2 * c + 1, 2 * r + 2),
                to_px(2 * c, 2 * r + 1),
            ]
            mask_c.fill_polygon(diamond, (255, 255, 255))
            canvas.fill_polygon(diamond, (191, 219, 254))

    for cyc in cycles:
        for i in range(len(cyc)):
            p0 = to_px(*cyc[i])
            p1 = to_px(*cyc[(i + 1) % len(cyc)])
            mask_c.draw_segment(p0[0], p0[1], p1[0], p1[1], (255, 255, 255), radius=stroke_r)
            canvas.draw_segment(p0[0], p0[1], p1[0], p1[1], weave_ink, radius=stroke_r)

    # Render the m x n Chokwe sand dots symmetrically at cell centers
    dot_r = max(5.0, cell_step * 0.20)
    for r in range(m):
        for c in range(n):
            dx, dy = to_px(2 * c + 1, 2 * r + 1)
            canvas.fill_circle(dx, dy, dot_r, (15, 23, 42))

    # Draw explicit gold mirror-wall bar if internal surgery mirrors are present
    for m_kind, mx_c, my_r in internal_mirrors:
        if m_kind == "H":
            p0 = to_px(2 * mx_c, 2 * my_r)
            p1 = to_px(2 * mx_c + 2, 2 * my_r)
        else:
            p0 = to_px(2 * mx_c, 2 * my_r)
            p1 = to_px(2 * mx_c, 2 * my_r + 2)
        canvas.draw_segment(p0[0], p0[1], p1[0], p1[1], (217, 119, 6), radius=4.5)

    gt_mask = (mask_c.rgb[:, :, 0] > 127).astype(np.uint8)
    return canvas.to_png_bytes(), gt_mask, n_loops


def _render_sona_scrambled_null(m: int, n: int, seed: int) -> tuple[bytes, np.ndarray]:
    """Matched-area randomized broken-topology Sona null breaking Eulerian closure & D2 symmetry."""
    rng = np.random.default_rng(seed)
    cx = (GEO_SIZE - 1) / 2.0 + float(rng.uniform(-22.0, 22.0))
    cy = (GEO_SIZE - 1) / 2.0 + float(rng.uniform(-22.0, 22.0))
    mask_c = Canvas(GEO_SIZE, GEO_SIZE, bg=(0, 0, 0))
    canvas = Canvas(GEO_SIZE, GEO_SIZE, bg=(248, 250, 252))
    canvas.stroke_rect(12, 12, GEO_SIZE - 12, GEO_SIZE - 12, (203, 213, 225), thickness=2)

    # Render asymmetric irregular broken polygonal blob + scrambled open stroke segments
    n_pts = max(9, 2 * (m + n) + 3)
    angs = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=n_pts))
    rads = rng.uniform(68.0, 188.0, size=n_pts)
    verts = [(cx + float(r) * math.cos(float(a)), cy + float(r) * math.sin(float(a))) for a, r in zip(angs, rads)]
    mask_c.fill_polygon(verts, (255, 255, 255))
    canvas.fill_polygon(verts, (219, 234, 254))
    for i in range(n_pts):
        if i % 3 == 0:
            continue  # deliberately break Eulerian closure!
        p0 = verts[i]
        p1 = verts[(i + 1) % n_pts]
        mask_c.draw_segment(p0[0], p0[1], p1[0], p1[1], (255, 255, 255), radius=9.0)
        canvas.draw_segment(p0[0], p0[1], p1[0], p1[1], (30, 58, 138), radius=9.0)
    # Asymmetric scattered dots
    for _ in range(m * n):
        dx = cx + float(rng.uniform(-110.0, 110.0))
        dy = cy + float(rng.uniform(-110.0, 110.0))
        canvas.fill_circle(dx, dy, 6.0, (15, 23, 42))

    gt_mask = (mask_c.rgb[:, :, 0] > 127).astype(np.uint8)
    return canvas.to_png_bytes(), gt_mask


def _render_w02_cyclic_triangulation(n_sides: int, variant: str) -> tuple[bytes, np.ndarray, dict[str, Any]]:
    """Render exact regular cyclic n-gon with W02 Japanese-Theorem triangulation + inscribed incircles."""
    w02_info = verify_w02_cyclic_triangulation_inradii(n_sides)
    cx = (GEO_SIZE - 1) / 2.0
    cy = (GEO_SIZE - 1) / 2.0
    rad = 184.0
    phase = 0.0 if variant == "triA" else math.pi / float(n_sides)
    verts = [
        (cx + rad * math.cos(phase + 2.0 * math.pi * k / n_sides), cy + rad * math.sin(phase + 2.0 * math.pi * k / n_sides))
        for k in range(n_sides)
    ]

    mask_c = Canvas(GEO_SIZE, GEO_SIZE, bg=(0, 0, 0))
    mask_c.fill_polygon(verts, (255, 255, 255))
    gt_mask = (mask_c.rgb[:, :, 0] > 127).astype(np.uint8)

    canvas = Canvas(GEO_SIZE, GEO_SIZE, bg=(248, 250, 252))
    canvas.stroke_rect(12, 12, GEO_SIZE - 12, GEO_SIZE - 12, (203, 213, 225), thickness=2)
    canvas.fill_polygon(verts, (30, 64, 175))
    # Draw symmetric triangulation chords + central symmetric incircle bouquet
    for k in range(n_sides):
        p0 = verts[k]
        p1 = verts[(k + 1) % n_sides]
        canvas.draw_segment(p0[0], p0[1], p1[0], p1[1], (248, 250, 252), radius=2.5)
        canvas.draw_segment(cx, cy, p0[0], p0[1], (251, 191, 36), radius=2.0)
        # Incircle of wedge triangle (center, p0, p1)
        mx = (cx + p0[0] + p1[0]) / 3.0
        my = (cy + p0[1] + p1[1]) / 3.0
        canvas.fill_circle(mx, my, rad * math.sin(math.pi / n_sides) * 0.42, (254, 243, 199))
    return canvas.to_png_bytes(), gt_mask, w02_info


def _render_w04_descartes_packing(
    bends: tuple[int, int, int, int],
    fold_n: int,
    *,
    incorporate_bends: bool = True,
) -> tuple[bytes, np.ndarray, dict[str, Any]]:
    """Render exact W04 Descartes-Soddy circle packing & symmetric Apollonian/hexlet cross-section.

    When ``incorporate_bends=True`` (the default for all future captures), the inscribed Soddy
    sub-circles and concentric Apollonian core rings are directly parameterized by the exact
    curvature ratios derived from ``bends = (k1, k2, k3, k4)``, guaranteeing distinct PNG payloads
    and hashes for distinct curvature tuples while preserving exact D_{fold_n} symmetry.
    ``incorporate_bends=False`` reproduces the pre-R1 frozen Stage-1 live receipt image bytes
    strictly for zero-API-spend offline replay against the immutable Stage-1 receipt shards.
    """
    w04_info = verify_descartes_integer_tuple(bends)
    cx = (GEO_SIZE - 1) / 2.0
    cy = (GEO_SIZE - 1) / 2.0
    r_outer = 186.0

    mask_c = Canvas(GEO_SIZE, GEO_SIZE, bg=(0, 0, 0))
    mask_c.fill_circle(cx, cy, r_outer, (255, 255, 255))
    gt_mask = (mask_c.rgb[:, :, 0] > 127).astype(np.uint8)

    canvas = Canvas(GEO_SIZE, GEO_SIZE, bg=(248, 250, 252))
    canvas.stroke_rect(12, 12, GEO_SIZE - 12, GEO_SIZE - 12, (203, 213, 225), thickness=2)
    canvas.fill_circle(cx, cy, r_outer, (29, 78, 216))
    # Symmetric inscribed Soddy/Steiner ring of fold_n mutually tangent circles inside outer disk!
    sin_pi_k = math.sin(math.pi / float(fold_n))
    r_ring = r_outer * sin_pi_k / (1.0 + sin_pi_k)
    d_ring = r_outer - r_ring
    r_core = max(14.0, d_ring - r_ring)
    canvas.fill_circle(cx, cy, r_core, (217, 119, 6))
    for k in range(fold_n):
        ang = (2.0 * math.pi * k) / float(fold_n)
        kx = cx + d_ring * math.cos(ang)
        ky = cy + d_ring * math.sin(ang)
        canvas.fill_circle(kx, ky, r_ring - 2.0, (30, 58, 138))
        canvas.stroke_circle(kx, ky, r_ring - 2.0, (254, 243, 199), thickness=2.5)
    if incorporate_bends:
        k1, k2, k3, k4 = bends
        abs_sum = float(abs(k1) + abs(k2) + abs(k3) + abs(k4))
        k_max = float(max(1, abs(k1), abs(k2), abs(k3), abs(k4)))
        # Exact D_{fold_n}-symmetric inner Apollonian rings & nested curvature-ratio Soddy disks
        r_inner_core = max(6.0, r_core * (0.28 + 0.52 * (float(abs(k2)) / k_max)))
        r_mid_ring = max(4.0, r_core * (0.18 + 0.45 * (float(abs(k3)) / abs_sum)))
        canvas.stroke_circle(cx, cy, r_inner_core, (254, 243, 199), thickness=2.0)
        canvas.fill_circle(cx, cy, r_mid_ring, (15, 23, 42))
        sub_r_ratio = 0.22 + 0.45 * (float(abs(k1) + abs(k2)) / (float(abs(k3) + abs(k4)) + 1.0))
        sub_r = max(4.0, min(r_ring - 6.0, (r_ring - 4.0) * sub_r_ratio))
        sat_d = max(0.0, (r_ring - 4.0) - sub_r) * (0.25 + 0.55 * (float(abs(k4)) / abs_sum))
        sat_r = max(3.0, sub_r * (0.35 + 0.45 * (float(abs(k2)) / float(max(1, abs(k2) + abs(k3))))))
        for k in range(fold_n):
            ang = (2.0 * math.pi * k) / float(fold_n)
            kx = cx + d_ring * math.cos(ang)
            ky = cy + d_ring * math.sin(ang)
            canvas.fill_circle(kx, ky, sub_r, (217, 119, 6))
            sx = kx + sat_d * math.cos(ang)
            sy = ky + sat_d * math.sin(ang)
            canvas.fill_circle(sx, sy, sat_r, (248, 250, 252))
    return canvas.to_png_bytes(), gt_mask, w04_info


def _render_w04_null_cluster(seed: int) -> tuple[bytes, np.ndarray]:
    """Matched randomized non-tangent asymmetric polygon+circle cluster breaking Descartes & D_n."""
    return _render_random_null_polygon(7, seed=seed)


# ---------------------------------------------------------------------------
# Build 64-Case Arm C Corpus (XT-03)
# ---------------------------------------------------------------------------


def build_geometric_corpus(
    *,
    save_assets: bool = False,
    frozen_stage1_w04_compat: bool = True,
) -> list[GeometricCase]:
    """Build 64 deterministic 512x512 Arm C cases:
      - 20 Girih Z[phi] & D_n rosettes (12 structured + 8 nulls)
      - 24 Chokwe Sona gcd(m,n) & mirror-wall surgery (16 structured + 8 nulls)
      - 20 hist0ria W02/W04 cyclic triangulation & Descartes packings (12 structured + 8 nulls)
    """
    zphi_cert = verify_girih_zphi_algebra()
    cases: list[GeometricCase] = []

    # 1. Girih half-Z[phi] & Islamic D_n rosettes (12 structured)
    girih_specs = (
        ("girih_d10_zphi_01", 10, 0.0, "D2", (29, 78, 216), (217, 119, 6), False, None),
        ("girih_d10_zphi_rot90", 10, math.pi / 2.0, "D2", (29, 78, 216), (217, 119, 6), False, "girih_d10_zphi_01"),
        ("girih_d10_zphi_rot36", 10, math.pi / 5.0, "D2", (29, 78, 216), (217, 119, 6), False, "girih_d10_zphi_01"),
        ("girih_d10_double_01", 10, 0.0, "D2", (15, 23, 42), (217, 119, 6), True, None),
        ("girih_d5_pentagram_01", 5, 0.0, "D1_H", (126, 34, 206), (245, 158, 11), False, None),
        ("girih_d5_double_01", 5, 0.0, "D1_H", (6, 95, 70), (217, 119, 6), True, None),
        ("rosette_d4_01", 4, 0.0, "D4", (29, 78, 216), (217, 119, 6), False, None),
        ("rosette_d6_01", 6, 0.0, "D2", (30, 64, 175), (217, 119, 6), False, None),
        ("rosette_d6_rot90", 6, math.pi / 2.0, "D2", (30, 64, 175), (217, 119, 6), False, "rosette_d6_01"),
        ("rosette_d8_01", 8, 0.0, "D4", (15, 118, 110), (217, 119, 6), True, None),
        ("rosette_d12_01", 12, 0.0, "D4", (30, 58, 138), (217, 119, 6), False, None),
        ("rosette_d12_rot90", 12, math.pi / 2.0, "D4", (30, 58, 138), (217, 119, 6), False, "rosette_d12_01"),
    )
    for cid, nf, phase, lsub, fc, rc, dbl, parent in girih_specs:
        png, gt = _render_girih_rosette(nf, phase_rad=phase, fill_color=fc, ring_color=rc, double_star=dbl)
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="girih_zphi",
                is_null=False,
                symmetry_group=f"D{nf}",
                fold_n=nf,
                lattice_subgroup=lsub,
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label=f"GIRIH_D{nf}",
                metadata={"zphi_algebra": zphi_cert, "double_star": dbl},
                equiv_parent_id=parent,
            )
        )

    # 8 matched Girih randomized polygon nulls
    for idx, nf in enumerate((4, 5, 6, 8, 10, 10, 12, 12)):
        cid = f"girih_null_{idx + 1:02d}"
        png, gt = _render_random_null_polygon(nf, seed=20261204 + idx * 31)
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="girih_null",
                is_null=True,
                symmetry_group=f"D{nf}",
                fold_n=nf,
                lattice_subgroup="D4" if nf in (4, 8, 12) else "D2",
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label="NULL_RANDOM",
                metadata={"matched_fold_n": nf},
            )
        )

    # 2. Chokwe Sona gcd(m, n) + Mirror-Wall Surgery (16 structured)
    sona_specs: tuple[tuple[str, int, int, tuple[tuple[str, int, int], ...]], ...] = (
        ("sona_2x3_gcd1", 2, 3, ()),
        ("sona_3x2_gcd1", 3, 2, ()),
        ("sona_3x4_gcd1", 3, 4, ()),
        ("sona_4x3_gcd1", 4, 3, ()),
        ("sona_2x5_gcd1", 2, 5, ()),
        ("sona_3x5_gcd1", 3, 5, ()),
        ("sona_2x2_gcd2", 2, 2, ()),
        ("sona_2x4_gcd2", 2, 4, ()),
        ("sona_3x3_gcd3", 3, 3, ()),
        ("sona_4x4_gcd4", 4, 4, ()),
        ("sona_4x6_gcd2", 4, 6, ()),
        ("sona_3x6_gcd3", 3, 6, ()),
        # Exact mirror-wall surgeries (cave-expedition#28):
        ("sona_2x2_surg_2to1", 2, 2, (("H", 0, 1),)),
        ("sona_2x3_surg_1to2", 2, 3, (("H", 0, 1),)),
        ("sona_2x4_surg_2to1", 2, 4, (("H", 0, 1),)),
        ("sona_3x3_surg_3to2", 3, 3, (("H", 0, 1),)),
    )
    for cid, sm, sn, mirrors in sona_specs:
        png, gt, n_loops = _render_sona_grid(sm, sn, internal_mirrors=mirrors)
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        fold_n = 4 if (sm == sn and not mirrors) else 2
        lsub = "D4" if (sm == sn and not mirrors) else "D2"
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="sona_gcd",
                is_null=False,
                symmetry_group=f"D{fold_n}",
                fold_n=fold_n,
                lattice_subgroup=lsub,
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label=f"SONA_{'SINGLE' if n_loops == 1 else 'MULTI'}_LOOP_{n_loops}",
                metadata={
                    "m": sm,
                    "n": sn,
                    "gcd_mn": math.gcd(sm, sn),
                    "exact_loop_count": n_loops,
                    "mirror_count": len(mirrors),
                    "is_single_loop": n_loops == 1,
                },
            )
        )

    # 8 matched Sona scrambled-topology nulls
    for idx, (sm, sn) in enumerate(((2, 3), (3, 4), (2, 2), (3, 3), (4, 4), (2, 4), (3, 5), (4, 6))):
        cid = f"sona_null_{idx + 1:02d}"
        png, gt = _render_sona_scrambled_null(sm, sn, seed=20261299 + idx * 43)
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        fold_n = 4 if sm == sn else 2
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="sona_null",
                is_null=True,
                symmetry_group=f"D{fold_n}",
                fold_n=fold_n,
                lattice_subgroup="D4" if sm == sn else "D2",
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label="NULL_RANDOM",
                metadata={"matched_m": sm, "matched_n": sn},
            )
        )

    # 3. hist0ria W02 (6 cases) & W04 (6 cases) = 12 structured + 8 nulls
    w02_specs = (
        ("w02_cyc4_triA", 4, "triA", "D4"),
        ("w02_cyc4_triB", 4, "triB", "D4"),
        ("w02_cyc6_triA", 6, "triA", "D2"),
        ("w02_cyc6_triB", 6, "triB", "D2"),
        ("w02_cyc8_triA", 8, "triA", "D4"),
        ("w02_cyc12_triA", 12, "triA", "D4"),
    )
    for cid, ns, var, lsub in w02_specs:
        png, gt, w02_meta = _render_w02_cyclic_triangulation(ns, var)
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="hist0ria_w02_w04",
                is_null=False,
                symmetry_group=f"D{ns}",
                fold_n=ns,
                lattice_subgroup=lsub,
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label=f"W02_CYCLIC_{ns}",
                metadata={"subfamily": "W02_wasan", **w02_meta},
            )
        )

    w04_specs = (
        ("w04_descartes_1223", (-1, 2, 2, 3), 4, "D4"),
        ("w04_descartes_2367", (-2, 3, 6, 7), 6, "D2"),
        ("w04_descartes_3588", (-3, 5, 8, 8), 8, "D4"),
        ("w04_descartes_452021", (-4, 5, 20, 21), 6, "D2"),
        ("w04_soddy_hexlet_6", (-1, 2, 2, 3), 6, "D2"),
        ("w04_apollonian_12", (-3, 5, 8, 8), 12, "D4"),
    )
    for cid, bends, nf, lsub in w04_specs:
        # Frozen Stage-1 live API shards were captured before R1 curvature rendering; pass
        # frozen_stage1_w04_compat=False on fresh live runs to emit bend-distinct PNGs.
        png, gt, w04_meta = _render_w04_descartes_packing(
            bends,
            nf,
            incorporate_bends=not frozen_stage1_w04_compat,
        )
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="hist0ria_w02_w04",
                is_null=False,
                symmetry_group=f"D{nf}",
                fold_n=nf,
                lattice_subgroup=lsub,
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label=f"W04_DESCARTES_D{nf}",
                metadata={"subfamily": "W04_descartes", **w04_meta},
            )
        )

    # 8 matched hist0ria nulls
    for idx in range(8):
        cid = f"hist0ria_null_{idx + 1:02d}"
        nf = (4, 6, 8, 12, 4, 6, 8, 12)[idx]
        png, gt = _render_w04_null_cluster(seed=20261377 + idx * 53)
        rel = f"assets/geometric/{cid}.png"
        if save_assets:
            write_lf_file_atomic(STUDY_DIR / rel, png)
        cases.append(
            GeometricCase(
                case_id=cid,
                domain="hist0ria_null",
                is_null=True,
                symmetry_group=f"D{nf}",
                fold_n=nf,
                lattice_subgroup="D4" if nf in (4, 8, 12) else "D2",
                png_rel_path=rel,
                png_bytes=png,
                gt_mask=gt,
                expected_topology_label="NULL_RANDOM",
                metadata={"matched_fold_n": nf},
            )
        )

    return cases


# ---------------------------------------------------------------------------
# Zero-Oracle Blind Foreground Selection & Exact-Q / Continuous D_n Metrics
# ---------------------------------------------------------------------------


def exact_q_lattice_dihedral_defect(mask: np.ndarray, lattice_subgroup: str) -> dict[str, Any]:
    require(
        lattice_subgroup in ("D1_H", "D2", "D4"),
        "ERR_EXACT_Q_SUBGROUP",
        f"unsupported lattice_subgroup {lattice_subgroup!r} (expected D1_H, D2, or D4)",
    )
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    area = int(m.sum())
    if area <= 0:
        return {
            "area_px": 0,
            "exact_q_defect": "1/1",
            "exact_q_defect_float": 1.0,
            "centroid_dx_q": "0/1",
            "centroid_dy_q": "0/1",
            "centroid_offset_px": 0.0,
        }
    ys, xs = np.nonzero(m)
    sum_2dx = int(np.sum(2 * xs - (w - 1)))
    sum_2dy = int(np.sum(2 * ys - (h - 1)))
    dx_q = Fraction(sum_2dx, 2 * area)
    dy_q = Fraction(sum_2dy, 2 * area)
    offset_px = round(math.hypot(float(dx_q), float(dy_q)), 4)

    if lattice_subgroup == "D1_H":
        transforms = [m[::-1, :]]
    elif lattice_subgroup == "D2":
        transforms = [m[::-1, :], m[:, ::-1], m[::-1, ::-1]]
    else:
        transforms = [
            m[::-1, :],
            m[:, ::-1],
            m.T,
            m[::-1, ::-1].T,
            np.rot90(m, 1),
            np.rot90(m, 2),
            np.rot90(m, 3),
        ]
    total_xor = sum(int(np.sum(m ^ tm)) for tm in transforms)
    defect_q = Fraction(total_xor, 2 * area * len(transforms))
    return {
        "area_px": area,
        "exact_q_defect": f"{defect_q.numerator}/{defect_q.denominator}",
        "exact_q_defect_float": round(float(defect_q), 6),
        "centroid_dx_q": f"{dx_q.numerator}/{dx_q.denominator}",
        "centroid_dy_q": f"{dy_q.numerator}/{dy_q.denominator}",
        "centroid_offset_px": offset_px,
    }


def continuous_dn_defect(mask: np.ndarray, fold_n: int) -> float:
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    area = int(m.sum())
    if area <= 0:
        return 1.0
    ys, xs = np.nonzero(m)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    ops: list[tuple[float, bool]] = []
    if fold_n == 1:
        ops.append((0.0, True))
    else:
        for k in range(1, fold_n):
            ops.append(((2.0 * math.pi * k) / float(fold_n), False))
        for k in range(fold_n):
            ops.append(((math.pi * k) / float(fold_n), True))
    defects: list[float] = []
    for theta, is_ref in ops:
        c = math.cos(theta)
        s = math.sin(theta)
        if is_ref:
            c2 = math.cos(2.0 * theta)
            s2 = math.sin(2.0 * theta)
            nx = np.rint(cx + dx * c2 + dy * s2).astype(np.int32)
            ny = np.rint(cy + dx * s2 - dy * c2).astype(np.int32)
        else:
            nx = np.rint(cx + dx * c - dy * s).astype(np.int32)
            ny = np.rint(cy + dx * s + dy * c).astype(np.int32)
        in_b = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
        hits = np.zeros(len(xs), dtype=np.uint8)
        hits[in_b] = m[ny[in_b], nx[in_b]]
        matched = int(hits.sum())
        defects.append(1.0 - float(matched) / float(area))
    return round(float(statistics.mean(defects)), 6)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    ma = a > 0
    mb = b > 0
    union = int(np.sum(ma | mb))
    if union == 0:
        return 0.0
    return round(float(np.sum(ma & mb)) / float(union), 6)


def select_mask_zero_oracle_blind(
    img_rgb: np.ndarray,
    prompt_candidates: list[tuple[str, list[DecodedMaskRegion]]],
) -> tuple[np.ndarray, str, bool]:
    """Strictly ZERO-ORACLE blind foreground mask selection (never touches ground truth!).

    1. Estimate background RGB from the 4 corner 8x8 patches.
    2. Within each prompt, take largest-area candidate mask.
    3. Reject majority-background figure-ground inversions (bg_match_frac >= 0.50).
    4. Select the valid mask with maximum non-background foreground pixel count.
    """
    h, w, _ = img_rgb.shape
    corners = np.concatenate(
        [
            img_rgb[:8, :8].reshape(-1, 3),
            img_rgb[:8, w - 8 :].reshape(-1, 3),
            img_rgb[h - 8 :, :8].reshape(-1, 3),
            img_rgb[h - 8 :, w - 8 :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(corners, axis=0).astype(np.float32)
    is_bg = np.linalg.norm(img_rgb.astype(np.float32) - bg_rgb.reshape(1, 1, 3), axis=2) < 12.0

    best_mask = np.zeros((h, w), dtype=np.uint8)
    best_prompt = "none"
    best_fg_px = -1
    any_inverted = False

    for p_name, regs in prompt_candidates:
        if not regs:
            continue
        top_reg = max(regs, key=lambda r: r.pixel_area)
        m = top_reg.full_frame_mask(w, h)
        area = int(m.sum())
        if area <= 0:
            continue
        bg_in_mask = int(np.sum((m > 0) & is_bg))
        bg_frac = float(bg_in_mask) / float(area)
        if bg_frac >= 0.50:
            any_inverted = True
            continue
        fg_px = area - bg_in_mask
        if fg_px > best_fg_px:
            best_fg_px = fg_px
            best_mask = m
            best_prompt = p_name

    return best_mask, best_prompt, any_inverted


def build_arm_c_vlm_prompt(case: GeometricCase) -> str:
    """Strictly zero-oracle blind VLM prompt (NEVER reveals domain, null status, or ground truth!)."""
    return (
        "Inspect this 512x512 geometric figure carefully without external hints. "
        "Determine: (1) whether the figure has exact regular geometric/lattice symmetry (symmetric=true) "
        "or is an irregular/randomized asymmetric shape (symmetric=false), "
        "(2) the primary rotational/dihedral symmetry fold order (integer 1..12, or 0 if irregular), "
        "(3) if it is a woven grid loop drawing, estimate the number of disjoint closed loops (integer >=1, else 0). "
        'Reply ONLY with strict JSON: {"symmetric": true/false, "fold_order": <int>, "loop_count": <int>}.'
    )


def score_arm_c_vlm_output(case: GeometricCase, output_text: str) -> dict[str, Any]:
    raw = output_text or ""
    parsed: dict[str, Any] = {}
    s_idx = raw.find("{")
    e_idx = raw.rfind("}")
    if s_idx >= 0 and e_idx > s_idx:
        try:
            obj = parse_json_strict_text(raw[s_idx : e_idx + 1])
            if isinstance(obj, dict):
                parsed = obj
        except (SafeIOError, ValueError, TypeError):
            parsed = {}
    pred_sym = parsed.get("symmetric")
    sym_correct = (type(pred_sym) is bool) and (pred_sym == (not case.is_null))
    pred_fold = parsed.get("fold_order")
    expected_fold = 0 if case.is_null else case.fold_n
    fold_exact = (type(pred_fold) is int) and (pred_fold == expected_fold)
    pred_loops = parsed.get("loop_count")
    expected_loops = int(case.metadata.get("exact_loop_count", 0)) if case.domain == "sona_gcd" else 0
    loop_exact = (type(pred_loops) is int) and (pred_loops == expected_loops)
    return {
        "symmetric_pred": pred_sym if type(pred_sym) is bool else None,
        "symmetric_correct": sym_correct,
        "fold_pred": pred_fold if type(pred_fold) is int else None,
        "fold_compatible": fold_exact,
        "loop_pred": pred_loops if type(pred_loops) is int else None,
        "loop_exact": loop_exact,
    }


def run_geometric_portal(
    *,
    live: bool = False,
    max_budget_usd: float = 4.0,
    vlm_models: tuple[str, ...] = ("muse-ember-1.0", "muse-spark-1.3"),
    only_case_ids: set[str] | None = None,
    save_assets: bool = False,
    max_workers: int = 12,
) -> dict[str, Any]:
    cases = build_geometric_corpus(save_assets=save_assets)
    if only_case_ids is not None:
        cases = [c for c in cases if c.case_id in only_case_ids]

    receipts_path = STUDY_DIR / "receipts" / "arm_c_receipts.json"
    store = MetaReceiptStore(
        receipts_path,
        live=live,
        max_budget_usd=min(max_budget_usd, HARD_CAP_USD),
        flush_every=20,
    )

    # Phase 1: Live (or cached) sam-3.1 calls across uniform zero-oracle prompts
    sam_tasks: list[tuple[str, bytes, str]] = []
    for c in cases:
        for p_name, p_text in ARM_C_UNIFORM_PROMPTS:
            sam_tasks.append((f"geo:{c.case_id}:{p_name}", c.png_bytes, p_text))

    if live and max_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(store.segment_sam31, ck, png, pr) for ck, png, pr in sam_tasks]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        store.flush()
    else:
        for ck, png, pr in sam_tasks:
            store.segment_sam31(ck, png, pr)
        if live:
            store.flush()

    # Phase 2: Live (or cached) zero-oracle VLM classification
    vlm_tasks: list[tuple[str, str, bytes, str]] = []
    for model in vlm_models:
        for c in cases:
            vlm_tasks.append((f"geo_vlm:{c.case_id}:{model}", model, c.png_bytes, build_arm_c_vlm_prompt(c)))

    if live and max_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(store.query_vlm, ck, m, png, pr) for ck, m, png, pr in vlm_tasks]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        store.flush()
    else:
        for ck, m, png, pr in vlm_tasks:
            store.query_vlm(ck, m, png, pr)
        if live:
            store.flush()

    # Phase 3: Compute zero-oracle blind symmetry & topological equivariance metrics
    from sam31_client import decode_png_rgb

    rows: list[dict[str, Any]] = []
    by_domain: dict[str, list[dict[str, Any]]] = {}
    vlm_acc: dict[str, dict[str, int]] = {
        m: {"sym_correct": 0, "total": 0, "sona_sym_correct": 0, "sona_total": 0, "girih_sym_correct": 0, "girih_total": 0}
        for m in vlm_models
    }

    for c in cases:
        img_rgb = decode_png_rgb(c.png_bytes)
        prompt_cands: list[tuple[str, list[DecodedMaskRegion]]] = []
        for p_name, p_text in ARM_C_UNIFORM_PROMPTS:
            ent = store.segment_sam31(f"geo:{c.case_id}:{p_name}", c.png_bytes, p_text)
            prompt_cands.append((p_name, decode_sam31_entry(ent)))

        blind_mask, chosen_prompt, any_inv = select_mask_zero_oracle_blind(img_rgb, prompt_cands)
        gt_eq = exact_q_lattice_dihedral_defect(c.gt_mask, c.lattice_subgroup)
        sam_eq = exact_q_lattice_dihedral_defect(blind_mask, c.lattice_subgroup)
        gt_dn = continuous_dn_defect(c.gt_mask, c.fold_n)
        sam_dn = continuous_dn_defect(blind_mask, c.fold_n)
        iou = mask_iou(blind_mask, c.gt_mask)

        vlm_scores: dict[str, Any] = {}
        for m in vlm_models:
            vent = store.entries()[f"geo_vlm:{c.case_id}:{m}"]
            sc = score_arm_c_vlm_output(c, str(vent["output_text"]))
            vlm_scores[m] = sc
            vlm_acc[m]["total"] += 1
            if sc["symmetric_correct"]:
                vlm_acc[m]["sym_correct"] += 1
            if c.domain in ("sona_gcd", "sona_null"):
                vlm_acc[m]["sona_total"] += 1
                if sc["symmetric_correct"]:
                    vlm_acc[m]["sona_sym_correct"] += 1
            if c.domain in ("girih_zphi", "girih_null"):
                vlm_acc[m]["girih_total"] += 1
                if sc["symmetric_correct"]:
                    vlm_acc[m]["girih_sym_correct"] += 1

        row = {
            "case_id": c.case_id,
            "domain": c.domain,
            "is_null": c.is_null,
            "symmetry_group": c.symmetry_group,
            "fold_n": c.fold_n,
            "lattice_subgroup": c.lattice_subgroup,
            "selected_prompt": chosen_prompt,
            "any_background_inverted": any_inv,
            "blind_gt_iou": iou,
            "gt_dn_defect": gt_dn,
            "sam31_dn_defect": sam_dn,
            "gt_exact_q_defect": gt_eq["exact_q_defect"],
            "sam31_exact_q_defect": sam_eq["exact_q_defect"],
            "sam31_exact_q_defect_float": sam_eq["exact_q_defect_float"],
            "sam31_centroid_offset_px": sam_eq["centroid_offset_px"],
            "expected_topology_label": c.expected_topology_label,
            "vlm_scores": vlm_scores,
        }
        rows.append(row)
        by_domain.setdefault(c.domain, []).append(row)

    def _domain_agg(dom: str) -> dict[str, Any]:
        items = by_domain.get(dom, [])
        if not items:
            return {
                "n": 0,
                "mean_iou": 0.0,
                "mean_sam31_dn_defect": 1.0,
                "median_sam31_dn_defect": 1.0,
                "mean_gt_dn_defect": 1.0,
                "mean_exact_q_defect": 1.0,
            }
        return {
            "n": len(items),
            "mean_iou": round(statistics.mean(r["blind_gt_iou"] for r in items), 6),
            "mean_sam31_dn_defect": round(statistics.mean(r["sam31_dn_defect"] for r in items), 6),
            "median_sam31_dn_defect": round(statistics.median(r["sam31_dn_defect"] for r in items), 6),
            "mean_gt_dn_defect": round(statistics.mean(r["gt_dn_defect"] for r in items), 6),
            "mean_exact_q_defect": round(statistics.mean(r["sam31_exact_q_defect_float"] for r in items), 6),
        }

    dom_summary = {d: _domain_agg(d) for d in sorted(by_domain.keys())}

    def _safe_ratio(null_dom: str, struct_dom: str, field: str = "mean_sam31_dn_defect") -> float:
        nd = dom_summary.get(null_dom, {}).get(field, 0.0)
        sd = dom_summary.get(struct_dom, {}).get(field, 1.0)
        return round(float(nd) / max(1e-6, float(sd)), 4)

    girih_ratio = _safe_ratio("girih_null", "girih_zphi")
    sona_ratio = _safe_ratio("sona_null", "sona_gcd")
    hist0ria_ratio = _safe_ratio("hist0ria_null", "hist0ria_w02_w04")
    girih_med_ratio = _safe_ratio("girih_null", "girih_zphi", "median_sam31_dn_defect")
    sona_med_ratio = _safe_ratio("sona_null", "sona_gcd", "median_sam31_dn_defect")
    hist0ria_med_ratio = _safe_ratio("hist0ria_null", "hist0ria_w02_w04", "median_sam31_dn_defect")

    vlm_summary = {
        m: {
            "total": st["total"],
            "sym_accuracy": round(st["sym_correct"] / max(1, st["total"]), 4),
            "girih_sym_accuracy": round(st["girih_sym_correct"] / max(1, st["girih_total"]), 4),
            "sona_sym_accuracy": round(st["sona_sym_correct"] / max(1, st["sona_total"]), 4),
        }
        for m, st in vlm_acc.items()
    }

    det_payload = {
        "schema": "arm_c_geometric_scale.v2",
        "total_cases": len(cases),
        "selection_protocol": "zero_oracle_blind_foreground_v1",
        "domain_summary": dom_summary,
        "signal_ratios_null_over_structured": {
            "girih_zphi_null_ratio": girih_ratio,
            "sona_gcd_null_ratio": sona_ratio,
            "hist0ria_w02_w04_null_ratio": hist0ria_ratio,
            "girih_zphi_median_ratio": girih_med_ratio,
            "sona_gcd_median_ratio": sona_med_ratio,
            "hist0ria_w02_w04_median_ratio": hist0ria_med_ratio,
        },
        "vlm_zero_oracle_summary": vlm_summary,
        "receipted_cost_usd": store.total_cached_cost_usd(),
        "cases": rows,
    }
    full = dict(det_payload)
    full["deterministic_sha256"] = sha256_bytes(canonical_json_bytes(det_payload))
    return full


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Arm C XT-03 Girih/Sona/W02-W04 Portal")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--offline", action="store_true")
    parser.add_argument("--max-budget-usd", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke-stratified", action="store_true")
    parser.add_argument("--materialize-assets", action="store_true")
    args = parser.parse_args(argv)

    only_ids: set[str] | None = None
    if args.smoke_stratified:
        only_ids = {
            "girih_d10_zphi_01",
            "girih_null_01",
            "sona_2x3_gcd1",
            "sona_2x2_gcd2",
            "sona_null_01",
            "w02_cyc6_triA",
            "w04_descartes_1223",
            "hist0ria_null_01",
        }

    res = run_geometric_portal(
        live=args.live,
        max_budget_usd=args.max_budget_usd,
        only_case_ids=only_ids,
        save_assets=args.materialize_assets,
        max_workers=args.workers,
    )
    if not args.smoke_stratified:
        save_json_pretty_lf(STUDY_DIR / "receipts" / "arm_c_results.json", res)

    summary_out = {
        "total_cases": res["total_cases"],
        "domain_summary": res["domain_summary"],
        "signal_ratios_null_over_structured": res["signal_ratios_null_over_structured"],
        "vlm_zero_oracle_summary": res["vlm_zero_oracle_summary"],
        "receipted_cost_usd": res["receipted_cost_usd"],
        "deterministic_sha256": res["deterministic_sha256"],
    }
    sys.stdout.write(json.dumps(summary_out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
