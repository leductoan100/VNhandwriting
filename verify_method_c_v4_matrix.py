"""
Method C (v4) Dual-Form Monotonic Cursive & Ductus-Exact Anchor Matrix (`verify_method_c_v4_matrix.py`).
Implements all approved v4 upgrades from user's 9 reference drawings + praised 'đảng'/'trách' aesthetics:
  1. Rebuilt `v` with crisp open counter-clockwise upper-right loop knot + short horizontal exit (`y ~ 215`),
     and cleaned upper-left curved arch hook (`y ~ 185`).
  2. Cleaned `o` (100% removal of stray 1-2 o'clock antenna outside the closed oval via hole-distance guard).
  3. Cleaned `s` (100% removal of stray bottom-left horizontal tick so diagonal starts cleanly at `y ~ 78`).
  4. User-locked Entry/Exit Anchor Rules:
     - `NO_ENTRY_SET = {"a", "c", "d", "dcroat", "g", "o", "q"}` (NO Green Entry dot; incoming strokes kiss outer-left wall).
     - `NO_EXIT_SET  = {"o", "q", "s"}` (NO Red Exit dot; tight natural spacing before next letter).
     - `e`: Red Exit dot fixed strictly to bottom-right upturned exit tip (`y ~ 75-85`, NEVER upper-right back);
            `Medial(e)` trims protruding lower-left entry stub cleanly.
     - `x`: Green Entry dot at bottom-left tip (`y ~ 48`), Red Exit dot at bottom-right tip (`y ~ 48`),
            connecting forward seamlessly (`x -> â` in `xây`, `x -> u`, `x -> e`).
     - `s`: Green Entry dot at clean bottom-left diagonal start (`y ~ 78`), NO Red Exit dot.
  5. High-Knot Concave Hammock Connector (`v, b -> e/ê, i/ı, u/ư, a/o`):
     - `v/b -> ệ`: gentle downward concave arc from knot bottom (`y ~ 205`) into `Medial(e)` waist (`y ~ 122`).
     - `v/b -> i`: smooth U-hammock dipping to `y ~ 158` then lifting into `Medial(i)` stem (`y ~ 218`).
  6. Eliminated ALL 11 hidden skipped welds on `... -> y`, `... -> t`, `... -> i/ı`:
     - Cleanly trims left lead-in diagonals in `Medial(y)`, `Medial(t)`, `Medial(i/dotlessi)` so `core_xmin`
       reflects the true letter core, raises sanity cap, and runs an automatic Connected-Component Continuity Audit
       proving 100% of connected pairs are unbroken!

Does NOT overwrite production font files yet.
"""

import math
import os
import cv2
import numpy as np

from stroke_engine import catmull_rom_chain
import personal_glyph_studio as pgs
from compare_4col_methods import (
    build_enlarged_separated_marks,
    compose_vowel_method_C,
    select_natural_benchmark_crops,
)
from verify_method_c_v2 import (
    LOW_UP_EXIT_SET,
    HIGH_CURVE_EXIT_SET,
    reconstruct_method_C_v2,
)

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
OUT_V4_PATH = os.path.join(PROJ, "work", "verify_method_c_v4_matrix.png")

# User-locked Entry & Exit sets
NO_ENTRY_SET = {"a", "c", "d", "dcroat", "g", "o", "q"}
NO_EXIT_SET = {"o", "q", "s"}
LOW_UP_WITH_X = LOW_UP_EXIT_SET | {"x"}


def _extract_holes(mask_yup: np.ndarray) -> np.ndarray:
    cnts, hier = cv2.findContours(mask_yup, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = np.zeros_like(mask_yup)
    if hier is not None:
        for k in range(len(cnts)):
            if hier[0][k][3] != -1 and cv2.contourArea(cnts[k]) >= 35.0:
                cv2.drawContours(holes, [cnts[k]], -1, 255, -1)
    return holes


def clean_o_remove_outer_antenna(mask_yup: np.ndarray, ox: int, oy: int):
    """
    Remove any stray 1-2 o'clock connector antenna sticking outside the closed oval of `o`,
    using distance from `o`'s inner counter hole (100% lossless on `o`'s real organic ring!).
    """
    holes = _extract_holes(mask_yup)
    if np.count_nonzero(holes) < 100:
        return mask_yup, ox, oy

    hys, hxs = np.where(holes > 0)
    hcx = float(np.mean(hxs))
    hcy = float(np.mean(hys))

    dist_from_hole = cv2.distanceTransform((holes == 0).astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.where(mask_yup > 0)
    # Measure natural oval ring thickness on the 3 clean quadrants (exclude upper-right `x > hcx` & `y > hcy`)
    clean_q = ~((xs > hcx + 8.0) & (ys > hcy + 8.0))
    if np.any(clean_q):
        ring_max = float(np.percentile(dist_from_hole[ys[clean_q], xs[clean_q]], 98))
    else:
        ring_max = 52.0

    # Clip outward antenna pixels in upper-right quadrant beyond `ring_max + 2.5 UPM`
    cleaned = mask_yup.copy()
    yy, xx = np.ogrid[: mask_yup.shape[0], : mask_yup.shape[1]]
    ur_mask = (xx > hcx + 6.0) & (yy > hcy + 6.0) & (dist_from_hole > (ring_max + 2.5))
    cleaned[ur_mask] = 0

    sm = cv2.GaussianBlur(cleaned.astype(np.float32), (5, 5), 1.0)
    _, bw = cv2.threshold(sm, 120.0, 255, cv2.THRESH_BINARY)
    out_u8 = bw.astype(np.uint8)
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(out_u8, connectivity=8)
    if nl > 2:
        mc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        out_u8 = ((lbl == mc).astype(np.uint8)) * 255
    return pgs._finalize_yup_origin("o", out_u8, 0.0, pgs.XH, 0.0)


def clean_s_remove_left_flat_tick(mask_yup: np.ndarray, ox: int, oy: int):
    """
    Remove the tiny flat horizontal stub sticking left at the bottom-left of `s` (`y < 86` left of
    the slanted rising diagonal), matching user's corrected `s` (`media_1795081462224_a24d2844.png`).
    """
    ys, xs = np.where(mask_yup > 0)
    if len(xs) < 20:
        return mask_yup, ox, oy
    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    # Find the diagonal's left edge in `y in [105..140]` and extrapolate smoothly down to `y = 68`
    b_hi = (y_u >= 115.0) & (y_u <= 140.0)
    b_lo = (y_u >= 92.0) & (y_u <= 115.0)
    if np.any(b_hi) and np.any(b_lo):
        x_hi = float(np.percentile(x_u[b_hi], 8))
        x_lo = float(np.percentile(x_u[b_lo], 8))
        # Clean cut at `y < 86` to the left of `x_cut_start`
        x_cut_start = max(x_u.min() + 44.0, x_lo - 12.0)
    else:
        x_cut_start = float(x_u.min()) + 50.0

    cleaned = mask_yup.copy()
    for ry in range(cleaned.shape[0]):
        yu = float(ry + oy)
        if yu < 96.0:
            # Diagonal trim line removing the flat horizontal foot protruding left
            xcut = x_cut_start + 0.55 * max(0.0, 82.0 - yu)
            c0 = max(0, int(round(xcut - ox)))
            if c0 > 0:
                cleaned[ry, : min(c0, cleaned.shape[1])] = 0

    sm = cv2.GaussianBlur(cleaned.astype(np.float32), (5, 5), 0.9)
    _, bw = cv2.threshold(sm, 120.0, 255, cv2.THRESH_BINARY)
    out_u8 = bw.astype(np.uint8)
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(out_u8, connectivity=8)
    if nl > 2:
        mc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        out_u8 = ((lbl == mc).astype(np.uint8)) * 255
    return pgs._finalize_yup_origin("s", out_u8, 0.0, pgs.XH, 0.0)


def build_clean_v_with_open_knot_v4(raw_v_mask: np.ndarray, ox: int, oy: int):
    """
    Reconstruct `v` preserving 100% of the real lower U-bowl & slanted legs from Method C while:
      1. Extending a clean curved upper-left entrance hook (`y ~ 185` arching smoothly up to `x-height ~ 295`),
      2. Replacing the plugged solid top-right ink blob (`y >= 225` on the right half) with a crisp
         counter-clockwise open loop knot (`nút thắt tròn mở lỗ nhỏ`) + short horizontal exit tail (`y ~ 218`),
         matching user's exact reference drawing (`media_1795080838184_70469d2b.png`)!
    Returns: `(init_fin, vox, voy, knot_exit_x, knot_exit_y)`
    """
    ys, xs = np.where(raw_v_mask > 0)
    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    # Locate real left stem (`y in [80..220]`, left half) and real right rising wall (`y in [140..220]`, right half)
    x_mid = 0.5 * (float(x_u[(y_u >= 40) & (y_u <= 220)].min()) + float(x_u[(y_u >= 40) & (y_u <= 220)].max()))
    l_band = (y_u >= 150.0) & (y_u <= 225.0) & (x_u < x_mid)
    r_band = (y_u >= 150.0) & (y_u <= 225.0) & (x_u >= x_mid)

    x_left_stem = float(np.median(x_u[l_band])) if np.any(l_band) else 90.0
    x_right_wall = float(np.median(x_u[r_band])) if np.any(r_band) else 285.0

    # Shave off ONLY the old stubby upper-left lip (`y >= 230, x < x_left_stem - 10`)
    # and the plugged upper-right blob (`y >= 218, x >= x_right_wall - 40`)
    base_body = raw_v_mask.copy()
    for ry in range(base_body.shape[0]):
        yu = float(ry + oy)
        if yu >= 218.0:
            c_r = max(0, int(round((x_right_wall - 48.0) - ox)))
            if c_r < base_body.shape[1]:
                base_body[ry, c_r:] = 0
        if yu >= 235.0:
            c_l = max(0, int(round((x_left_stem - 6.0) - ox)))
            if c_l > 0:
                base_body[ry, : min(c_l, base_body.shape[1])] = 0

    # Pad generously for the new curved left entrance hook & upper-right open knot + short horizontal exit
    hook_x0 = x_left_stem - 66.0
    exit_x_end = x_right_wall + 88.0
    pad_l = int(math.ceil(max(0.0, ox - (hook_x0 - 26.0)))) + 10
    pad_r = int(math.ceil(max(0.0, (exit_x_end + 26.0) - (ox + base_body.shape[1])))) + 10
    pad_t = int(math.ceil(max(0.0, 345.0 - (oy + base_body.shape[0])))) + 10

    canvas = np.pad(base_body, ((0, pad_t), (pad_l, pad_r)), mode="constant", constant_values=0).astype(np.float32)
    nox = ox - pad_l
    noy = oy

    # 1. Draw crisp upper-left curved entrance arch (`y ~ 185 -> 296 -> smoothly joins left stem at y ~ 225`)
    ctrl_left = np.array([
        [hook_x0, 184.0],
        [x_left_stem - 44.0, 248.0],
        [x_left_stem - 16.0, 294.0],
        [x_left_stem + 4.0, 276.0],
        [x_left_stem + 2.0, 212.0],
    ], dtype=np.float64)
    dense_left = catmull_rom_chain(ctrl_left, samples_per_seg=16)
    for k_i, pt in enumerate(dense_left):
        u = k_i / max(1, len(dense_left) - 1)
        rad = 14.5 + 3.0 * u
        cx, cy = int(round(pt[0] - nox)), int(round(pt[1] - noy))
        if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
            cv2.circle(canvas, (cx, cy), int(round(rad)), 255.0, -1, lineType=cv2.LINE_AA)

    # 2. Draw crisp counter-clockwise open upper-right knot (`nút thắt mở lỗ`) + short horizontal exit (`y ~ 220`)
    #    Path: real right rising wall (x_r, 195) -> up-right (x_r + 8, 258) -> top (x_r - 12, 298)
    #          -> left side (x_r - 48, 260) -> bottom of knot (x_r - 22, 208) -> crosses right wall (x_r + 16, 214)
    #          -> short clean horizontal exit tail (x_r + 80, 222)
    xr = x_right_wall + 4.0
    ctrl_knot = np.array([
        [xr - 8.0, 190.0],
        [xr + 8.0, 248.0],
        [xr + 2.0, 286.0],
        [xr - 22.0, 298.0],
        [xr - 48.0, 274.0],
        [xr - 50.0, 236.0],
        [xr - 24.0, 208.0],
        [xr + 16.0, 213.0],
        [xr + 52.0, 219.0],
        [xr + 80.0, 223.0],
    ], dtype=np.float64)
    dense_knot = catmull_rom_chain(ctrl_knot, samples_per_seg=14)
    for k_i, pt in enumerate(dense_knot):
        u = k_i / max(1, len(dense_knot) - 1)
        # Slightly slender around loop crown so inner white hole stays crisp & readable
        rad = 15.0 if u < 0.15 else (13.8 if u < 0.78 else (14.2 - 1.8 * ((u - 0.78) / 0.22)))
        cx, cy = int(round(pt[0] - nox)), int(round(pt[1] - noy))
        if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
            cv2.circle(canvas, (cx, cy), int(round(rad)), 255.0, -1, lineType=cv2.LINE_AA)

    # Explicitly carve crisp inner white loop eye inside the knot (`cx = xr - 22, cy = 256, rx = 14, ry = 17`)
    eye_cx = int(round((xr - 22.0) - nox))
    eye_cy = int(round(256.0 - noy))
    cv2.ellipse(canvas, (eye_cx, eye_cy), (14, 17), -12, 0, 360, 0.0, -1, lineType=cv2.LINE_AA)

    canvas_sm = cv2.GaussianBlur(canvas, (5, 5), 1.05)
    _, v_bw = cv2.threshold(canvas_sm, 118.0, 255, cv2.THRESH_BINARY)
    v_u8 = v_bw.astype(np.uint8)
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(v_u8, connectivity=8)
    if nl > 2:
        mc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        v_u8 = ((lbl == mc).astype(np.uint8)) * 255

    v_fin, vox, voy = pgs._finalize_yup_origin("v", v_u8, 0.0, pgs.XH, 0.0)
    return v_fin, vox, voy


def build_clean_i_and_dotlessi_v4(stem_mask_yup: np.ndarray, ox: int, oy: int):
    """
    Construct `dotlessi` (`ı`) and `i` matching user's exact diagram (`media_1795071858208_3edaf783.png`):
      1. `Medial(dotlessi)` & `Medial(i)` have a 100% pure, full-weight slanted stem (`~34 UPM` wide)
         with ZERO left lead-in nub (`so core_xmin lands right on the stem and NEVER inflates dx!`).
      2. `Initial(dotlessi)` & `Initial(i)` add the crisp mid-left diagonal lead-in (`nét hất đầu chữ i`)
         from `(x_top - 48, y = 148)` rising up-right into `(x_top - 4, y = y_top - 12)`.
      3. `i` places its crisp round dot directly centered on the slant axis above the stem top.
    """
    ys, xs = np.where(stem_mask_yup > 0)
    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    top_band = (y_u >= 230) & (y_u <= 325)
    x_top = float(np.median(x_u[top_band])) if np.any(top_band) else float(np.median(x_u))
    y_top = float(np.percentile(y_u[top_band], 85)) if np.any(top_band) else 295.0

    bot_band = (y_u >= 0) & (y_u <= 60)
    x_bot = float(np.percentile(x_u[bot_band], 28)) if np.any(bot_band) else (x_top - 36.0)
    y_bot = float(np.percentile(y_u[bot_band], 20)) if np.any(bot_band) else 18.0

    # Shave any tiny raw left nub sticking left of the slanted stem centerline (`x < x_stem(y) - 18.5`)
    stem_clean = stem_mask_yup.copy()
    for ry in range(stem_clean.shape[0]):
        yu = float(ry + oy)
        t_y = np.clip((yu - y_bot) / max(1.0, y_top - y_bot), 0.0, 1.0)
        x_center = x_bot * (1.0 - t_y) + x_top * t_y
        xcut = x_center - 19.0
        c0 = max(0, int(round(xcut - ox)))
        if c0 > 0:
            stem_clean[ry, : min(c0, stem_clean.shape[1])] = 0

    # Reinforce core slanted downstroke stem (`~34 UPM` solid full weight)
    stem_reinf = stem_clean.astype(np.float32)
    ctrl_stem = np.array([
        [x_top, y_top - 8.0],
        [0.52 * x_top + 0.48 * x_bot - 2.0, 0.50 * (y_top + y_bot)],
        [x_bot + 2.0, y_bot + 4.0],
    ], dtype=np.float64)
    for pt_s in catmull_rom_chain(ctrl_stem, samples_per_seg=12):
        cx_s = int(round(pt_s[0] - ox))
        cy_s = int(round(pt_s[1] - oy))
        if 0 <= cx_s < stem_reinf.shape[1] and 0 <= cy_s < stem_reinf.shape[0]:
            cv2.circle(stem_reinf, (cx_s, cy_s), 16, 255.0, -1, lineType=cv2.LINE_AA)
    stem_reinf = cv2.GaussianBlur(stem_reinf, (3, 3), 0.7)
    _, stem_reinf_bw = cv2.threshold(stem_reinf, 118.0, 255, cv2.THRESH_BINARY)
    stem_med_pure = np.maximum(stem_clean, stem_reinf_bw.astype(np.uint8))

    # Build Initial `dotlessi` by adding the crisp mid-left diagonal lead-in hook (`nét hất`)
    lead_x0 = x_top - 52.0
    lead_y0 = 148.0
    pad_l = int(math.ceil(max(0.0, ox - (lead_x0 - 24.0)))) + 8
    pad_t = int(math.ceil(max(0.0, 445.0 - (oy + stem_med_pure.shape[0])))) + 12
    pad_r = 16

    canvas_init = np.pad(stem_med_pure, ((0, pad_t), (pad_l, pad_r)), mode="constant", constant_values=0).astype(np.float32)
    canvas_med = np.pad(stem_med_pure, ((0, pad_t), (pad_l, pad_r)), mode="constant", constant_values=0)
    nox = ox - pad_l
    noy = oy

    ctrl_lead = np.array([
        [lead_x0, lead_y0],
        [lead_x0 + 22.0, lead_y0 + 52.0],
        [x_top - 4.0, y_top - 12.0],
    ], dtype=np.float64)
    dense_lead = catmull_rom_chain(ctrl_lead, samples_per_seg=12)
    for k_i, pt in enumerate(dense_lead):
        u = k_i / max(1, len(dense_lead) - 1)
        rad = 10.5 + 3.0 * u
        cx, cy = int(round(pt[0] - nox)), int(round(pt[1] - noy))
        if 0 <= cx < canvas_init.shape[1] and 0 <= cy < canvas_init.shape[0]:
            cv2.circle(canvas_init, (cx, cy), int(round(rad)), 255.0, -1, lineType=cv2.LINE_AA)

    canvas_sm = cv2.GaussianBlur(canvas_init, (5, 5), 1.1)
    _, dotless_bw = cv2.threshold(canvas_sm, 118.0, 255, cv2.THRESH_BINARY)
    dotless_u8 = dotless_bw.astype(np.uint8)

    # Crop BOTH `dotless_u8` (Initial) and `canvas_med` (Medial) with the EXACT SAME bounding crop!
    dl_ys, dl_xs = np.where(dotless_u8 > 0)
    y0_c = max(0, int(dl_ys.min()) - 12)
    y1_c = min(dotless_u8.shape[0], int(dl_ys.max()) + 13)
    x0_c = max(0, int(dl_xs.min()) - 12)
    x1_c = min(dotless_u8.shape[1], int(dl_xs.max()) + 13)

    dotless_fin, dox, doy = pgs._finalize_yup_origin("dotlessi", dotless_u8, 0.0, pgs.XH, 0.0)
    # Match exact `(h, w)` alignment between `dotless_fin` and `med_dl_aligned`
    med_dl_crop = canvas_med[y0_c:y1_c, x0_c:x1_c].copy()
    med_dl_aligned = np.zeros_like(dotless_fin)
    mh = min(med_dl_crop.shape[0], med_dl_aligned.shape[0])
    mw = min(med_dl_crop.shape[1], med_dl_aligned.shape[1])
    med_dl_aligned[:mh, :mw] = med_dl_crop[:mh, :mw]

    # Build `i` (Initial & Medial) with crisp centered dot directly on the stem slant axis!
    mys, mxs = np.where(med_dl_aligned > 0)
    mx_u, my_u = mxs.astype(np.float64) + dox, mys.astype(np.float64) + doy
    tb2 = my_u >= (my_u.max() - 45.0)
    x_stem_top = float(np.median(mx_u[tb2]))
    y_stem_top = float(my_u.max())

    dot_cx = x_stem_top + 6.0
    dot_cy = y_stem_top + 82.0
    dot_rad = 21

    pad_top_i = int(math.ceil(max(0.0, (dot_cy + dot_rad + 14.0) - (doy + dotless_fin.shape[0])))) + 6
    i_canvas = np.pad(dotless_fin, ((0, pad_top_i), (0, 0)), mode="constant", constant_values=0)
    med_i_canvas = np.pad(med_dl_aligned, ((0, pad_top_i), (0, 0)), mode="constant", constant_values=0)
    for cv_arr in (i_canvas, med_i_canvas):
        cv2.circle(
            cv_arr,
            (int(round(dot_cx - dox)), int(round(dot_cy - doy))),
            dot_rad,
            255,
            -1,
            lineType=cv2.LINE_AA,
        )

    i_fin, iox, ioy = pgs._finalize_yup_origin("i", i_canvas, 0.0, 465.0, 0.0)
    i_ys, i_xs = np.where(i_canvas > 0)
    iy0, iy1 = max(0, int(i_ys.min()) - 12), min(i_canvas.shape[0], int(i_ys.max()) + 13)
    ix0, ix1 = max(0, int(i_xs.min()) - 12), min(i_canvas.shape[1], int(i_xs.max()) + 13)
    med_i_crop = med_i_canvas[iy0:iy1, ix0:ix1].copy()
    med_i_aligned = np.zeros_like(i_fin)
    mh_i = min(med_i_crop.shape[0], med_i_aligned.shape[0])
    mw_i = min(med_i_crop.shape[1], med_i_aligned.shape[1])
    med_i_aligned[:mh_i, :mw_i] = med_i_crop[:mh_i, :mw_i]

    return (dotless_fin, dox, doy, med_dl_aligned), (i_fin, iox, ioy, med_i_aligned)


def build_dual_forms_and_spine_anchors_v4(gname: str, mask_yup: np.ndarray, ox: int, oy: int, prebuilt_medial: np.ndarray = None):
    """
    Build the 4 contextual masks (`init`, `tailless`, `medial`, `medial_tailless`) and exact
    ductus anchors under the user-locked v4 specification:
      - `NO_ENTRY_SET = {"a", "c", "d", "dcroat", "g", "o", "q"}` (`has_entry_dot = False`)
      - `NO_EXIT_SET  = {"o", "q", "s"}` (`has_exit_dot = False`)
      - `Medial` trims redundant left lead-in strokes cleanly on `e, h, i, dotlessi, k, l, m, n, p, r, t, u, v, y`
        so `core_xmin` ALWAYS measures the true letter core (`0%` skipped welds!).
    """
    base = gname.split(".")[0]
    ys, xs = np.where(mask_yup > 0)
    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    body_band = (y_u >= 42.0) & (y_u <= 285.0)
    if not np.any(body_band):
        body_band = (y_u >= 10.0) & (y_u <= 325.0)
    body_xmin = float(x_u[body_band].min())
    body_xmax = float(x_u[body_band].max())
    body_w = max(24.0, body_xmax - body_xmin)

    has_entry_dot = base not in NO_ENTRY_SET
    has_exit_dot = base not in NO_EXIT_SET

    # --- A. ENTRY ANCHOR (`GREEN` when `has_entry_dot`) & MEDIAL LEFT STUB TRIM ---
    left_trim_mask = np.ones_like(mask_yup, dtype=bool)

    if base in ("i", "dotlessi"):
        entry_kind = "mid_lead_in"
        eb = (y_u >= 125.0) & (y_u <= 205.0) & (x_u <= body_xmin + 0.45 * body_w)
        if not np.any(eb):
            eb = (y_u >= 110.0) & (y_u <= 245.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        if prebuilt_medial is not None:
            left_trim_mask = prebuilt_medial > 0
            pys, pxs = np.where(prebuilt_medial > 0)
            px_u, py_u = pxs.astype(np.float64) + ox, pys.astype(np.float64) + oy
            sb = (py_u >= 225.0) & (py_u <= 295.0)
            x_stem_top_l = float(np.percentile(px_u[sb], 30)) if np.any(sb) else (body_xmin + 0.55 * body_w)
        else:
            sb = (y_u >= 225.0) & (y_u <= 295.0)
            x_stem_top_l = float(np.percentile(x_u[sb], 25)) if np.any(sb) else (body_xmin + 0.55 * body_w)
        x_weld_in = x_stem_top_l + 4.0
        y_weld_in = 258.0

    elif base in ("h", "l", "b", "k"):
        entry_kind = "asc_loop_up"
        eb = (y_u >= 45.0) & (y_u <= 175.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 20.0) & (y_u <= 220.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        ub = (y_u >= 175.0) & (y_u <= 235.0) & (x_u <= body_xmin + 0.55 * body_w)
        x_loop_l = float(np.percentile(x_u[ub], 18)) if np.any(ub) else (body_xmin + 0.25 * body_w)
        x_weld_in = x_loop_l + 4.0
        y_weld_in = 195.0

        bot_s = (y_u >= 10.0) & (y_u <= 90.0)
        x_stem_keep = float(np.percentile(x_u[bot_s], 28)) if np.any(bot_s) else (body_xmin + 18.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if yu < 185.0:
                xcut = min(x_loop_l - 2.0, x_stem_keep - 4.0 + 0.18 * max(0.0, yu - 20.0))
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "r":
        entry_kind = "r_diagonal_up"
        eb = (y_u >= 20.0) & (y_u <= 135.0) & (x_u <= body_xmin + 0.45 * body_w)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.25 * ey))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        kb = (y_u >= 185.0) & (y_u <= 275.0) & (x_u <= body_xmin + 0.55 * body_w)
        x_knot_l = float(np.percentile(x_u[kb], 25)) if np.any(kb) else (body_xmin + 0.30 * body_w)
        x_weld_in = x_knot_l + 4.0
        y_weld_in = 205.0

        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if yu < 175.0:
                xcut = body_xmin + 0.52 * body_w
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "t":
        entry_kind = "stem_up"
        eb = (y_u >= 20.0) & (y_u <= 145.0) & (x_u <= body_xmin + 0.45 * body_w)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.25 * ey))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Locate `t`'s main vertical-slanted stem at `y in [195..255]` and `y in [10..65]`
        tb_hi = (y_u >= 195.0) & (y_u <= 255.0)
        x_st_hi = float(np.percentile(x_u[tb_hi], 26)) if np.any(tb_hi) else (body_xmin + 0.55 * body_w)
        tb_lo = (y_u >= 10.0) & (y_u <= 65.0) & (x_u >= x_st_hi - 75.0)
        x_st_lo = float(np.percentile(x_u[tb_lo], 18)) if np.any(tb_lo) else (x_st_hi - 46.0)

        x_weld_in = x_st_hi + 4.0
        y_weld_in = 212.0

        # Trim `t`'s protruding lower-left rising diagonal (`y < 205`) cleanly back to the slanted downstroke stem
        # (Keep 100% of crossbar `y >= 280` and 100% of vertical downstroke stem intact!)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if yu < 205.0:
                t_y = np.clip((yu - 25.0) / 180.0, 0.0, 1.0)
                xcut = (x_st_lo - 6.0) * (1.0 - t_y) + (x_st_hi - 4.0) * t_y
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "e":
        entry_kind = "e_loop_in"
        eb = (y_u >= 35.0) & (y_u <= 135.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 20.0) & (y_u <= 175.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Locate `e`'s left loop wall at `y in [125..185]` and bottom bowl at `y in [10..55]`
        mb = (y_u >= 120.0) & (y_u <= 185.0) & (x_u <= body_xmin + 0.55 * body_w)
        x_el = float(np.percentile(x_u[mb], 18)) if np.any(mb) else (body_xmin + 55.0)
        x_weld_in = x_el + 4.0
        y_weld_in = 128.0

        # Trim `e`'s protruding lower-left hanging foot (`y < 118` strictly left of `e`'s belly!)
        # so BOTH `v/b -> ệ` and `i/t/n -> ệ` have ZERO stub poking below the connection!
        bb_e = (y_u >= 0.0) & (y_u <= 55.0)
        x_ebot_l = float(np.percentile(x_u[bb_e], 14)) if np.any(bb_e) else (x_el - 8.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if yu < 122.0:
                t_y = np.clip(yu / 122.0, 0.0, 1.0)
                xcut = (x_ebot_l - 8.0) * (1.0 - t_y) + (x_el - 6.0) * t_y
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base in ("m", "n", "p", "v", "w"):
        entry_kind = "arch_top"
        eb = (y_u >= 140.0) & (y_u <= 295.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 110.0) & (y_u <= 315.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        top_arch = (y_u >= 225.0) & (y_u <= 315.0) & (x_u <= body_xmin + 0.45 * body_w)
        if np.any(top_arch):
            x_arch_l = float(np.percentile(x_u[top_arch], 26 if base == "v" else 22))
            y_arch_l = float(np.percentile(y_u[top_arch], 68))
        else:
            x_arch_l = body_xmin + 24.0
            y_arch_l = 248.0

        x_weld_in = x_arch_l + 4.0
        y_weld_in = max(225.0, min(268.0, y_arch_l))

        leg1_b = (y_u >= 25.0) & (y_u <= 135.0) & (x_u <= body_xmin + 0.48 * body_w)
        x_leg1_l = float(np.percentile(x_u[leg1_b], 18)) if np.any(leg1_b) else (body_xmin + 22.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if 40.0 <= yu < y_weld_in - 8.0:
                xcut = min(x_arch_l - 2.0, x_leg1_l - 3.0 + 0.14 * max(0.0, yu - 30.0))
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "u":
        entry_kind = "cup_top"
        eb = (y_u >= 140.0) & (y_u <= 295.0) & (x_u <= body_xmin + 0.42 * body_w)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        top_c = (y_u >= 210.0) & (y_u <= 305.0) & (x_u <= body_xmin + 0.45 * body_w)
        x_cl = float(np.percentile(x_u[top_c], 25)) if np.any(top_c) else (body_xmin + 14.0)
        x_weld_in = x_cl + 4.0
        y_weld_in = 235.0

        cup_b = (y_u >= 45.0) & (y_u <= 140.0) & (x_u <= body_xmin + 0.48 * body_w)
        x_cup_l = float(np.percentile(x_u[cup_b], 18)) if np.any(cup_b) else (body_xmin + 16.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if 35.0 <= yu < 220.0:
                xcut = min(x_cl - 2.0, x_cup_l - 3.0 + 0.12 * max(0.0, yu - 45.0))
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "y":
        entry_kind = "cup_top"
        # Standalone GREEN dot at bottom-left tip of `y`'s rising left diagonal (`y in [85..175]`)
        eb = (y_u >= 80.0) & (y_u <= 185.0) & (x_u <= body_xmin + 0.35 * body_w)
        if not np.any(eb):
            eb = (y_u >= 65.0) & (y_u <= 245.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.20 * ey))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Locate `y`'s true cup left wall (`y in [20..85]` has NO left diagonal, ONLY the cup left wall!)
        cup_bot = (y_u >= 20.0) & (y_u <= 78.0)
        x_cup_l = float(np.percentile(x_u[cup_bot], 8)) if np.any(cup_bot) else (body_xmin + 195.0)
        top_c = (y_u >= 220.0) & (y_u <= 295.0) & (x_u >= x_cup_l - 25.0) & (x_u <= x_cup_l + 110.0)
        x_rim = float(np.percentile(x_u[top_c], 22)) if np.any(top_c) else (x_cup_l + 25.0)

        x_weld_in = x_rim + 4.0
        y_weld_in = 248.0

        # Trim `y`'s overhanging lower-left diagonal lead-in (`45 <= yu < 245`, `x < x_cup_l - 6`)
        # while keeping 100% of `y`'s cup (`x >= x_cup_l`) and 100% of `y`'s descender loop (`yu < 45`) intact!
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if 45.0 <= yu < 248.0:
                t_y = np.clip((yu - 45.0) / 203.0, 0.0, 1.0)
                xcut = (x_cup_l - 12.0) * (1.0 - t_y) + (x_rim - 6.0) * t_y
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "s":
        entry_kind = "s_diag_in"
        # Clean bottom-left tip of `s`'s rising diagonal (`y in [55..135]`)
        eb = (y_u >= 50.0) & (y_u <= 145.0) & (x_u <= body_xmin + 0.45 * body_w)
        if not np.any(eb):
            eb = (y_u >= 20.0) & (y_u <= 185.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.35 * ey))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])
        x_weld_in, y_weld_in = x_in_init + 4.0, y_in_init + 4.0

    elif base == "x":
        entry_kind = "x_foot_in"
        # Far bottom-left tip of `x`'s `/` upstroke (`y in [15..95]`) — user's Image 3 (`media_1795081077155_fa78611c.png`)
        eb = (y_u >= 10.0) & (y_u <= 95.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 0.0) & (y_u <= 125.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.25 * ey))
        x_in_init, y_in_init = float(ex[idx_g]) + 4.0, float(ey[idx_g])
        x_weld_in, y_weld_in = x_in_init + 4.0, y_in_init

    else:
        # Round bowls (`a, c, d, dcroat, g, o, q`) — NO Green Entry dot (`has_entry_dot = False`),
        # internal tangent weld-in sits cleanly on outer-left wall (`y ~ 145-165`)!
        entry_kind = "round_bowl"
        eb = (y_u >= 115.0) & (y_u <= 225.0) & (x_u <= body_xmin + 0.38 * body_w)
        if not np.any(eb):
            eb = (y_u >= 75.0) & (y_u <= 255.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.15 * np.abs(ey - 165.0)))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])
        x_weld_in, y_weld_in = x_in_init + 3.0, y_in_init

    # --- B. EXIT ANCHOR (`RED` when `has_exit_dot`) & RIGHT TAIL TRIM ---
    right_trim_mask = np.ones_like(mask_yup, dtype=bool)

    if base in NO_EXIT_SET:
        # `o, q, s`: NO exit point (`không có điểm cuối`)
        exit_kind = "none"
        x_out_init, y_out_init = body_xmax - 4.0, 145.0
        x_weld_out, y_weld_out = x_out_init, y_out_init

    elif base == "x":
        # User's Image 3 (`media_1795081077155_fa78611c.png`): Red dot at far bottom-right curved foot (`y ~ 45-55`)!
        exit_kind = "low_up"
        ob = (y_u >= 10.0) & (y_u <= 105.0) & (x_u >= body_xmin + 0.55 * body_w)
        if not np.any(ob):
            ob = (y_u >= 0.0) & (y_u <= 135.0) & (x_u >= body_xmin + 0.48 * body_w)
        ox_p, oy_p = x_u[ob], y_u[ob]
        idx_o = int(np.argmax(ox_p))
        x_out_init, y_out_init = float(ox_p[idx_o]) - 4.0, float(oy_p[idx_o])
        # Weld smoothly right out of `x`'s bottom-right curved foot without trimming `x`'s upper-right `/` arm!
        x_weld_out, y_weld_out = x_out_init - 14.0, max(22.0, y_out_init - 6.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if yu <= 88.0:
                c1 = max(0, int(round((x_out_init - 8.0) - ox)))
                if c1 < mask_yup.shape[1]:
                    right_trim_mask[ry, c1:] = False

    elif base in LOW_UP_EXIT_SET:
        exit_kind = "low_up"
        if base == "e":
            # User's Image 6 (`media_1795081319391_2b9a573e.png`):
            # Restrict exit dot search STRICTLY to bottom-right upturned exit hook (`y <= 112 UPM`)
            # so Red dot NEVER jumps up to the upper-right loop back!
            ob = (y_u >= 12.0) & (y_u <= 112.0) & (x_u >= body_xmin + 0.52 * body_w)
            if not np.any(ob):
                ob = (y_u >= 0.0) & (y_u <= 125.0) & (x_u >= body_xmin + 0.45 * body_w)
            ox_p, oy_p = x_u[ob], y_u[ob]
            idx_o = int(np.argmax(ox_p + 0.25 * oy_p))
            x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])

            tb_r = (y_u >= 4.0) & (y_u <= 62.0) & (x_u >= body_xmin + 0.35 * body_w)
            x_tr = float(np.percentile(x_u[tb_r], 58)) if np.any(tb_r) else (body_xmin + 0.55 * body_w)
            y_tr = float(np.percentile(y_u[tb_r], 22)) if np.any(tb_r) else 18.0
            x_weld_out, y_weld_out = x_tr + 6.0, max(16.0, y_tr + 4.0)
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 112.0:
                    c1 = max(0, int(round((x_tr + 14.0) - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False

        elif base == "c":
            ob = (y_u >= 25.0) & (y_u <= 165.0) & (x_u >= body_xmin + 0.55 * body_w)
            ox_p, oy_p = x_u[ob], y_u[ob]
            idx_o = int(np.argmax(ox_p + 0.45 * oy_p))
            x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])

            tb_r = (y_u >= 4.0) & (y_u <= 65.0) & (x_u >= body_xmin + 0.35 * body_w)
            x_tr = float(np.percentile(x_u[tb_r], 58)) if np.any(tb_r) else (body_xmin + 0.55 * body_w)
            y_tr = float(np.percentile(y_u[tb_r], 22)) if np.any(tb_r) else 18.0
            x_weld_out, y_weld_out = x_tr + 6.0, max(16.0, y_tr + 4.0)
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 145.0:
                    c1 = max(0, int(round((x_tr + 14.0) - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False

        elif base in ("i", "dotlessi") and prebuilt_medial is not None:
            ob = (y_u >= 35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.55 * body_w)
            ox_p, oy_p = x_u[ob], y_u[ob]
            idx_o = int(np.argmax(ox_p + 0.45 * oy_p))
            x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])

            pys, pxs = np.where(prebuilt_medial > 0)
            px_u, py_u = pxs.astype(np.float64) + ox, pys.astype(np.float64) + oy
            bot_b = (py_u >= 0.0) & (py_u <= 60.0)
            mid_s = (py_u >= 80.0) & (py_u <= 220.0)
            x_tr = float(np.percentile(px_u[bot_b], 35)) if np.any(bot_b) else (body_xmin + 52.0)
            y_tr = float(np.percentile(py_u[bot_b], 20)) if np.any(bot_b) else 16.0
            x_stem_r = float(np.percentile(px_u[mid_s], 78)) if np.any(mid_s) else (x_tr + 26.0)
            x_weld_out, y_weld_out = x_tr + 10.0, max(18.0, y_tr + 4.0)
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 165.0:
                    xcut = max(x_stem_r + 6.0, x_tr + 24.0)
                    c1 = max(0, int(round(xcut - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False

        else:
            ob = (y_u >= 35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.56 * body_w)
            if not np.any(ob):
                ob = (y_u >= 10.0) & (y_u <= 185.0) & (x_u >= body_xmin + 0.48 * body_w)
            ox_p, oy_p = x_u[ob], y_u[ob]
            idx_o = int(np.argmax(ox_p + 0.45 * oy_p))
            x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])

            mid_b = (y_u >= 120.0) & (y_u <= 215.0) & (x_u >= body_xmin + (0 if base in ("l", "t") else 0.42 * body_w))
            if not np.any(mid_b):
                mid_b = (y_u >= 75.0) & (y_u <= 225.0)
            x_leg_m = float(np.percentile(x_u[mid_b], 72 if base in ("l", "t") else 86))
            bot_b = (y_u >= 0.0) & (y_u <= 62.0) & (x_u >= x_leg_m - 48.0) & (x_u <= x_leg_m + 18.0)
            x_tr = float(np.median(x_u[bot_b])) if np.any(bot_b) else (x_leg_m - 18.0)
            y_tr = float(np.percentile(y_u[bot_b], 20)) if np.any(bot_b) else 16.0

            x_weld_out, y_weld_out = x_tr + 8.0, max(18.0, y_tr + 4.0)
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 165.0:
                    xcut = x_tr + 14.0 + 0.24 * max(0.0, yu - y_tr)
                    c1 = max(0, int(round(xcut - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False

    elif base in HIGH_CURVE_EXIT_SET:
        exit_kind = "high_curve"
        # Standalone Red dot sits at the tip of the horizontal exit flick coming from the open knot (`y in [175..265]`)!
        ob = (y_u >= 175.0) & (y_u <= 265.0) & (x_u >= body_xmin + 0.62 * body_w)
        if not np.any(ob):
            ob = (y_u >= 165.0) & (y_u <= 305.0) & (x_u >= body_xmin + 0.58 * body_w)
        ox_p, oy_p = x_u[ob], y_u[ob]
        idx_o = int(np.argmax(ox_p))
        x_out_init, y_out_init = float(ox_p[idx_o]) - 4.0, float(oy_p[idx_o])

        # For `tailless_mask` of `v` and `b`: keep 100% of the open knot intact, trim ONLY the protruding
        # horizontal exit flick beyond `knot_right_x` so the Concave Hammock flows seamlessly out of the knot!
        knot_trim_x = x_out_init - (52.0 if base == "v" else 36.0)
        x_weld_out = knot_trim_x - 4.0
        y_weld_out = y_out_init - (8.0 if base == "v" else 14.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if 155.0 <= yu <= 270.0:
                c1 = max(0, int(round(knot_trim_x - ox)))
                if c1 < mask_yup.shape[1]:
                    right_trim_mask[ry, c1:] = False

    elif base in ("g", "y"):
        exit_kind = "desc_up"
        ob = (y_u >= 25.0) & (y_u <= 165.0) & (x_u >= body_xmin + 0.52 * body_w)
        if not np.any(ob):
            ob = (y_u >= -35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.45 * body_w)
        ox_p, oy_p = x_u[ob], y_u[ob]
        idx_o = int(np.argmax(ox_p + 0.50 * oy_p))
        x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])
        x_weld_out, y_weld_out = x_out_init - 6.0, y_out_init - 6.0

    else:
        exit_kind = "none"
        x_out_init, y_out_init = body_xmax - 4.0, 145.0
        x_weld_out, y_weld_out = x_out_init, y_out_init

    def _clean_cc(m_u8):
        if base in ("i", "dcroat", "t", "x"):
            return m_u8
        nl, lbl, st, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
        if nl <= 2:
            return m_u8
        mc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        return ((lbl == mc).astype(np.uint8)) * 255

    tailless_m = _clean_cc(np.where(right_trim_mask, mask_yup, 0).astype(np.uint8))
    medial_m = _clean_cc(np.where(left_trim_mask, mask_yup, 0).astype(np.uint8))
    medial_tailless_m = _clean_cc(np.where(left_trim_mask & right_trim_mask, mask_yup, 0).astype(np.uint8))

    # Measure core body x-bounds on `medial_tailless_m` (`y in [42..285]`) so spacing uses the true stem/bowl core!
    mys, mxs = np.where(medial_tailless_m > 0)
    if len(mxs) > 10:
        mx_u, my_u = mxs.astype(np.float64) + ox, mys.astype(np.float64) + oy
        mb_band = (my_u >= 42.0) & (my_u <= 285.0)
        if np.any(mb_band):
            core_xmin = float(mx_u[mb_band].min())
            core_xmax = float(mx_u[mb_band].max())
        else:
            core_xmin, core_xmax = body_xmin, body_xmax
    else:
        core_xmin, core_xmax = body_xmin, body_xmax

    return {
        "init_mask": mask_yup,
        "tailless_mask": tailless_m,
        "medial_mask": medial_m,
        "medial_tailless_mask": medial_tailless_m,
        "ox": ox,
        "oy": oy,
        "has_entry_dot": has_entry_dot,
        "has_exit_dot": has_exit_dot,
        "x_in_init": int(round(x_in_init)),
        "y_in_init": int(round(y_in_init)),
        "x_out_init": int(round(x_out_init)),
        "y_out_init": int(round(y_out_init)),
        "x_weld_in": float(x_weld_in),
        "y_weld_in": float(y_weld_in),
        "entry_kind": entry_kind,
        "x_weld_out": float(x_weld_out),
        "y_weld_out": float(y_weld_out),
        "exit_kind": exit_kind,
        "core_xmin": float(core_xmin),
        "core_xmax": float(core_xmax),
    }


def render_word_monotonic_v4(word_specs: list, word_label: str = ""):
    """
    Render a connected Vietnamese word using the Dual-Form Monotonic & Concave Hammock Engine (v4),
    plus automatic Connected-Component Continuity Audit verifying 100% of connected pairs!
    """
    n = len(word_specs)
    pair_connects = [False] * max(0, n - 1)
    for i in range(n - 1):
        d_a = word_specs[i][3]
        if d_a["exit_kind"] != "none":
            pair_connects[i] = True

    placed = []
    cursor_x = 30.0

    for i in range(n):
        bname, vmod, tone, d_info, marks_bank = word_specs[i]
        conn_l = (i > 0) and pair_connects[i - 1]
        conn_r = (i < n - 1) and pair_connects[i]

        if conn_l and conn_r:
            body_m = d_info["medial_tailless_mask"]
        elif conn_l and not conn_r:
            body_m = d_info["medial_mask"]
        elif not conn_l and conn_r:
            body_m = d_info["tailless_mask"]
        else:
            body_m = d_info["init_mask"]

        box, boy = d_info["ox"], d_info["oy"]
        body_tup = (body_m, box, boy)
        if vmod is None and tone is None:
            full_tup = body_tup
        else:
            full_tup = compose_vowel_method_C(bname, body_tup, vmod, tone, marks_bank)

        if i == 0:
            dx_shift = int(round(cursor_x - d_info["core_xmin"]))
        else:
            prev_bname, _, _, prev_d = placed[-1]
            if not conn_l:
                # Tight authentic spacing after `o, q, s` (no-exit letters)
                gap = 10.0 if (prev_bname == "q" and bname == "u") else 14.0
                dx_shift = int(round((prev_d["core_xmax"] + gap) - d_info["core_xmin"]))
            elif d_info["entry_kind"] == "round_bowl":
                # Connected -> Round bowl (`đ->ả`, `r->á`, `á->c`, `n->g`, `x->â`, `b->ả`, `v->à`, `c->ô`):
                if prev_d["exit_kind"] == "high_curve":
                    span_target = 44.0
                    min_core_gap = 26.0
                elif prev_d["exit_kind"] == "desc_up":
                    span_target = 34.0
                    min_core_gap = 20.0
                elif prev_bname == "x":
                    span_target = 42.0
                    min_core_gap = 18.0
                else:
                    span_target = 54.0 if prev_bname == "dcroat" else 48.0
                    min_core_gap = 36.0 if prev_bname == "dcroat" else 28.0
                dx_anc = (prev_d["x_weld_out"] + span_target) - d_info["x_weld_in"]
                dx_core = (prev_d["core_xmax"] + min_core_gap) - d_info["core_xmin"]
                dx_shift = int(round(max(dx_anc, dx_core)))
            else:
                dy_rise = max(20.0, d_info["y_weld_in"] - prev_d["y_weld_out"])
                if prev_d["exit_kind"] == "high_curve":
                    # Room for graceful Concave Hammock (`v->ệ`, `v->i`, `v->ữ`, `b->i`, `b->ê`)
                    if d_info["entry_kind"] == "mid_lead_in":
                        span_target = 64.0
                        min_core_gap = 38.0
                    elif d_info["entry_kind"] == "e_loop_in":
                        span_target = 54.0
                        min_core_gap = 34.0
                    else:
                        span_target = 60.0
                        min_core_gap = 38.0
                elif prev_d["exit_kind"] == "desc_up":
                    span_target = 44.0
                    min_core_gap = 22.0
                else:
                    span_target = max(52.0, min(84.0, 0.36 * dy_rise + 22.0))
                    min_core_gap = 44.0 if prev_bname == "dcroat" else (38.0 if prev_bname in ("c", "e") else 34.0)
                dx_anc = (prev_d["x_weld_out"] + span_target) - d_info["x_weld_in"]
                dx_core = (prev_d["core_xmax"] + min_core_gap) - d_info["core_xmin"]
                dx_shift = int(round(max(dx_anc, dx_core)))

        sh_d = dict(d_info)
        for k_x in ("x_in_init", "x_out_init", "x_weld_in", "x_weld_out", "core_xmin", "core_xmax"):
            sh_d[k_x] = d_info[k_x] + dx_shift

        fm, fox, foy = full_tup
        placed.append((bname, (fm, fox + dx_shift, foy), (body_m, box + dx_shift, boy), sh_d))

    # Composite all placed glyph masks
    comp_m = np.zeros((10, 10), dtype=np.uint8)
    comp_ox, comp_oy = 0, 0
    for idx, (_, (fm, fox, foy), _, _) in enumerate(placed):
        if idx == 0:
            comp_m, comp_ox, comp_oy = fm.copy(), fox, foy
        else:
            comp_m, comp_ox, comp_oy = pgs._paste_yup(comp_m, comp_ox, comp_oy, fm, fox, foy)

    # Weld consecutive connected pairs `(i -> i+1)`
    for i in range(n - 1):
        if not pair_connects[i]:
            continue
        b_prev, _, _, d_a = placed[i]
        b_next, _, (nbm, nbox, nboy), d_b = placed[i + 1]

        x0, y0 = float(d_a["x_weld_out"]), float(d_a["y_weld_out"])
        x3, y3 = float(d_b["x_weld_in"]), float(d_b["y_weld_in"])
        dx = x3 - x0
        dy = y3 - y0
        if dx < 2.0 or dx > 280.0:
            print(f"[WARN] Unusual weld span in '{word_label}' ({b_prev}->{b_next}): dx={dx:.1f}")
            if dx < 2.0:
                continue

        holes_b = _extract_holes(nbm)
        enforce_monotonic_up = False

        if d_a["exit_kind"] == "high_curve":
            if d_b["entry_kind"] == "round_bowl":
                # Smooth shallow arc kissing the upper-left outer rim of `a/o/c/d` (`b->ả`, `v->à`)
                nys_b, nxs_b = np.where(nbm > 0)
                nx_u, ny_u = nxs_b.astype(np.float64) + nbox, nys_b.astype(np.float64) + nboy
                ub_bowl = (ny_u >= max(165.0, y0 - 26.0)) & (ny_u <= min(255.0, y0 + 22.0))
                if np.any(ub_bowl):
                    x3 = float(np.percentile(nx_u[ub_bowl], 12)) + 4.0
                    y3 = float(np.median(ny_u[ub_bowl][nx_u[ub_bowl] <= x3 + 8.0]))
                    dx = max(4.0, x3 - x0)
                    dy = y3 - y0
                y_mid = min(y0, y3) - 14.0
                ctrl = np.array([
                    [x0 - 4.0, y0],
                    [x0 + 0.35 * dx, y_mid],
                    [x0 + 0.72 * dx, y_mid + 6.0],
                    [x3 + 4.0, y3],
                ], dtype=np.float64)
                r_start, r_mid, r_end = 12.2, 10.2, 11.4

            elif d_b["entry_kind"] == "e_loop_in":
                # User's Image 2 (`v->ệ`, `media_1795080995808_0b0e328b.png`):
                # Smooth downward-right concave hammock from knot bottom (`y0 ~ 205`) directly into `Medial(e)` waist (`y3 ~ 125`)!
                y_target = 124.0
                ctrl = np.array([
                    [x0 - 6.0, y0 + 2.0],
                    [x0 + 0.28 * dx, y0 - 0.56 * (y0 - y_target)],
                    [x0 + 0.65 * dx, y_target + 8.0],
                    [x3 + 8.0, y_target],
                ], dtype=np.float64)
                r_start, r_mid, r_end = 12.8, 10.6, 12.0

            elif d_b["entry_kind"] == "mid_lead_in":
                # User's Image 5 (`v->i`, `media_1795081236953_2b8414e6.png`):
                # Smooth U-hammock dipping gracefully from knot bottom (`y0 ~ 205`) down to `y ~ 156`
                # then curving back UP into `Medial(i)`'s upper-middle stem (`y ~ 218`)!
                y_i_target = 216.0
                y_dip = 156.0
                ctrl = np.array([
                    [x0 - 6.0, y0],
                    [x0 + 0.28 * dx, y_dip + 6.0],
                    [x0 + 0.64 * dx, y_dip + 2.0],
                    [x3 + 4.0, y_i_target],
                ], dtype=np.float64)
                r_start, r_mid, r_end = 12.6, 10.6, 12.2

            else:
                # `v/b -> u, ư, y, n, m` (`v->ữ`, `b->ư`): smooth gentle dip (`y ~ 168`) then lift into upper-left stem
                y_dip = min(y0, y3) - 32.0
                ctrl = np.array([
                    [x0 - 6.0, y0],
                    [x0 + 0.30 * dx, y_dip + 4.0],
                    [x0 + 0.68 * dx, y_dip + 10.0],
                    [x3 + 4.0, y3],
                ], dtype=np.float64)
                r_start, r_mid, r_end = 12.4, 10.4, 11.8

        elif d_b["entry_kind"] == "arch_top":
            # Low trough -> High arch top (`ệ->m`, `ả->n`, `ư->n`): strictly monotonic S-curve
            enforce_monotonic_up = True
            y_c1 = y0 + max(8.0, 0.18 * dy)
            y_c2 = y0 + max(y_c1 - y0 + 8.0, 0.76 * dy)
            ctrl = np.array([
                [x0 - 3.0, y0 + 6.0],
                [x0 + 6.0, y0],
                [x0 + 0.38 * dx, y_c1],
                [x0 + 0.72 * dx, y_c2],
                [x3 + 4.0, y3 - 2.0],
            ], dtype=np.float64)
            r_start, r_mid, r_end = 15.0, 10.2, 13.0

        else:
            # Low trough -> Rising diagonal stroke (`t->r`, `c->h`, `n->h`, `h->i`, `i->ệ`, `â->y`, `u->y`, `á->t`, `đ->ả`, `x->â`):
            enforce_monotonic_up = True
            y_c1 = y0 + max(6.0, 0.24 * dy)
            y_c2 = y0 + max(y_c1 - y0 + 6.0, 0.68 * dy)
            ctrl = np.array([
                [x0 - 2.0, y0 + 4.0],
                [x0 + 6.0, y0],
                [x0 + 0.38 * dx, y_c1],
                [x0 + 0.72 * dx, y_c2],
                [x3 + 4.0, y3],
            ], dtype=np.float64)
            r_start, r_mid, r_end = 14.8, 10.2, 12.4

        dense = catmull_rom_chain(ctrl, samples_per_seg=22)
        if enforce_monotonic_up and y3 > y0 + 15.0:
            dense[1:, 1] = np.maximum.accumulate(np.clip(dense[1:, 1], y0, y3 + 4.0))

        weld_layer = np.zeros_like(comp_m, dtype=np.float32)
        n_pts = len(dense)
        for k_pt, pt in enumerate(dense):
            u = k_pt / max(1, n_pts - 1)
            if u < 0.55:
                t_u = u / 0.55
                rad = r_start * (1.0 - t_u) + r_mid * t_u
            else:
                t_u = (u - 0.55) / 0.45
                rad = r_mid * (1.0 - t_u) + r_end * t_u
            cx = int(round(pt[0] - comp_ox))
            cy = int(round(pt[1] - comp_oy))
            if 0 <= cx < weld_layer.shape[1] and 0 <= cy < weld_layer.shape[0]:
                cv2.circle(weld_layer, (cx, cy), max(2, int(round(rad))), 255.0, -1, lineType=cv2.LINE_AA)

        weld_layer = cv2.GaussianBlur(weld_layer, (5, 5), 1.1)
        _, weld_bw = cv2.threshold(weld_layer, 114.0, 255, cv2.THRESH_BINARY)
        weld_bw = weld_bw.astype(np.uint8)

        # Protect interior counter holes of letter B (`a, o, c, d, đ, g, q, e`)
        if np.any(holes_b > 0):
            hx0 = nbox - comp_ox
            hy0 = nboy - comp_oy
            hh, hw = holes_b.shape
            ix0, iy0 = max(0, hx0), max(0, hy0)
            ix1, iy1 = min(weld_bw.shape[1], hx0 + hw), min(weld_bw.shape[0], hy0 + hh)
            if ix1 > ix0 and iy1 > iy0:
                sub_h = holes_b[iy0 - hy0 : iy1 - hy0, ix0 - hx0 : ix1 - hx0]
                weld_bw[iy0:iy1, ix0:ix1][sub_h > 0] = 0

        comp_m = np.maximum(comp_m, weld_bw)

    # --- AUTOMATIC CONNECTED-COMPONENT CONTINUITY AUDIT ---
    _, cc_lbl = cv2.connectedComponents(comp_m, connectivity=8)
    audit_fails = []
    audit_total = 0

    def _main_cc_id(bm, bx, by):
        # Sample body ink pixels in `y in [20..260 UPM]` (ignoring diacritics and `i` dots!)
        bys, bxs = np.where(bm > 0)
        if len(bxs) == 0:
            return -1
        y_u_b = bys + by
        in_b = (y_u_b >= 20) & (y_u_b <= 265)
        if np.any(in_b):
            bys, bxs = bys[in_b], bxs[in_b]
        gx = np.clip(bxs + bx - comp_ox, 0, comp_m.shape[1] - 1)
        gy = np.clip(bys + by - comp_oy, 0, comp_m.shape[0] - 1)
        vals = cc_lbl[gy, gx]
        vals = vals[vals > 0]
        if len(vals) == 0:
            return -1
        u_v, cnts_v = np.unique(vals, return_counts=True)
        return int(u_v[np.argmax(cnts_v)])

    for i in range(n - 1):
        if not pair_connects[i]:
            continue
        audit_total += 1
        b1, _, (bm1, bx1, by1), _ = placed[i]
        b2, _, (bm2, bx2, by2), _ = placed[i + 1]
        c1 = _main_cc_id(bm1, bx1, by1)
        c2 = _main_cc_id(bm2, bx2, by2)
        if c1 <= 0 or c2 <= 0 or c1 != c2:
            audit_fails.append(f"{word_label}: {b1}->{b2} (cc {c1} != {c2})")

    return comp_m, comp_ox, comp_oy, audit_total, audit_fails


def main():
    crops = select_natural_benchmark_crops()
    marks_C = build_enlarged_separated_marks()

    lc_order = [
        "a", "b", "c", "d", "dcroat", "e", "g", "h", "i", "dotlessi",
        "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "x", "y",
    ]
    raw_C4 = {}
    for g in lc_order:
        if g in ("i", "dotlessi"):
            continue
        src = crops[g]
        m_yup, ox, oy = reconstruct_method_C_v2(g, src["crop_od"], src["crop_bw"], src["bratio"])
        if g == "o":
            m_yup, ox, oy = clean_o_remove_outer_antenna(m_yup, ox, oy)
        elif g == "s":
            m_yup, ox, oy = clean_s_remove_left_flat_tick(m_yup, ox, oy)
        elif g == "v":
            m_yup, ox, oy = build_clean_v_with_open_knot_v4(m_yup, ox, oy)
        raw_C4[g] = (m_yup, ox, oy)

    # Build clean `dotlessi` & `i` (pure stem in Medial, crisp mid-left lead-in in Initial)
    src_dl = crops["dotlessi"]
    dl_base = reconstruct_method_C_v2("dotlessi", src_dl["crop_od"], src_dl["crop_bw"], src_dl["bratio"])
    dl_pack, i_pack = build_clean_i_and_dotlessi_v4(*dl_base)
    raw_C4["dotlessi"] = dl_pack[:3]
    raw_C4["i"] = i_pack[:3]
    prebuilt_meds = {"dotlessi": dl_pack[3], "i": i_pack[3]}

    dual_bank = {}
    for g in lc_order:
        m_yup, ox, oy = raw_C4[g]
        dual_bank[g] = build_dual_forms_and_spine_anchors_v4(g, m_yup, ox, oy, prebuilt_medial=prebuilt_meds.get(g))

    # --- RENDER COMPREHENSIVE V4 VERIFICATION SHEET ---
    COLS_A = 6
    ROWS_A = 4
    CW_A = 240
    CH_A = 128
    TOTAL_W = COLS_A * CW_A  # 1440 px
    SC_A = 0.092

    hdr1_h = 52
    sec1_h = hdr1_h + ROWS_A * CH_A

    phrases = [
        ("1. trách nhiệm (t->r->á->c->h & n->h->i->ệ->m liền 1 nét đơn điệu)", [
            [("t", None, None), ("r", None, None), ("a", None, "acute"), ("c", None, None), ("h", None, None)],
            [("n", None, None), ("h", None, None), ("i", None, None), ("e", "circumflex", "dotbelow"), ("m", None, None)],
        ]),
        ("2. đảng viên (đ->ả->n->g & v->i->ê->n võng mềm từ nút thắt v)", [
            [("dcroat", None, None), ("a", None, "hook"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("i", None, None), ("e", "circumflex", None), ("n", None, None)],
        ]),
        ("3. nghị quyết (n->g->h->ị & q + u->y->ế->t liền mạch 100%)", [
            [("n", None, None), ("g", None, None), ("h", None, None), ("dotlessi", None, "dotbelow")],
            [("q", None, None), ("u", None, None), ("y", None, None), ("e", "circumflex", "acute"), ("t", None, None)],
        ]),
        ("4. bảo vệ & vững vàng (v->ệ võng êm, bỏ chân thừa chữ e)", [
            [("b", None, None), ("a", None, "hook"), ("o", None, None)],
            [("v", None, None), ("e", "circumflex", "dotbelow")],
            [("v", None, None), ("u", "horn", "tilde"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("a", None, "grave"), ("n", None, None), ("g", None, None)],
        ]),
        ("5. kỹ năng & thành công (k->ỹ liền 1 nét, o không râu thừa)", [
            [("k", None, None), ("y", None, "tilde")],
            [("n", None, None), ("a", "breve", None), ("n", None, None), ("g", None, None)],
            [("t", None, None), ("h", None, None), ("a", None, "grave"), ("n", None, None), ("h", None, None)],
            [("c", None, None), ("o", "circumflex", None), ("n", None, None), ("g", None, None)],
        ]),
        ("6. chính trị & khẳng định (h->í, r->ị, đ->ị liền 100%)", [
            [("c", None, None), ("h", None, None), ("dotlessi", None, "acute"), ("n", None, None), ("h", None, None)],
            [("t", None, None), ("r", None, None), ("dotlessi", None, "dotbelow")],
            [("k", None, None), ("h", None, None), ("a", "breve", "hook"), ("n", None, None), ("g", None, None)],
            [("dcroat", None, None), ("dotlessi", None, "dotbelow"), ("n", None, None), ("h", None, None)],
        ]),
        ("7. phát triển & gương mẫu (á->t, r->i->ể->n liền 100%)", [
            [("p", None, None), ("h", None, None), ("a", None, "acute"), ("t", None, None)],
            [("t", None, None), ("r", None, None), ("i", None, None), ("e", "circumflex", "hook"), ("n", None, None)],
            [("g", None, None), ("u", "horn", None), ("o", "horn", None), ("n", None, None), ("g", None, None)],
            [("m", None, None), ("a", "circumflex", "tilde"), ("u", None, None)],
        ]),
        ("8. xây dựng & sống sự (x->â->y liền mạch 100%, s gọn đầu trái)", [
            [("x", None, None), ("a", "circumflex", None), ("y", None, None)],
            [("d", None, None), ("u", "horn", "dotbelow"), ("n", None, None), ("g", None, None)],
            [("s", None, None), ("o", "circumflex", "acute"), ("n", None, None), ("g", None, None)],
            [("s", None, None), ("u", "horn", "dotbelow")],
        ]),
    ]

    hdr2_h = 52
    PW_CELL = TOTAL_W // 2  # 720 px
    PH_CELL = 162
    ROWS_P = 4
    total_h = sec1_h + hdr2_h + ROWS_P * PH_CELL

    sheet = np.full((total_h, TOTAL_W, 3), 252, dtype=np.uint8)

    # Header 1
    cv2.rectangle(sheet, (0, 0), (TOTAL_W - 1, hdr1_h - 1), (26, 46, 80), -1)
    cv2.putText(
        sheet,
        "PHAN 1 (v4): 24 CHU THUONG | KHONG DAU: a,c,d,dcroat,g,o,q | KHONG CUOI: q,o,s | SUA v,o,s,e,x,t,y,i",
        (14, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    highlight_cells = {"v", "o", "s", "e", "x", "q", "t", "y"}

    for idx, g in enumerate(lc_order):
        r, c = divmod(idx, COLS_A)
        x0 = c * CW_A
        y0 = hdr1_h + r * CH_A
        is_desc = g in ("g", "y", "p", "q")
        bl_y = y0 + (72 if is_desc else 96)
        xh_y = int(round(bl_y - pgs.XH * SC_A))

        cv2.rectangle(sheet, (x0, y0), (x0 + CW_A - 1, y0 + CH_A - 1), (218, 224, 232), 1)
        if g in highlight_cells:
            cv2.rectangle(sheet, (x0 + 1, y0 + 1), (x0 + CW_A - 2, y0 + CH_A - 2), (40, 175, 75), 2)
        cv2.line(sheet, (x0 + 8, bl_y), (x0 + CW_A - 8, bl_y), (215, 165, 165), 1)
        cv2.line(sheet, (x0 + 8, xh_y), (x0 + CW_A - 8, xh_y), (225, 232, 242), 1)

        d_info = dual_bank[g]
        ox, oy = d_info["ox"], d_info["oy"]

        for sub_idx, (m_yup, sub_cx, tint) in enumerate([
            (d_info["init_mask"], x0 + 66, (95, 35, 18)),
            (d_info["medial_mask"], x0 + 174, (135, 75, 30)),
        ]):
            m_yd = np.flipud(m_yup)
            mh_u, mw_u = m_yd.shape
            rw = max(2, int(round(mw_u * SC_A)))
            rh = max(2, int(round(mh_u * SC_A)))
            rs = cv2.resize(m_yd, (rw, rh), interpolation=cv2.INTER_AREA)
            top_upm = oy + mh_u
            py0 = int(round(bl_y - top_upm * SC_A))
            px0 = sub_cx - rw // 2

            ys0, ys1 = max(y0 + 18, py0), min(y0 + CH_A - 4, py0 + rh)
            xs0, xs1 = max(x0 + 4, px0), min(x0 + CW_A - 4, px0 + rw)
            if ys1 > ys0 and xs1 > xs0:
                patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0].astype(np.float32) / 255.0
                for ch_i, val in enumerate(tint):
                    sheet[ys0:ys1, xs0:xs1, ch_i] = np.clip(
                        sheet[ys0:ys1, xs0:xs1, ch_i] * (1.0 - patch) + val * patch, 0, 255
                    ).astype(np.uint8)

            if sub_idx == 0:
                if d_info["has_entry_dot"]:
                    in_px = int(round(px0 + (d_info["x_in_init"] - ox) * SC_A))
                    in_py = int(round(bl_y - d_info["y_in_init"] * SC_A))
                    cv2.circle(sheet, (in_px, in_py), 3, (20, 195, 40), -1, lineType=cv2.LINE_AA)
                if d_info["has_exit_dot"]:
                    out_px = int(round(px0 + (d_info["x_out_init"] - ox) * SC_A))
                    out_py = int(round(bl_y - d_info["y_out_init"] * SC_A))
                    cv2.circle(sheet, (out_px, out_py), 3, (25, 35, 235), -1, lineType=cv2.LINE_AA)
            else:
                if d_info["has_entry_dot"]:
                    win_px = int(round(px0 + (d_info["x_weld_in"] - ox) * SC_A))
                    win_py = int(round(bl_y - d_info["y_weld_in"] * SC_A))
                    cv2.circle(sheet, (win_px, win_py), 3, (185, 120, 20), -1, lineType=cv2.LINE_AA)

        cv2.putText(sheet, f"{g} (Dau tu | Noi tiep)", (x0 + 8, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (30, 55, 90), 1, cv2.LINE_AA)

    # Header 2
    cv2.rectangle(sheet, (0, sec1_h), (TOTAL_W - 1, sec1_h + hdr2_h - 1), (30, 62, 96), -1)
    cv2.putText(
        sheet,
        "PHAN 2 (v4): KIEM CHUNG LIEN MACH 100% (v->i, v->e VONG MEM, x->a->y, a->t, u->y, h->i KHONG DUT NET)",
        (14, sec1_h + 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    SC_P = 0.088
    total_pairs_checked = 0
    all_fails = []

    for p_idx, (plabel, words_list) in enumerate(phrases):
        r, c = divmod(p_idx, 2)
        x0 = c * PW_CELL
        y0 = sec1_h + hdr2_h + r * PH_CELL
        bl_y = y0 + 110

        cv2.rectangle(sheet, (x0, y0), (x0 + PW_CELL - 1, y0 + PH_CELL - 1), (215, 222, 230), 1)
        if p_idx in (1, 3, 7):
            cv2.rectangle(sheet, (x0 + 1, y0 + 1), (x0 + PW_CELL - 2, y0 + PH_CELL - 2), (45, 175, 80), 2)
        cv2.putText(sheet, plabel, (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 95, 45), 1, cv2.LINE_AA)

        word_imgs = []
        for w_chars in words_list:
            w_str = "".join(c_t[0] for c_t in w_chars)
            w_specs = [(bname, vmod, tone, dual_bank[bname], marks_C) for (bname, vmod, tone) in w_chars]
            wm, wox, woy, n_chk, w_fails = render_word_monotonic_v4(w_specs, word_label=w_str)
            total_pairs_checked += n_chk
            all_fails.extend(w_fails)
            word_imgs.append((wm, wox, woy))

        p_m = np.zeros((10, 10), dtype=np.uint8)
        p_ox, p_oy = 0, 0
        cur_wx = 0
        for w_i, (wm, wox, woy) in enumerate(word_imgs):
            wys, wxs = np.where(wm > 0)
            if len(wxs) == 0:
                continue
            w_xmin, w_xmax = int(wxs.min()) + wox, int(wxs.max()) + wox
            dx_w = cur_wx - w_xmin
            if w_i == 0:
                p_m, p_ox, p_oy = wm.copy(), wox + dx_w, woy
            else:
                p_m, p_ox, p_oy = pgs._paste_yup(p_m, p_ox, p_oy, wm, wox + dx_w, woy)
            cur_wx += (w_xmax - w_xmin) + 140

        m_yd = np.flipud(p_m)
        mh_u, mw_u = m_yd.shape
        sc_use = min(SC_P, (PW_CELL - 34) / max(1.0, float(mw_u)))
        xh_y = int(round(bl_y - pgs.XH * sc_use))
        cv2.line(sheet, (x0 + 14, bl_y), (x0 + PW_CELL - 14, bl_y), (215, 165, 165), 1)
        cv2.line(sheet, (x0 + 14, xh_y), (x0 + PW_CELL - 14, xh_y), (225, 232, 242), 1)

        rw = max(2, int(round(mw_u * sc_use)))
        rh = max(2, int(round(mh_u * sc_use)))
        rs = cv2.resize(m_yd, (rw, rh), interpolation=cv2.INTER_AREA)

        top_upm = p_oy + mh_u
        py0 = int(round(bl_y - top_upm * sc_use))
        px0 = x0 + (PW_CELL - rw) // 2

        ys0, ys1 = max(y0 + 28, py0), min(y0 + PH_CELL - 4, py0 + rh)
        xs0, xs1 = max(x0 + 8, px0), min(x0 + PW_CELL - 8, px0 + rw)
        if ys1 > ys0 and xs1 > xs0:
            patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0].astype(np.float32) / 255.0
            for ch_i, val in enumerate((95, 35, 18)):
                sheet[ys0:ys1, xs0:xs1, ch_i] = np.clip(
                    sheet[ys0:ys1, xs0:xs1, ch_i] * (1.0 - patch) + val * patch, 0, 255
                ).astype(np.uint8)

    cv2.imwrite(OUT_V4_PATH, sheet)
    if all_fails:
        print(f"[AUDIT FAIL] {len(all_fails)}/{total_pairs_checked} pairs disconnected:")
        for fl in all_fails:
            print("  -", fl)
    else:
        print(f"[AUDIT PASS] 100% ({total_pairs_checked}/{total_pairs_checked}) connected pairs verified unbroken!")
    print(f"[OK] Saved Method C (v4) Dual-Form Matrix sheet -> {OUT_V4_PATH} ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
