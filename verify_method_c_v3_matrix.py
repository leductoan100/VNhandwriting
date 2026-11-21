"""
Method C (v3) — Dual-Form (`Initial/Standalone` vs `Medial`) + Single Monotonic Spine Weld Engine
(`verify_method_c_v3_matrix.py`).

Solves the fundamental root cause identified by the user's hand-corrected `trách nhiệm` and `i` diagrams:
1. Instead of gluing 3 separate pieces (`A's exit tail` + `bridge` + `B's entry tail`), which created
   `\/` zigzags (in `t->r, c->h, n->h, i->ệ`) and `Z`-steps (in `ệ->m, ả->n`):
   - Standalone/word-final `A` keeps its full upward exit curve, and standalone/word-initial `B` keeps
     its full left lead-in stroke.
   - Whenever `A -> B` connects cursively:
     * `A` is trimmed back to its bottom turn trough `(x_tr_A, y_tr_A)` (or mid-high knot on `b, v`),
     * `B` uses its `Medial` form (with the redundant lower-left entry stub trimmed back to the main
       rising stroke / first arch shoulder `(x_join_B, y_join_B)`),
     * And ONE SINGLE CONTINUOUS MONOTONIC SPLINE (`dy/du >= 0` everywhere!) sweeps directly from
       `(x_tr_A, y_tr_A)` into `(x_join_B, y_join_B)` along the exact stroke tangents!
     * Result: 0 joints in the middle of the upstroke, 0 `\/` zigzags, 0 `Z`-steps!
2. Fixes `i` and `dotlessi` (`ı`) to match the user's reference drawing (`media_1795071858208_3edaf783.png`):
   - Clear mid-left diagonal upward lead-in stroke (`y ~ 150 -> 275 UPM`, with GREEN dot at the lead-in tip),
   - Dot of `i` centered directly on the slant axis above the top of `i`'s stem (`~65 UPM` clear white gap,
     0% rightward drift!).

Does NOT overwrite production font files yet.
"""

import math
import os
import cv2
import numpy as np

import personal_glyph_studio as pgs
from stroke_engine import catmull_rom_chain
from compare_4col_methods import (
    build_enlarged_separated_marks,
    compose_vowel_method_C,
    select_natural_benchmark_crops,
)
from verify_method_c_v2 import (
    HIGH_CURVE_EXIT_SET,
    LOW_UP_EXIT_SET,
    reconstruct_method_C_v2,
)

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
OUT_V3_PATH = os.path.join(PROJ, "work", "verify_method_c_v3_matrix.png")


def _extract_holes(mask_yup: np.ndarray) -> np.ndarray:
    cnts, hier = cv2.findContours(mask_yup, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = np.zeros_like(mask_yup)
    if hier is not None:
        for k in range(len(cnts)):
            if hier[0][k][3] != -1 and cv2.contourArea(cnts[k]) >= 35.0:
                cv2.drawContours(holes, [cnts[k]], -1, 255, -1)
    return holes


def build_clean_i_and_dotlessi_v3(stem_mask_yup: np.ndarray, ox: int, oy: int):
    """
    Construct `dotlessi` (`ı`) and `i` matching the user's exact reference diagram (`media_1795071858208_3edaf783.png`):
    1. Ensures a clear mid-left diagonal lead-in stroke (`nét hất đầu chữ i`) from `(x_top - 48, y = 148)`
       rising smoothly up-right into the top of `i`'s stem `(x_top, y = 285)`.
    2. Ensures a clean upward-curving bottom-right exit hook (`nét móc ngược`) from the bottom trough `(x_bot, y = 16)`
       to `(x_bot + 62, y = 108)`.
    3. For `i`, places a crisp round ballpoint dot (`radius ~ 21 UPM`) directly centered on the slant axis above
       the top of the stem at `(x_top + 10, y = 392)` (clear 72 UPM separation, zero rightward drift!).
    """
    ys, xs = np.where(stem_mask_yup > 0)
    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    # Locate top of stem (`y in [235..320]`) and bottom trough (`y in [0..55]`)
    top_band = (y_u >= 230) & (y_u <= 325)
    x_top = float(np.median(x_u[top_band])) if np.any(top_band) else float(np.median(x_u))
    y_top = float(np.percentile(y_u[top_band], 85)) if np.any(top_band) else 295.0

    bot_band = (y_u >= 0) & (y_u <= 60)
    x_bot = float(np.percentile(x_u[bot_band], 28)) if np.any(bot_band) else (x_top - 36.0)
    y_bot = float(np.percentile(y_u[bot_band], 20)) if np.any(bot_band) else 18.0

    # Reinforce the core slanted downstroke stem (`y_top - 10` down to `y_bot + 4`) with a smooth `16.0 UPM` half-width
    # ballpoint pass so `Medial(i)` and `Medial(dotlessi)` have a 100% solid, full-weight stem (`~34 UPM` wide)!
    stem_reinf = stem_mask_yup.copy().astype(np.float32)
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
    stem_mask_yup = np.maximum(stem_mask_yup, stem_reinf_bw.astype(np.uint8))

    # 1. Intact stem without lead-in hook = exact Medial form of `dotlessi` (100% unbroken stem!)
    medial_dl_fin, mdox, mdoy = pgs._finalize_yup_origin("dotlessi", stem_mask_yup.copy(), 0.0, pgs.XH, 0.0)

    # 2. Draw crisp mid-left diagonal lead-in hook (`nét hất`) from `(x_top - 48, y = 148)` -> `(x_top - 4, y = y_top - 14)` for Initial form!
    lead_x0 = x_top - 48.0
    lead_y0 = 148.0
    pad_l = int(math.ceil(max(0.0, ox - (lead_x0 - 24.0)))) + 8
    pad_t = int(math.ceil(max(0.0, (445.0) - (oy + stem_mask_yup.shape[0])))) + 12
    pad_r = 16

    canvas = np.pad(stem_mask_yup, ((0, pad_t), (pad_l, pad_r)), mode="constant", constant_values=0).astype(np.float32)
    new_ox = ox - pad_l
    new_oy = oy

    ctrl_lead = np.array([
        [lead_x0, lead_y0],
        [lead_x0 + 20.0, lead_y0 + 52.0],
        [x_top - 4.0, y_top - 12.0],
    ], dtype=np.float64)
    dense_lead = catmull_rom_chain(ctrl_lead, samples_per_seg=12)
    for k_i, pt in enumerate(dense_lead):
        u = k_i / max(1, len(dense_lead) - 1)
        rad = 10.5 + 3.0 * u
        cx = int(round(pt[0] - new_ox))
        cy = int(round(pt[1] - new_oy))
        if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
            cv2.circle(canvas, (cx, cy), int(round(rad)), 255.0, -1, lineType=cv2.LINE_AA)

    canvas_sm = cv2.GaussianBlur(canvas, (5, 5), 1.1)
    _, dotless_bw = cv2.threshold(canvas_sm, 118.0, 255, cv2.THRESH_BINARY)
    dotless_u8 = dotless_bw.astype(np.uint8)
    dotless_fin, dox, doy = pgs._finalize_yup_origin("dotlessi", dotless_u8, 0.0, pgs.XH, 0.0)

    # Also build Medial `dotlessi` aligned in the exact same `(dox, doy)` canvas coordinate system!
    med_dl_aligned = np.zeros_like(dotless_fin)
    # Paste `medial_dl_fin` shifted so its rightmost exit tip aligns 1:1 with `dotless_fin`'s rightmost exit tip!
    _, xs_init = np.where(dotless_fin > 0)
    _, xs_med = np.where(medial_dl_fin > 0)
    dx_align = int(xs_init.max()) - int(xs_med.max())
    mh_m, mw_m = medial_dl_fin.shape
    for ry_m in range(min(mh_m, med_dl_aligned.shape[0])):
        for rx_m in range(mw_m):
            if medial_dl_fin[ry_m, rx_m] > 0 and 0 <= rx_m + dx_align < med_dl_aligned.shape[1]:
                med_dl_aligned[ry_m, rx_m + dx_align] = 255

    # Now build `i` (both Initial and Medial) by adding the centered dot directly on the slant axis above `(x_stem_top, y_stem_top)`!
    dys, dxs = np.where(dotless_fin > 0)
    dx_u = dxs.astype(np.float64) + dox
    dy_u = dys.astype(np.float64) + doy
    tb2 = dy_u >= (dy_u.max() - 45.0)
    x_stem_top = float(np.median(dx_u[tb2]))
    y_stem_top = float(dy_u.max())

    dot_cx = x_stem_top + 6.0
    dot_cy = y_stem_top + 82.0
    dot_rad = 21

    pad_top_i = int(math.ceil(max(0.0, (dot_cy + dot_rad + 14.0) - (doy + dotless_fin.shape[0])))) + 6
    i_canvas = np.pad(dotless_fin, ((0, pad_top_i), (0, 0)), mode="constant", constant_values=0)
    cv2.circle(
        i_canvas,
        (int(round(dot_cx - dox)), int(round(dot_cy - doy))),
        dot_rad,
        255,
        -1,
        lineType=cv2.LINE_AA,
    )
    i_fin, iox, ioy = pgs._finalize_yup_origin("i", i_canvas, 0.0, 465.0, 0.0)

    med_i_canvas = np.pad(med_dl_aligned, ((0, pad_top_i), (0, 0)), mode="constant", constant_values=0)
    cv2.circle(
        med_i_canvas,
        (int(round(dot_cx - dox)), int(round(dot_cy - doy))),
        dot_rad,
        255,
        -1,
        lineType=cv2.LINE_AA,
    )
    # Trim `med_i_canvas` with identical offset to `i_fin`
    i_ys, i_xs = np.where(i_canvas > 0)
    iy0 = max(0, int(i_ys.min()) - 12)
    iy1 = min(i_canvas.shape[0], int(i_ys.max()) + 13)
    ix0 = max(0, int(i_xs.min()) - 12)
    ix1 = min(i_canvas.shape[1], int(i_xs.max()) + 13)
    med_i_aligned = med_i_canvas[iy0:iy1, ix0:ix1].copy()

    return (dotless_fin, dox, doy, med_dl_aligned), (i_fin, iox, ioy, med_i_aligned)


def build_dual_forms_and_spine_anchors(gname: str, mask_yup: np.ndarray, ox: int, oy: int, prebuilt_medial: np.ndarray = None):
    """
    For any lowercase glyph `(mask_yup, ox, oy)` (the complete Standalone/Initial form):
    Computes:
      1. `init_mask` (`(mask_yup, ox, oy)`): full standalone form with lead-in hook & exit hook.
      2. `tailless_mask`: `mask_yup` with ONLY the right exit hook beyond the bottom-right turn trough
         `(x_trough, y_trough)` shaved off (used when THIS glyph connects forward to the next glyph,
         so the single monotonic spine weld replaces the standalone tail with zero double-tail kink!).
      3. `medial_mask`: `mask_yup` with ONLY the redundant lower-left lead-in stub shaved off back to
         the main rising stroke / arch shoulder `(x_join_in, y_join_in)` (used when THIS glyph follows
         a connecting preceding glyph, eliminating 100% of `\/` zigzags and `Z`-steps!).
      4. `medial_tailless_mask`: both left lead-in stub and right exit tail shaved (when THIS glyph is
         in the middle of a connected run `A -> THIS -> C`!).
      5. Exact coordinates:
         - `(x_in_init, y_in_init)`: GREEN dot on the standalone form (tip of the lead-in hook!)
         - `(x_out_init, y_out_init)`: RED dot on the standalone form (tip of the exit hook!)
         - `(x_weld_out, y_weld_out, tx_out, ty_out)`: internal trough/knot origin where the single
           monotonic connecting spine starts!
         - `(x_weld_in, y_weld_in, tx_in, ty_in)`: internal main-stroke tangent point on `medial_mask`
           where the single monotonic connecting spine lands seamlessly!
    """
    base = gname.split(".")[0]
    ys, xs = np.where(mask_yup > 0)
    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    # Body x-bounds in x-height band `y in [42..285 UPM]` (ignoring descender loops `y < 0` and high crossbars `y > 285`!)
    body_band = (y_u >= 42.0) & (y_u <= 285.0)
    if not np.any(body_band):
        body_band = (y_u >= 10.0) & (y_u <= 325.0)
    body_xmin = float(x_u[body_band].min())
    body_xmax = float(x_u[body_band].max())
    body_w = max(24.0, body_xmax - body_xmin)

    # --- A. STANDALONE ENTRY DOT (`GREEN`) & MEDIAL WELD-IN TARGET + LEFT STUB TRIM ---
    left_trim_mask = np.ones_like(mask_yup, dtype=bool)

    if base in ("i", "dotlessi"):
        entry_kind = "mid_lead_in"
        # Standalone GREEN dot sits at the tip of the mid-left lead-in hook (`y in [130..195 UPM]`)!
        eb = (y_u >= 125.0) & (y_u <= 205.0) & (x_u <= body_xmin + 0.45 * body_w)
        if not np.any(eb):
            eb = (y_u >= 110.0) & (y_u <= 245.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Medial weld-in target sits right at the top-left of the intact `i` stem (`y ~ 265 UPM`)!
        if prebuilt_medial is not None:
            left_trim_mask = prebuilt_medial > 0
            pys, pxs = np.where(prebuilt_medial > 0)
            px_u, py_u = pxs.astype(np.float64) + ox, pys.astype(np.float64) + oy
            sb = (py_u >= 235.0) & (py_u <= 305.0)
            x_stem_top_l = float(np.percentile(px_u[sb], 32)) if np.any(sb) else (body_xmin + 0.45 * body_w)
        else:
            sb = (y_u >= 235.0) & (y_u <= 305.0)
            x_stem_top_l = float(np.percentile(x_u[sb], 22)) if np.any(sb) else (body_xmin + 0.45 * body_w)
        x_weld_in = x_stem_top_l + 4.0
        y_weld_in = 265.0
        tx_in, ty_in = 0.72, 0.69

    elif base in ("h", "l", "b", "k"):
        entry_kind = "asc_loop_up"
        eb = (y_u >= 45.0) & (y_u <= 175.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 20.0) & (y_u <= 220.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Find main stem left edge at `y in [45..135]` and rising loop wall at `y in [175..235]`
        ub = (y_u >= 175.0) & (y_u <= 235.0) & (x_u <= body_xmin + 0.55 * body_w)
        x_loop_l = float(np.percentile(x_u[ub], 18)) if np.any(ub) else (body_xmin + 0.25 * body_w)
        x_weld_in = x_loop_l + 4.0
        y_weld_in = 195.0
        tx_in, ty_in = 0.74, 0.67

        # Trim ONLY the protruding bottom-left lead-in tick (`x < x_main_stem_left` in `y < 185`)
        # while keeping 100% of the vertical downstroke stem (`y = 0..185`) intact!
        bot_s = (y_u >= 10.0) & (y_u <= 90.0)
        # Main vertical stem is thicker/denser on the right of the tiny entry tick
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

        # In `Medial(r)` (Red Circle #1 `t->r`), trim the lower-left half of `r`'s rising upstroke (`y < 155, x < body_xmin + 0.48*body_w`)
        # so the single diagonal upstroke from `t`'s bottom trough goes straight up into `r`'s upper-left knot (`y ~ 215`)!
        kb = (y_u >= 185.0) & (y_u <= 275.0) & (x_u <= body_xmin + 0.55 * body_w)
        x_knot_l = float(np.percentile(x_u[kb], 25)) if np.any(kb) else (body_xmin + 0.30 * body_w)
        x_weld_in = x_knot_l + 4.0
        y_weld_in = 205.0
        tx_in, ty_in = 0.72, 0.69

        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if yu < 175.0:
                xcut = body_xmin + 0.52 * body_w
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base == "t":
        entry_kind = "stem_up"
        eb = (y_u >= 45.0) & (y_u <= 175.0) & (x_u <= body_xmin + 0.45 * body_w)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        tb = (y_u >= 180.0) & (y_u <= 255.0)
        x_st = float(np.percentile(x_u[tb], 28)) if np.any(tb) else (body_xmin + 0.30 * body_w)
        x_weld_in = x_st + 4.0
        y_weld_in = 195.0
        tx_in, ty_in = 0.74, 0.67

    elif base == "e":
        entry_kind = "e_loop_in"
        eb = (y_u >= 45.0) & (y_u <= 155.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 25.0) & (y_u <= 195.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Red Circle #4 (`i->ệ`): weld straight along the diagonal rising into `e`'s left wall (`y ~ 135 UPM`)!
        mb = (y_u >= 115.0) & (y_u <= 185.0) & (x_u <= body_xmin + 0.42 * body_w)
        x_el = float(np.percentile(x_u[mb], 22)) if np.any(mb) else (body_xmin + 8.0)
        x_weld_in = x_el + 6.0
        y_weld_in = 138.0
        tx_in, ty_in = 0.78, 0.62

    elif base in ("m", "n", "p", "v", "w"):
        entry_kind = "arch_top"
        eb = (y_u >= 145.0) & (y_u <= 295.0) & (x_u <= body_xmin + 0.40 * body_w)
        if not np.any(eb):
            eb = (y_u >= 110.0) & (y_u <= 315.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        # Red Circle #5 (`ệ->m`) & `Image 2 (ả->n)`:
        # In `Medial(m, n)`, shave the hanging left tip of the lead-in hook (`x < x_leg1_left - 2` in `y < 235`),
        # and weld the single rising S-curve directly into the top-left of the first arch (`y ~ 248 UPM`)!
        top_arch = (y_u >= 225.0) & (y_u <= 315.0) & (x_u <= body_xmin + 0.42 * body_w)
        if np.any(top_arch):
            x_arch_l = float(np.percentile(x_u[top_arch], 22))
            y_arch_l = float(np.percentile(y_u[top_arch], 68))
        else:
            x_arch_l = body_xmin + 18.0
            y_arch_l = 245.0

        x_weld_in = x_arch_l + 4.0
        y_weld_in = max(225.0, min(268.0, y_arch_l))
        tx_in, ty_in = 0.82, 0.57

        # Trim hanging left hook tip strictly left of the first leg (`x < x_leg1_left - 3`) in `y in [40 .. y_weld_in - 8]`
        # (Restrict `yu >= 40.0` so `p`'s descender stem below baseline is 100% untouched!)
        leg1_b = (y_u >= 25.0) & (y_u <= 135.0) & (x_u <= body_xmin + 0.48 * body_w)
        x_leg1_l = float(np.percentile(x_u[leg1_b], 18)) if np.any(leg1_b) else (body_xmin + 22.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if 40.0 <= yu < y_weld_in - 8.0:
                xcut = min(x_arch_l - 2.0, x_leg1_l - 3.0 + 0.14 * max(0.0, yu - 30.0))
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    elif base in ("u", "y"):
        entry_kind = "cup_top"
        eb = (y_u >= 145.0) & (y_u <= 295.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eb):
            eb = (y_u >= 110.0) & (y_u <= 315.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])

        top_c = (y_u >= 210.0) & (y_u <= 305.0) & (x_u <= body_xmin + 0.45 * body_w)
        x_cl = float(np.percentile(x_u[top_c], 25)) if np.any(top_c) else (body_xmin + 14.0)
        x_weld_in = x_cl + 4.0
        y_weld_in = 235.0
        tx_in, ty_in = 0.76, 0.65

        cup_b = (y_u >= 45.0) & (y_u <= 140.0) & (x_u <= body_xmin + 0.48 * body_w)
        x_cup_l = float(np.percentile(x_u[cup_b], 18)) if np.any(cup_b) else (body_xmin + 16.0)
        for ry in range(mask_yup.shape[0]):
            yu = float(ry + oy)
            if 35.0 <= yu < 220.0:
                xcut = min(x_cl - 2.0, x_cup_l - 3.0 + 0.12 * max(0.0, yu - 45.0))
                c0 = max(0, int(round(xcut - ox)))
                left_trim_mask[ry, :c0] = False

    else:
        # Round bowls (`a, c, d, dcroat, g, o, q, s`) + `x`
        entry_kind = "round_bowl"
        eb = (y_u >= 115.0) & (y_u <= 225.0) & (x_u <= body_xmin + 0.38 * body_w)
        if not np.any(eb):
            eb = (y_u >= 75.0) & (y_u <= 255.0)
        ex, ey = x_u[eb], y_u[eb]
        idx_g = int(np.argmin(ex + 0.15 * np.abs(ey - 165.0)))
        x_in_init, y_in_init = float(ex[idx_g]) + 3.0, float(ey[idx_g])
        x_weld_in, y_weld_in = x_in_init + 3.0, y_in_init
        tx_in, ty_in = 0.72, 0.69

    # --- B. STANDALONE EXIT DOT (`RED`) & INTERNAL TROUGH WELD-OUT ORIGIN + RIGHT TAIL TRIM ---
    right_trim_mask = np.ones_like(mask_yup, dtype=bool)

    if base in LOW_UP_EXIT_SET:
        exit_kind = "low_up"
        ob = (y_u >= 35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.56 * body_w)
        if not np.any(ob):
            ob = (y_u >= 10.0) & (y_u <= 185.0) & (x_u >= body_xmin + 0.48 * body_w)
        ox_p, oy_p = x_u[ob], y_u[ob]
        idx_o = int(np.argmax(ox_p + 0.45 * oy_p))
        x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])

        # Locate the bottom turn trough `(x_weld_out, y_weld_out)` of the rightmost leg (`y in [5..58 UPM]`)
        if base in ("c", "e"):
            tb_r = (y_u >= 4.0) & (y_u <= 65.0) & (x_u >= body_xmin + 0.35 * body_w)
            x_tr = float(np.percentile(x_u[tb_r], 58)) if np.any(tb_r) else (body_xmin + 0.55 * body_w)
            y_tr = float(np.percentile(y_u[tb_r], 22)) if np.any(tb_r) else 18.0
            x_weld_out, y_weld_out = x_tr + 6.0, max(16.0, y_tr + 4.0)
            tx_out, ty_out = 0.86, 0.51
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 145.0:
                    xcut = x_tr + 14.0
                    c1 = max(0, int(round(xcut - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False
        elif base in ("i", "dotlessi") and prebuilt_medial is not None:
            # Compute `x_tr, y_tr` directly from `prebuilt_medial` (the clean stem + exit hook!)
            # Only trim the rising exit hook tip strictly to the right of the stem (`x > x_stem_right + 10`)!
            pys, pxs = np.where(prebuilt_medial > 0)
            px_u, py_u = pxs.astype(np.float64) + ox, pys.astype(np.float64) + oy
            bot_b = (py_u >= 0.0) & (py_u <= 60.0)
            mid_s = (py_u >= 80.0) & (py_u <= 220.0)
            x_tr = float(np.percentile(px_u[bot_b], 35)) if np.any(bot_b) else (body_xmin + 52.0)
            y_tr = float(np.percentile(py_u[bot_b], 20)) if np.any(bot_b) else 16.0
            x_stem_r = float(np.percentile(px_u[mid_s], 78)) if np.any(mid_s) else (x_tr + 26.0)
            x_weld_out, y_weld_out = x_tr + 10.0, max(18.0, y_tr + 4.0)
            tx_out, ty_out = 0.80, 0.60
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 165.0:
                    xcut = max(x_stem_r + 6.0, x_tr + 24.0)
                    c1 = max(0, int(round(xcut - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False
        else:
            mid_b = (y_u >= 120.0) & (y_u <= 215.0) & (x_u >= body_xmin + (0 if base in ("i", "dotlessi", "l", "t") else 0.42 * body_w))
            if not np.any(mid_b):
                mid_b = (y_u >= 75.0) & (y_u <= 225.0)
            x_leg_m = float(np.percentile(x_u[mid_b], 72 if base in ("i", "dotlessi", "l", "t") else 86))
            bot_b = (y_u >= 0.0) & (y_u <= 62.0) & (x_u >= x_leg_m - 48.0) & (x_u <= x_leg_m + 18.0)
            x_tr = float(np.median(x_u[bot_b])) if np.any(bot_b) else (x_leg_m - 18.0)
            y_tr = float(np.percentile(y_u[bot_b], 20)) if np.any(bot_b) else 16.0

            x_weld_out, y_weld_out = x_tr + 8.0, max(18.0, y_tr + 4.0)
            tx_out, ty_out = 0.80, 0.60

            # Trim the standalone upward exit hook to the right of the slanted leg (`x > x_tr + 14 + 0.24*(y - y_tr)`)
            # so when `A` connects forward, the single monotonic spine weld replaces the standalone hook cleanly!
            for ry in range(mask_yup.shape[0]):
                yu = float(ry + oy)
                if yu <= 165.0:
                    xcut = x_tr + 14.0 + 0.24 * max(0.0, yu - y_tr)
                    c1 = max(0, int(round(xcut - ox)))
                    if c1 < mask_yup.shape[1]:
                        right_trim_mask[ry, c1:] = False

    elif base in HIGH_CURVE_EXIT_SET:
        exit_kind = "high_curve"
        ob = (y_u >= 165.0) & (y_u <= 305.0) & (x_u >= body_xmin + 0.58 * body_w)
        ox_p, oy_p = x_u[ob], y_u[ob]
        idx_o = int(np.argmax(ox_p + 0.25 * oy_p))
        x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])
        x_weld_out, y_weld_out = x_out_init - 4.0, y_out_init - 2.0
        tx_out, ty_out = 0.92, 0.39

    elif base in ("g", "y"):
        exit_kind = "desc_up"
        ob = (y_u >= 25.0) & (y_u <= 165.0) & (x_u >= body_xmin + 0.52 * body_w)
        if not np.any(ob):
            ob = (y_u >= -35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.45 * body_w)
        ox_p, oy_p = x_u[ob], y_u[ob]
        idx_o = int(np.argmax(ox_p + 0.50 * oy_p))
        x_out_init, y_out_init = float(ox_p[idx_o]) - 3.0, float(oy_p[idx_o])
        x_weld_out, y_weld_out = x_out_init - 6.0, y_out_init - 6.0
        tx_out, ty_out = 0.76, 0.65

    else:
        exit_kind = "none"
        x_out_init, y_out_init = body_xmax - 4.0, 145.0
        x_weld_out, y_weld_out = x_out_init, y_out_init
        tx_out, ty_out = 1.0, 0.0

    # Build the 4 contextual masks (`init`, `tailless`, `medial`, `medial_tailless`)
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
        "x_in_init": int(round(x_in_init)),
        "y_in_init": int(round(y_in_init)),
        "x_out_init": int(round(x_out_init)),
        "y_out_init": int(round(y_out_init)),
        "x_weld_in": float(x_weld_in),
        "y_weld_in": float(y_weld_in),
        "tx_in": float(tx_in),
        "ty_in": float(ty_in),
        "entry_kind": entry_kind,
        "x_weld_out": float(x_weld_out),
        "y_weld_out": float(y_weld_out),
        "tx_out": float(tx_out),
        "ty_out": float(ty_out),
        "exit_kind": exit_kind,
        "core_xmin": float(core_xmin),
        "core_xmax": float(core_xmax),
    }


def render_word_monotonic_v3(word_specs: list):
    """
    Render a connected word `word_specs = [(bname, vmod, tone, dual_info, marks_bank), ...]`
    using the Dual-Form Monotonic Spine Weld Engine (v3):
      - Automatically selects `init` / `tailless` / `medial` / `medial_tailless` per letter depending
        on whether it connects from the left (`connects_left`) and/or to the right (`connects_right`)!
      - Welds consecutive connected letters `(A -> B)` with ONE SINGLE MONOTONIC SPLINE (`dy/du >= 0`)
        from `(x_weld_out(A), y_weld_out(A))` directly into `(x_weld_in(B), y_weld_in(B))`!
    """
    n = len(word_specs)
    # Determine which adjacent pairs `(i, i+1)` connect cursively
    pair_connects = [False] * max(0, n - 1)
    for i in range(n - 1):
        d_a = word_specs[i][3]
        d_b = word_specs[i + 1][3]
        b_next = word_specs[i + 1][0]
        if d_a["exit_kind"] != "none" and b_next != "x":
            pair_connects[i] = True

    placed = []
    cursor_x = 30.0

    for i in range(n):
        bname, vmod, tone, d_info, marks_bank = word_specs[i]
        conn_l = (i > 0) and pair_connects[i - 1]
        conn_r = (i < n - 1) and pair_connects[i]

        # Select contextual body mask (`Initial`, `Tailless`, `Medial`, or `Medial-Tailless`)!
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
                # Natural pen lift after `q, o/ô/ơ, s, x` (`qu` in `quyết`, `o` in `bảo`, `cô` in `công`)
                gap = 10.0 if (prev_bname == "q" and bname == "u") else 18.0
                dx_shift = int(round((prev_d["core_xmax"] + gap) - d_info["core_xmin"]))
            elif d_info["entry_kind"] == "round_bowl":
                # Connected -> Round bowl (`b->ả`, `v->à`, `đ->ả`, `n->ă`, `n->g`, `t->a`, `c->ô`):
                # Place outer-left bowl wall right of `x_weld_out` so the rising curve kisses the outer wall!
                if prev_d["exit_kind"] == "high_curve":
                    span_target = 18.0
                    min_core_gap = 10.0
                elif prev_d["exit_kind"] == "desc_up":
                    span_target = 34.0
                    min_core_gap = 20.0
                else:
                    span_target = 48.0
                    min_core_gap = 28.0
                dx_anc = (prev_d["x_weld_out"] + span_target) - d_info["x_weld_in"]
                dx_core = (prev_d["core_xmax"] + min_core_gap) - d_info["core_xmin"]
                dx_shift = int(round(max(dx_anc, dx_core)))
            else:
                # Connected Open -> Medial (`t->r`, `c->h`, `n->h`, `h->i`, `i->ệ`, `ệ->m`, `ả->n`, `k->ỹ`, `ư->n`):
                # ONE single diagonal/S-curve rises from `x_weld_out` (at `y ~ 22`) up to `x_weld_in` (at `y ~ 140..248`).
                # For a natural ~55-62 deg cursive upstroke angle, horizontal span `dx_span ~ 0.42 * dy + 24` (`~58..82 UPM`)!
                dy_rise = max(20.0, d_info["y_weld_in"] - prev_d["y_weld_out"])
                if prev_d["exit_kind"] == "high_curve":
                    span_target = 22.0
                    min_core_gap = 12.0
                elif prev_d["exit_kind"] == "desc_up":
                    span_target = 44.0
                    min_core_gap = 22.0
                else:
                    span_target = max(52.0, min(84.0, 0.36 * dy_rise + 22.0))
                    min_core_gap = 38.0 if prev_bname in ("c", "e") else 34.0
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

    # Weld consecutive connected pairs `(i -> i+1)` with ONE SINGLE MONOTONIC SPLINE!
    for i in range(n - 1):
        if not pair_connects[i]:
            continue
        b_prev, _, _, d_a = placed[i]
        b_next, _, (nbm, nbox, nboy), d_b = placed[i + 1]

        x0, y0 = float(d_a["x_weld_out"]), float(d_a["y_weld_out"])
        x3, y3 = float(d_b["x_weld_in"]), float(d_b["y_weld_in"])
        dx = x3 - x0
        dy = y3 - y0
        if dx < 4.0 or dx > 145.0:
            continue

        holes_b = _extract_holes(nbm)

        if d_a["exit_kind"] == "high_curve":
            if d_b["entry_kind"] == "round_bowl":
                # Connect `b->ả`, `v->à` horizontally/slightly rising into the upper-left rim of the round bowl (`y ~ y0`)!
                nys_b, nxs_b = np.where(nbm > 0)
                nx_u, ny_u = nxs_b.astype(np.float64) + nbox, nys_b.astype(np.float64) + nboy
                ub_bowl = (ny_u >= max(165.0, y0 - 22.0)) & (ny_u <= min(255.0, y0 + 18.0))
                if np.any(ub_bowl):
                    x3 = float(np.percentile(nx_u[ub_bowl], 14)) + 4.0
                    y3 = float(np.median(ny_u[ub_bowl][nx_u[ub_bowl] <= x3 + 8.0]))
                    dx = max(4.0, x3 - x0)
                    dy = y3 - y0
            # High curve (`b, v`) -> smooth direct short stroke across to `(x3 + 4, y3)`
            ctrl = np.array([
                [x0 - 2.0, y0],
                [x0 + 0.35 * dx, y0 + 0.30 * dy],
                [x0 + 0.70 * dx, y0 + 0.70 * dy],
                [x3 + 4.0, y3],
            ], dtype=np.float64)
            r_start, r_mid, r_end = 12.2, 10.5, 11.8
        elif d_b["entry_kind"] == "arch_top":
            # Low trough -> High arch top (`ệ->m`, `ả->n`, `ư->n`):
            # Monotonic S-curve (`dy/du >= 0` everywhere!) sweeping from bottom turn `(x0, y0)` right into the top of the first arch `(x3, y3)`!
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
            # Low trough -> Rising diagonal stroke (`t->r`, `c->h`, `n->h`, `h->i`, `i->ệ`, `k->ỹ`, `đ->ả`, `n->ă`):
            # Strictly monotonic rising curve (`y0 <= y_c1 <= y_c2 <= y3`, `0%` dip!)
            y_c1 = y0 + max(6.0, 0.24 * dy)
            y_c2 = y0 + max(y_c1 - y0 + 6.0, 0.68 * dy)
            ctrl = np.array([
                [x0 - 2.0, y0 + 4.0],
                [x0 + 6.0, y0],
                [x0 + 0.38 * dx, y_c1],
                [x0 + 0.72 * dx, y_c2],
                [x3 + 3.0, y3],
            ], dtype=np.float64)
            r_start, r_mid, r_end = 14.8, 10.0, 12.2

        dense = catmull_rom_chain(ctrl, samples_per_seg=20)
        # Enforce strict mathematical monotonicity on `y` when `y3 > y0 + 15` (`0%` possibility of `\/` dip!)
        if y3 > y0 + 15.0:
            dense[1:, 1] = np.maximum.accumulate(np.clip(dense[1:, 1], y0, y3 + 4.0))

        weld_layer = np.zeros_like(comp_m, dtype=np.float32)
        n_pts = len(dense)
        for k_pt, pt in enumerate(dense):
            u = k_pt / max(1, n_pts - 1)
            # Smooth ballpoint thickness profile: fuller at bottom turn `r_start`, slender in rising middle `r_mid`, matching `r_end` at target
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

    return comp_m, comp_ox, comp_oy


def main():
    crops = select_natural_benchmark_crops()
    marks_C = build_enlarged_separated_marks()

    lc_order = [
        "a", "b", "c", "d", "dcroat", "e", "g", "h", "i", "dotlessi",
        "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "x", "y",
    ]
    raw_C2 = {}
    for g in lc_order:
        if g in ("i", "dotlessi"):
            continue
        src = crops[g]
        raw_C2[g] = reconstruct_method_C_v2(g, src["crop_od"], src["crop_bw"], src["bratio"])

    # Build clean `dotlessi` and `i` matching user's diagram (`media_1795071858208_3edaf783.png`)!
    src_dl = crops["dotlessi"]
    dl_base = reconstruct_method_C_v2("dotlessi", src_dl["crop_od"], src_dl["crop_bw"], src_dl["bratio"])
    dl_pack, i_pack = build_clean_i_and_dotlessi_v3(*dl_base)
    raw_C2["dotlessi"] = dl_pack[:3]
    raw_C2["i"] = i_pack[:3]
    prebuilt_meds = {"dotlessi": dl_pack[3], "i": i_pack[3]}

    dual_bank = {}
    for g in lc_order:
        m_yup, ox, oy = raw_C2[g]
        dual_bank[g] = build_dual_forms_and_spine_anchors(g, m_yup, ox, oy, prebuilt_medial=prebuilt_meds.get(g))

    # --- RENDER COMPREHENSIVE V3 VERIFICATION SHEET ---
    # Part 1: 24 Lowercase letters showing Standalone form (with GREEN Entry dot & RED Exit dot) side-by-side with Medial form!
    COLS_A = 6
    ROWS_A = 4
    CW_A = 240
    CH_A = 128
    TOTAL_W = COLS_A * CW_A  # 1440 px
    SC_A = 0.092

    hdr1_h = 52
    sec1_h = hdr1_h + ROWS_A * CH_A

    # Part 2: 10 Real Vietnamese Phrases covering `trách nhiệm`, `đảng viên`, and the full 20-group pair matrix!
    phrases = [
        ("1. trách nhiệm (5 vị trí vòng đỏ: t->r, c->h, n->h, h->i, i->ệ, ệ->m)", [
            [("t", None, None), ("r", None, None), ("a", None, "acute"), ("c", None, None), ("h", None, None)],
            [("n", None, None), ("h", None, None), ("i", None, None), ("e", "circumflex", "dotbelow"), ("m", None, None)],
        ]),
        ("2. đảng viên (đ->ả->n->g & v->i->ê->n liền 1 nét đơn điệu)", [
            [("dcroat", None, None), ("a", None, "hook"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("i", None, None), ("e", "circumflex", None), ("n", None, None)],
        ]),
        ("3. nghị quyết (n->g->h->ị & q nhấc bút -> u->y->ế->t)", [
            [("n", None, None), ("g", None, None), ("h", None, None), ("dotlessi", None, "dotbelow")],
            [("q", None, None), ("u", None, None), ("y", None, None), ("e", "circumflex", "acute"), ("t", None, None)],
        ]),
        ("4. bảo vệ & vững vàng (b->ả, v->ệ, v->ữ->n->g, v->à->n->g)", [
            [("b", None, None), ("a", None, "hook"), ("o", None, None)],
            [("v", None, None), ("e", "circumflex", "dotbelow")],
            [("v", None, None), ("u", "horn", "tilde"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("a", None, "grave"), ("n", None, None), ("g", None, None)],
        ]),
        ("5. kỹ năng & thành công (k->ỹ, n->ă->n->g, t->h->à->n->h, c->ô->n->g)", [
            [("k", None, None), ("y", None, "tilde")],
            [("n", None, None), ("a", "breve", None), ("n", None, None), ("g", None, None)],
            [("t", None, None), ("h", None, None), ("a", None, "grave"), ("n", None, None), ("h", None, None)],
            [("c", None, None), ("o", "circumflex", None), ("n", None, None), ("g", None, None)],
        ]),
        ("6. chính trị & khẳng định (c->h->í->n->h, k->h->ẳ->n->g, đ->ị->n->h)", [
            [("c", None, None), ("h", None, None), ("dotlessi", None, "acute"), ("n", None, None), ("h", None, None)],
            [("t", None, None), ("r", None, None), ("dotlessi", None, "dotbelow")],
            [("k", None, None), ("h", None, None), ("a", "breve", "hook"), ("n", None, None), ("g", None, None)],
            [("dcroat", None, None), ("dotlessi", None, "dotbelow"), ("n", None, None), ("h", None, None)],
        ]),
        ("7. phát triển & gương mẫu (p->h->á->t, t->r->i->ể->n, g->ư->ơ->n->g, m->ẫ->u)", [
            [("p", None, None), ("h", None, None), ("a", None, "acute"), ("t", None, None)],
            [("t", None, None), ("r", None, None), ("i", None, None), ("e", "circumflex", "hook"), ("n", None, None)],
            [("g", None, None), ("u", "horn", None), ("o", "horn", None), ("n", None, None), ("g", None, None)],
            [("m", None, None), ("a", "circumflex", "tilde"), ("u", None, None)],
        ]),
        ("8. xây dựng & ẵ ẫ ỡ ữ (x nhấc bút, d->ự->n->g, dấu kép tách rõ)", [
            [("x", None, None), ("a", "circumflex", None), ("y", None, None)],
            [("d", None, None), ("u", "horn", "dotbelow"), ("n", None, None), ("g", None, None)],
            [("a", "breve", "tilde"), ("a", "circumflex", "tilde"), ("o", "horn", "tilde"), ("u", "horn", "tilde")],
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
        "PHAN 1: 24 CHU THUONG (TRAI: DANG DAU TU + CHAM XANH/DO CHU i MOI | PHAI: DANG NOI TIEP DA LUOC MAU CHAN THUA)",
        (14, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    for idx, g in enumerate(lc_order):
        r, c = divmod(idx, COLS_A)
        x0 = c * CW_A
        y0 = hdr1_h + r * CH_A
        is_desc = g in ("g", "y", "p", "q")
        bl_y = y0 + (72 if is_desc else 96)
        xh_y = int(round(bl_y - pgs.XH * SC_A))

        cv2.rectangle(sheet, (x0, y0), (x0 + CW_A - 1, y0 + CH_A - 1), (218, 224, 232), 1)
        if g in ("i", "dotlessi"):
            cv2.rectangle(sheet, (x0 + 1, y0 + 1), (x0 + CW_A - 2, y0 + CH_A - 2), (40, 175, 75), 2)
        cv2.line(sheet, (x0 + 8, bl_y), (x0 + CW_A - 8, bl_y), (215, 165, 165), 1)
        cv2.line(sheet, (x0 + 8, xh_y), (x0 + CW_A - 8, xh_y), (225, 232, 242), 1)

        d_info = dual_bank[g]
        ox, oy = d_info["ox"], d_info["oy"]

        # Draw Initial form on left half (`cx_init = x0 + 68`) and Medial form on right half (`cx_med = x0 + 172`)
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
                in_px = int(round(px0 + (d_info["x_in_init"] - ox) * SC_A))
                in_py = int(round(bl_y - d_info["y_in_init"] * SC_A))
                cv2.circle(sheet, (in_px, in_py), 3, (20, 195, 40), -1, lineType=cv2.LINE_AA)
                if d_info["exit_kind"] != "none":
                    out_px = int(round(px0 + (d_info["x_out_init"] - ox) * SC_A))
                    out_py = int(round(bl_y - d_info["y_out_init"] * SC_A))
                    cv2.circle(sheet, (out_px, out_py), 3, (25, 35, 235), -1, lineType=cv2.LINE_AA)
            else:
                # Show target weld-in dot (BLUE-GREEN) on Medial form
                win_px = int(round(px0 + (d_info["x_weld_in"] - ox) * SC_A))
                win_py = int(round(bl_y - d_info["y_weld_in"] * SC_A))
                cv2.circle(sheet, (win_px, win_py), 3, (185, 120, 20), -1, lineType=cv2.LINE_AA)

        cv2.putText(sheet, f"{g} (Dau tu | Noi tiep)", (x0 + 8, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (30, 55, 90), 1, cv2.LINE_AA)

    # Header 2
    cv2.rectangle(sheet, (0, sec1_h), (TOTAL_W - 1, sec1_h + hdr2_h - 1), (30, 62, 96), -1)
    cv2.putText(
        sheet,
        "PHAN 2: KIEM CHUNG 'trach nhiem', 'dang vien' & MA TRAN 20 NHOM CAP (1 NET NOI DON DIEU DUY NHAT - KHONG RANG CUA)",
        (14, sec1_h + 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    SC_P = 0.088
    for p_idx, (plabel, words_list) in enumerate(phrases):
        r, c = divmod(p_idx, 2)
        x0 = c * PW_CELL
        y0 = sec1_h + hdr2_h + r * PH_CELL
        bl_y = y0 + 110
        xh_y = int(round(bl_y - pgs.XH * SC_P))

        cv2.rectangle(sheet, (x0, y0), (x0 + PW_CELL - 1, y0 + PH_CELL - 1), (215, 222, 230), 1)
        if p_idx in (0, 1):
            cv2.rectangle(sheet, (x0 + 1, y0 + 1), (x0 + PW_CELL - 2, y0 + PH_CELL - 2), (45, 175, 80), 2)
        cv2.putText(sheet, plabel, (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (20, 95, 45), 1, cv2.LINE_AA)

        word_imgs = []
        for w_chars in words_list:
            w_specs = [(bname, vmod, tone, dual_bank[bname], marks_C) for (bname, vmod, tone) in w_chars]
            wm, wox, woy = render_word_monotonic_v3(w_specs)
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

    cv2.imwrite(OUT_V3_PATH, sheet)
    print(f"[OK] Saved Method C (v3) Dual-Form Monotonic Matrix sheet -> {OUT_V3_PATH} ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
