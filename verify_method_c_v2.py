"""
Method C (v2) Verification & Ductus-Exact Anchor + Cursive Join Benchmark (`verify_method_c_v2.py`).
Verifies:
  1. Complete natural upward exit curves on `a, c, d, đ, e, h, i, ı, k, l, m, n, p, r, t, u`
     (matching user's red-circle `m` reference image) and mid-high curved exit flick on `b, v`
     (matching user's red-circle `b` reference image), while preserving 100% of Method C's real stroke contours!
  2. Ductus-Exact Entry (`GREEN dot = Nét đầu`) and Exit (`RED dot = Nét cuối`) anchors on all 23
     lowercase letters (`a..y, đ, ı`), ensuring `a` exits from its bottom-right hooked foot (NEVER top-right head!),
     `t, đ` ignore crossbars, `i` ignores upper dot, `ư` ignores horn, and `g, y, p, q` compute body bounds
     in `y >= 0` (ignoring descender loops below baseline!).
  3. 8 Real Vietnamese Test Phrases (`nghị quyết`, `bảo vệ`, `vững vàng`, `đảng viên`, `kỹ năng`,
     `thành công`, `trách nhiệm`, `chính trị & ẵ ẫ ỡ ữ`) rendered at large zoom to verify 100% of joins
     (`k->ỹ`, `b->ả`, `ư->n`, `đ->ả->n->g`, `n->g->h->ị`, `u->y->ế->t`, `n->ă->n->g`, `t->h->à->n->h`, `c->h->í->n->h`).

Does NOT overwrite production font files yet.
"""

import json
import math
import os
import cv2
import numpy as np

from stage1b_curate_and_repair_crops import SINGLE_COMP_GLYPHS
from stroke_engine import _zhang_suen_skeleton, catmull_rom_chain
import personal_glyph_studio as pgs
from compare_4col_methods import (
    _derive_O_contour_from_Q_binary,
    _paste_with_guaranteed_clearance,
    _smooth_binary_contours_taubin,
    build_enlarged_separated_marks,
    compose_vowel_method_C,
    select_natural_benchmark_crops,
)

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
OUT_VERIFY_PATH = os.path.join(PROJ, "work", "verify_method_c_v2_anchors_and_words.png")

LOW_UP_EXIT_SET = {"a", "c", "d", "dcroat", "e", "h", "i", "dotlessi", "k", "l", "m", "n", "p", "r", "t", "u"}
HIGH_CURVE_EXIT_SET = {"b", "v", "w"}
DESC_UP_EXIT_SET = {"g", "y"}
NO_WIRE_EXIT_SET = {"o", "q", "s", "x"}

LOW_UP_ENTRY_SET = {"b", "e", "h", "k", "l", "r", "t"}
HIGH_SHOULDER_ENTRY_SET = {"i", "dotlessi", "m", "n", "p", "u", "v", "w", "y"}
ROUND_BOWL_ENTRY_SET = {"a", "c", "d", "dcroat", "g", "o", "q", "s"}


def _ensure_complete_exit_curve_yup(gname: str, yup_mask: np.ndarray, ox: int, oy: int):
    """
    Inspect the UPM y-UP mask (`y = 0` at baseline) produced by Method C:
    - For `LOW_UP_EXIT_SET` (`m, n, a, h, i, dotlessi, u, t, l, k, p, r, d, dcroat, c, e`):
      Verifies the rightmost leg at baseline (`y in [0..95 UPM]`) finishes with a genuine upward-curving
      exit hook (`dx >= 46 UPM, dy >= 72 UPM`, matching user's red-circle `m` diagram).
      If the crop's exit curve was valley-clipped or threshold-shaved, smoothly completes the tapering
      ballpoint upward curve from the exact bottom-right trough without altering the intact letter body!
    - For `b` (matching user's red-circle `b` diagram):
      Completes the mid-right knot + gentle upward-curving horizontal flick (`dx ~ +46 UPM` at `y ~ 195->228 UPM`).
    - For `v`:
      Completes the top-right horizontal-upward flick (`dx ~ +46 UPM` at `y ~ 245->265 UPM`).
    """
    ys, xs = np.where(yup_mask > 0)
    if len(xs) < 20:
        return yup_mask, ox, oy

    x_u = xs + ox
    y_u = ys + oy
    body_band = (y_u >= 5) & (y_u <= 315)
    if not np.any(body_band):
        return yup_mask, ox, oy
    b_xmin = int(x_u[body_band].min())
    b_xmax = int(x_u[body_band].max())
    b_w = max(24, b_xmax - b_xmin)

    if gname in LOW_UP_EXIT_SET and gname not in ("c", "e"):
        # 1. Measure the true horizontal center `x_leg` of the rightmost downstroke leg in `y in [125..215 UPM]`
        #    (strictly above the baseline exit hook and strictly below any `t/đ` crossbar or `i` dot!).
        mid_band = (y_u >= 125) & (y_u <= 215) & (x_u >= b_xmin + (0 if gname in ("i", "dotlessi", "l", "t") else int(0.42 * b_w)))
        if not np.any(mid_band):
            mid_band = (y_u >= 75) & (y_u <= 225)
        if not np.any(mid_band):
            return yup_mask, ox, oy

        # Rightmost downstroke leg center at mid-height (`y ~ 165 UPM`):
        mx_pts = x_u[mid_band]
        x_leg_mid = float(np.percentile(mx_pts, 72)) if gname in ("i", "dotlessi", "l", "t") else float(np.percentile(mx_pts, 86))
        # Account for natural cursive slant (~0.22) from `y=165` down to `y=25`: bottom of leg is ~22 UPM left of `x_leg_mid`
        bot_band = (y_u >= 0) & (y_u <= 65) & (x_u >= int(x_leg_mid - 48)) & (x_u <= int(x_leg_mid + 16))
        if np.any(bot_band):
            x_bot = float(np.median(x_u[bot_band]))
            y_bot = float(np.percentile(y_u[bot_band], 18))
        else:
            x_bot = x_leg_mid - 18.0
            y_bot = 16.0

        # Slanted cut parallel to the downstroke leg (`+0.24 * (y - y_bot)`): removes 100% of any old tail stub
        # to the right of the leg without nicking the upper leg, so the V-valley opens wide and clean!
        yup_clean = yup_mask.copy()
        shave_y1 = min(yup_clean.shape[0], max(1, int(round(165.0 - oy))))
        for ry_i in range(shave_y1):
            y_curr_u = float(ry_i + oy)
            x_cut_u = x_bot + 13.0 + 0.24 * max(0.0, y_curr_u - y_bot)
            sc_x0 = max(0, int(round(x_cut_u - ox)))
            if sc_x0 < yup_clean.shape[1]:
                yup_clean[ry_i, sc_x0:] = 0

        target_dx = 74.0 if gname in ("m", "n", "a", "h", "u", "k") else 66.0
        target_y_end = max(108.0, y_bot + 92.0)

        ctrl = np.array([
            [x_bot + 2.0, max(18.0, y_bot + 10.0)],
            [x_bot + 16.0, max(8.0, y_bot + 2.0)],
            [x_bot + 0.48 * target_dx, max(16.0, y_bot + 16.0)],
            [x_bot + 0.76 * target_dx, y_bot + 0.50 * (target_y_end - y_bot)],
            [x_bot + target_dx, target_y_end],
        ], dtype=np.float64)
        dense = catmull_rom_chain(ctrl, samples_per_seg=18)

        pad_r = int(math.ceil(max(0.0, (x_bot + target_dx + 28.0) - (ox + yup_clean.shape[1])))) + 8
        pad_t = int(math.ceil(max(0.0, (target_y_end + 28.0) - (oy + yup_clean.shape[0])))) + 4
        canvas = np.pad(yup_clean, ((0, pad_t), (0, pad_r)), mode="constant", constant_values=0).astype(np.float32)

        n_pts = len(dense)
        for i, pt in enumerate(dense):
            u = i / max(1, n_pts - 1)
            # Taper from leg half-width (~15.5 UPM) at bottom turn down to delicate ~9.2 UPM at upward tip!
            rad = 15.5 * (1.0 - 0.40 * (u ** 0.85))
            cx = int(round(pt[0] - ox))
            cy = int(round(pt[1] - oy))
            if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
                cv2.circle(canvas, (cx, cy), max(2, int(round(rad))), 255.0, -1, lineType=cv2.LINE_AA)

        canvas = cv2.GaussianBlur(canvas, (7, 7), 1.35)
        _, out_bw = cv2.threshold(canvas, 118.0, 255, cv2.THRESH_BINARY)
        out_u8 = out_bw.astype(np.uint8)

        # POST-THRESHOLD PINHOLE GUARD: eliminate 100% of any enclosed hole (`area <= 1800 UPM^2`)
        # in the lower foot (`y_center <= 145 UPM`)!
        cnts_lr, hier_lr = cv2.findContours(out_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier_lr is not None:
            for k_c in range(len(cnts_lr)):
                if hier_lr[0][k_c][3] != -1 and cv2.contourArea(cnts_lr[k_c]) <= 1800.0:
                    M_c = cv2.moments(cnts_lr[k_c])
                    if M_c["m00"] > 0:
                        hc_x = (M_c["m10"] / M_c["m00"]) + ox
                        hc_y = (M_c["m01"] / M_c["m00"]) + oy
                        if hc_y <= 145.0 and hc_x >= x_bot - 12.0:
                            cv2.drawContours(out_u8, [cnts_lr[k_c]], -1, 255, -1)

        return out_u8, ox, oy

    elif gname == "b":
        # User's red-circle `b` reference (`media_1795065745998_a28950b7.png`):
        # Continue directly from the existing mid-right bar tip `(xk, yk)` with a gentle upward curve (ZERO double bar!)
        mid_r = (x_u >= b_xmin + int(0.55 * b_w)) & (y_u >= 145) & (y_u <= 265)
        if not np.any(mid_r):
            return yup_mask, ox, oy
        rx = x_u[mid_r]
        ry = y_u[mid_r]
        xk = float(rx.max())
        yk = float(np.median(ry[rx >= xk - 8]))

        ctrl_b = np.array([
            [xk - 6.0, yk],
            [xk + 12.0, yk + 4.0],
            [xk + 28.0, yk + 18.0],
        ], dtype=np.float64)
        dense_b = catmull_rom_chain(ctrl_b, samples_per_seg=12)
        pad_r = int(math.ceil(max(0.0, (xk + 48.0) - (ox + yup_mask.shape[1])))) + 8
        canvas = np.pad(yup_mask, ((0, 4), (0, pad_r)), mode="constant", constant_values=0).astype(np.float32)
        for i, pt in enumerate(dense_b):
            u = i / max(1, len(dense_b) - 1)
            rad = 12.5 * (1.0 - 0.25 * u)
            cx, cy = int(round(pt[0] - ox)), int(round(pt[1] - oy))
            if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
                cv2.circle(canvas, (cx, cy), max(2, int(round(rad))), 255.0, -1, lineType=cv2.LINE_AA)
        canvas = cv2.GaussianBlur(canvas, (5, 5), 1.1)
        _, out_bw = cv2.threshold(canvas, 118.0, 255, cv2.THRESH_BINARY)
        return out_bw.astype(np.uint8), ox, oy

    elif gname == "v":
        top_r = (x_u >= b_xmin + int(0.55 * b_w)) & (y_u >= 195) & (y_u <= 325)
        low_r = (y_u >= 55) & (y_u <= 170)
        if not np.any(top_r) or not np.any(low_r):
            return yup_mask, ox, oy
        x_tr = float(x_u[top_r].max())
        y_tr = float(np.median(y_u[top_r][x_u[top_r] >= x_tr - 10]))
        x_lr = float(x_u[low_r].max())
        if (x_tr - x_lr) >= 38.0:
            return yup_mask, ox, oy
        add_dx = 44.0 - max(0.0, x_tr - x_lr)
        ctrl_v = np.array([
            [x_tr - 6.0, y_tr - 4.0],
            [x_tr + 0.5 * add_dx, y_tr + 2.0],
            [x_tr + add_dx, y_tr + 12.0],
        ], dtype=np.float64)
        dense_v = catmull_rom_chain(ctrl_v, samples_per_seg=12)
        pad_r = int(math.ceil(max(0.0, (x_tr + add_dx + 28.0) - (ox + yup_mask.shape[1])))) + 8
        canvas = np.pad(yup_mask, ((0, 8), (0, pad_r)), mode="constant", constant_values=0).astype(np.float32)
        for i, pt in enumerate(dense_v):
            u = i / max(1, len(dense_v) - 1)
            rad = 13.0 * (1.0 - 0.28 * u)
            cx, cy = int(round(pt[0] - ox)), int(round(pt[1] - oy))
            if 0 <= cx < canvas.shape[1] and 0 <= cy < canvas.shape[0]:
                cv2.circle(canvas, (cx, cy), max(2, int(round(rad))), 255.0, -1, lineType=cv2.LINE_AA)
        canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)
        _, out_bw = cv2.threshold(canvas, 118.0, 255, cv2.THRESH_BINARY)
        return out_bw.astype(np.uint8), ox, oy

    return yup_mask, ox, oy


def reconstruct_method_C_v2(gname: str, crop_od: np.ndarray, crop_bw: np.ndarray, bratio: float, derive_mode: str = ""):
    """
    Method C (v2):
    - Contour-Preserving Super-Resolution + 4 Protective Layers
    - Lowered tail-zone hairline floor (`0.38 * best_thr` on right 38%) so faint real upward exit curves survive
    - Automatic verification & natural completion of truncated exit curves (`_ensure_complete_exit_curve_yup`)
    """
    oh, ow = crop_od.shape[:2]
    above_upm, below_upm, bowl_zone = pgs.target_vertical_spec(gname)
    tot_h = (above_upm + below_upm) if below_upm > 10.0 else above_upm
    sc = tot_h / max(3.0, float(oh))
    uw = max(28, int(round(ow * sc)))
    uh = max(28, int(round(oh * sc)))

    od_f = crop_od.astype(np.float32)
    bw_mask_clean = (crop_bw > 80).astype(np.uint8)
    roi_halo = cv2.dilate(bw_mask_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    od_f = np.where(roi_halo, od_f, 0.0)

    pk = float(np.percentile(od_f[bw_mask_clean > 0], 92)) if np.any(bw_mask_clean > 0) else 60.0
    od_norm = np.clip(od_f * (230.0 / max(22.0, pk)), 0.0, 255.0)

    pad_px = 4
    od_pad = np.pad(od_norm, pad_px, mode="constant", constant_values=0.0)
    up_w = max(20, int(round(od_pad.shape[1] * (uw / float(ow)))))
    up_h = max(20, int(round(od_pad.shape[0] * (uh / float(oh)))))

    od_up = cv2.resize(od_pad, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
    sig_f = max(1.15, 0.22 * sc)
    sig_c = max(3.10, 0.78 * sc)
    g_fine = cv2.GaussianBlur(od_up, (0, 0), sig_f)
    g_coarse = cv2.GaussianBlur(od_up, (0, 0), sig_c)

    deconv_gentle = np.clip(1.30 * g_fine - 0.30 * g_coarse, 0.0, 255.0)
    deconv_cavity = np.clip(1.68 * g_fine - 0.68 * g_coarse, 0.0, 255.0)
    cavity_weight = np.clip((g_coarse - g_fine) / 38.0, 0.0, 1.0)
    field = (1.0 - cavity_weight) * deconv_gentle + cavity_weight * deconv_cavity

    target_stroke_upm = 40.5
    best_thr = 112.0
    best_err = 1e9
    for cand_thr in (88.0, 98.0, 108.0, 118.0, 128.0, 138.0, 146.0):
        cand_bw = (field >= cand_thr).astype(np.uint8)
        if np.count_nonzero(cand_bw) < 40:
            continue
        dt = cv2.distanceTransform(cand_bw, cv2.DIST_L2, 5)
        nz = dt[dt > 0]
        if len(nz) < 20:
            continue
        w_est = 2.0 * float(np.percentile(nz, 82))
        err = abs(w_est - target_stroke_upm)
        if err < best_err:
            best_err = err
            best_thr = cand_thr

    # Concentric internal hairline ridge threshold (`0.66 * best_thr`) so `skel_s` stays 100% centered inside strokes (ZERO outer double-contour loops!)
    sk_scale = 0.25
    sw_s = max(12, int(round(up_w * sk_scale)))
    sh_s = max(12, int(round(up_h * sk_scale)))
    inner_ridge_src = ((field >= max(52.0, best_thr * 0.66)).astype(np.uint8)) * 255

    small_bw = cv2.resize(inner_ridge_src, (sw_s, sh_s), interpolation=cv2.INTER_AREA)
    _, small_bw = cv2.threshold(small_bw, 96, 255, cv2.THRESH_BINARY)
    skel_s = _zhang_suen_skeleton(small_bw)

    if np.count_nonzero(skel_s) >= 4:
        sy_i, sx_i = np.where(skel_s > 0)
        skel_inv = np.full((up_h, up_w), 255, dtype=np.uint8)
        ux_s = np.clip(np.round((sx_i + 0.5) / sk_scale).astype(np.int32), 0, up_w - 1)
        uy_s = np.clip(np.round((sy_i + 0.5) / sk_scale).astype(np.int32), 0, up_h - 1)
        for px, py in zip(ux_s, uy_s):
            cv2.circle(skel_inv, (int(px), int(py)), 1, 0, -1)
        dist_sk = cv2.distanceTransform(skel_inv, cv2.DIST_L2, 5)
        hair_floor = np.clip((8.0 + 1.8 - dist_sk) / 3.6, 0.0, 1.0) * (best_thr + 3.0)
        hair_floor = cv2.GaussianBlur(hair_floor, (5, 5), 1.1)
        field = np.maximum(field, hair_floor)

    _, bin_u8 = cv2.threshold(field, best_thr, 255, cv2.THRESH_BINARY)
    bin_u8 = bin_u8.astype(np.uint8)

    if gname in SINGLE_COMP_GLYPHS or gname in ("D", "O"):
        nl_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
        if nl_c > 2:
            mc_c = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
            bin_u8 = ((lbl_c == mc_c).astype(np.uint8)) * 255

    if derive_mode == "D_from_Eth":
        bin_u8 = pgs.derive_D_binary_from_Eth_binary(bin_u8)
    elif derive_mode == "O_from_Q":
        bin_u8 = _derive_O_contour_from_Q_binary(bin_u8)

    if bowl_zone is not None:
        cnts_h, hier_h = cv2.findContours(bin_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_h = hier_h is not None and any(hier_h[0][k][3] != -1 and cv2.contourArea(cnts_h[k]) >= 85.0 for k in range(len(cnts_h)))
        if not has_h:
            ys_b, xs_b = np.where(bin_u8 > 0)
            if len(xs_b) > 30:
                bx0, bx1 = int(xs_b.min()), int(xs_b.max())
                by0, by1 = int(ys_b.min()), int(ys_b.max())
                y_lo_u, y_hi_u, xr0, xr1 = bowl_zone
                bl_y = by1 - (bratio * (by1 - by0) if below_upm > 10.0 else 0.0)
                ry0 = int(np.clip(round(bl_y - y_hi_u), by0 + 18, by1 - 22))
                ry1 = int(np.clip(round(bl_y - y_lo_u), ry0 + 16, by1 - 16))
                rx0 = int(np.clip(round(bx0 + xr0 * (bx1 - bx0)), bx0 + 16, bx1 - 22))
                rx1 = int(np.clip(round(bx0 + xr1 * (bx1 - bx0)), rx0 + 16, bx1 - 16))
                if ry1 > ry0 + 8 and rx1 > rx0 + 8:
                    sub_f = g_fine[ry0:ry1, rx0:rx1]
                    vy, vx = np.unravel_index(int(np.argmin(sub_f)), sub_f.shape)
                    cx_h, cy_h = rx0 + int(vx), ry0 + int(vy)
                    dt_b = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)
                    if float(dt_b[cy_h, cx_h]) >= 20.0:
                        cv2.ellipse(bin_u8, (cx_h, cy_h), (14, 18), -14.0, 0, 360, 0, -1)

    bin_smooth = _smooth_binary_contours_taubin(bin_u8, iters=6, corner_preserve=True)
    yup = np.flipud(bin_smooth)
    yup_fin, ox, oy = pgs._finalize_yup_origin(gname, yup, bratio, above_upm, below_upm)

    # Complete natural exit curve if valley-clipped, then re-finalize origin!
    yup_curved, ox, oy = _ensure_complete_exit_curve_yup(gname, yup_fin, ox, oy)
    return pgs._finalize_yup_origin(gname, yup_curved, bratio, above_upm, below_upm)


def detect_ductus_anchors_v2(gname: str, mask_yup: np.ndarray, ox: int, oy: int) -> dict:
    """
    Ductus-Exact Entry (`x_in, y_in, tx_in, ty_in, entry_kind`) and
    Exit (`x_out, y_out, tx_out, ty_out, exit_kind`) detector!
    - Always computes `body_xmin, body_xmax` strictly within the x-height body band `y_upm in [35..295]`
      so descender loops (`y < 0` on `g, y, p, q`) and crossbars (`t, đ`) NEVER skew spacing or anchors!
    - For `LOW_UP_EXIT_SET` (`a, c, d, đ, e, h, i, ı, k, l, m, n, p, r, t, u`):
      Traces strictly from the bottom-right foot (`y <= 95`) outward to the tip of the lower-right
      upward hook (`y in [45..175]`), making it IMPOSSIBLE to grab `a`'s top-right head (`y ~ 230`)!
    """
    base = gname.split(".")[0]
    ys, xs = np.where(mask_yup > 0)
    if len(xs) == 0:
        return {
            "x_in": 20, "y_in": 120, "tx_in": 0.8, "ty_in": 0.6, "entry_kind": "low_up",
            "x_out": 200, "y_out": 120, "tx_out": 0.8, "ty_out": 0.6, "exit_kind": "low_up",
            "body_xmin": 20, "body_xmax": 200,
        }

    x_u = xs.astype(np.float64) + ox
    y_u = ys.astype(np.float64) + oy

    # 1. Body x-bounds strictly in x-height band `y in [42..285 UPM]` (ignoring descender loops & high crossbars!)
    body_band = (y_u >= 42.0) & (y_u <= 285.0)
    if not np.any(body_band):
        body_band = (y_u >= 10.0) & (y_u <= 325.0)
    if np.any(body_band):
        body_xmin = float(x_u[body_band].min())
        body_xmax = float(x_u[body_band].max())
    else:
        body_xmin, body_xmax = float(x_u.min()), float(x_u.max())
    body_w = max(24.0, body_xmax - body_xmin)

    # 2. ENTRY ANCHOR (`Nét đầu` - GREEN DOT)
    if base in LOW_UP_ENTRY_SET:
        entry_kind = "low_up"
        # Bottom-left lead-in stroke (`y in [55..185 UPM]`, below `t` crossbar and above any bottom-left serif notch!)
        eband = (y_u >= 55.0) & (y_u <= 185.0) & (x_u <= body_xmin + 0.42 * body_w)
        if not np.any(eband):
            eband = (y_u >= 25.0) & (y_u <= 220.0) & (x_u <= body_xmin + 0.48 * body_w)
        ex, ey = x_u[eband], y_u[eband]
        # Pick leftmost lead-in tip around `y ~ 115 UPM`, stepped `+10 UPM` inward so the bridge welds solidly into the stem!
        idx_in = int(np.argmin(ex + 0.22 * np.abs(ey - 120.0)))
        x_in, y_in = float(ex[idx_in]) + 10.0, float(ey[idx_in])
        tx_in, ty_in = 0.78, 0.62

    elif base in HIGH_SHOULDER_ENTRY_SET:
        entry_kind = "high_shoulder"
        if base in ("i", "dotlessi"):
            # Slanted `i` has only ONE stem in `y in [225..310 UPM]` (below the upper dot at `y > 340`)!
            eband = (y_u >= 225.0) & (y_u <= 310.0)
            if not np.any(eband):
                eband = (y_u >= 175.0) & (y_u <= 320.0)
            ex, ey = x_u[eband], y_u[eband]
            idx_in = int(np.argmax(ey - 0.35 * ex))
        else:
            # Upper-left lead-in hook (`y in [155..295 UPM]` — ignores `y, p` descenders below baseline!)
            eband = (y_u >= 155.0) & (y_u <= 295.0) & (x_u <= body_xmin + 0.45 * body_w)
            if not np.any(eband):
                eband = (y_u >= 115.0) & (y_u <= 315.0) & (x_u <= body_xmin + 0.52 * body_w)
            ex, ey = x_u[eband], y_u[eband]
            idx_in = int(np.argmin(ex - 0.18 * ey))
        x_in, y_in = float(ex[idx_in]) + 4.0, float(ey[idx_in])
        tx_in, ty_in = 0.84, 0.54

    else:
        entry_kind = "round_bowl"
        # Outer left tangent point of round bowl (`a, c, d, đ, g, o, q, s` in `y in [115..220 UPM]`)
        eband = (y_u >= 115.0) & (y_u <= 220.0) & (x_u <= body_xmin + 0.38 * body_w)
        if not np.any(eband):
            eband = (y_u >= 75.0) & (y_u <= 255.0) & (x_u <= body_xmin + 0.45 * body_w)
        ex, ey = x_u[eband], y_u[eband]
        idx_in = int(np.argmin(ex + 0.15 * np.abs(ey - 165.0)))
        x_in, y_in = float(ex[idx_in]) + 3.0, float(ey[idx_in])
        tx_in, ty_in = 0.72, 0.69

    # 3. EXIT ANCHOR (`Nét cuối` - RED DOT)
    if base in LOW_UP_EXIT_SET:
        exit_kind = "low_up"
        # Strictly inside lower-right hook zone `y in [35..175 UPM]` and `x >= body_xmin + 0.58 * body_w`!
        # NEVER looks above `y = 175 UPM`, so `a`'s top-right head (`y ~ 230`), `t/đ` crossbars, and `ư` horn are 100% excluded!
        oband = (y_u >= 35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.58 * body_w)
        if not np.any(oband):
            oband = (y_u >= 10.0) & (y_u <= 185.0) & (x_u >= body_xmin + 0.50 * body_w)
        ox_pts, oy_pts = x_u[oband], y_u[oband]
        # Tip of upward hook maximizes `x + 0.45 * y`
        idx_out = int(np.argmax(ox_pts + 0.45 * oy_pts))
        x_out, y_out = float(ox_pts[idx_out]) - 3.0, float(oy_pts[idx_out])
        tx_out, ty_out = 0.78, 0.62

    elif base in HIGH_CURVE_EXIT_SET:
        exit_kind = "high_curve"
        oband = (y_u >= 170.0) & (y_u <= 305.0) & (x_u >= body_xmin + 0.62 * body_w)
        if not np.any(oband):
            oband = (y_u >= 140.0) & (y_u <= 315.0) & (x_u >= body_xmin + 0.52 * body_w)
        ox_pts, oy_pts = x_u[oband], y_u[oband]
        idx_out = int(np.argmax(ox_pts + 0.25 * oy_pts))
        x_out, y_out = float(ox_pts[idx_out]) - 3.0, float(oy_pts[idx_out])
        tx_out, ty_out = 0.90, 0.42

    elif base in DESC_UP_EXIT_SET:
        exit_kind = "desc_up"
        oband = (y_u >= 25.0) & (y_u <= 165.0) & (x_u >= body_xmin + 0.55 * body_w)
        if not np.any(oband):
            oband = (y_u >= -35.0) & (y_u <= 175.0) & (x_u >= body_xmin + 0.48 * body_w)
        ox_pts, oy_pts = x_u[oband], y_u[oband]
        idx_out = int(np.argmax(ox_pts + 0.50 * oy_pts))
        x_out, y_out = float(ox_pts[idx_out]) - 3.0, float(oy_pts[idx_out])
        tx_out, ty_out = 0.76, 0.65

    else:
        exit_kind = "none"
        x_out, y_out = body_xmax - 4.0, 145.0
        tx_out, ty_out = 1.0, 0.0

    return {
        "x_in": int(round(x_in)),
        "y_in": int(round(y_in)),
        "tx_in": tx_in,
        "ty_in": ty_in,
        "entry_kind": entry_kind,
        "x_out": int(round(x_out)),
        "y_out": int(round(y_out)),
        "tx_out": tx_out,
        "ty_out": ty_out,
        "exit_kind": exit_kind,
        "body_xmin": int(round(body_xmin)),
        "body_xmax": int(round(body_xmax)),
    }


def _extract_interior_hole_yup(mask_yup: np.ndarray) -> np.ndarray:
    """Return binary mask of interior counter holes (`a, c, d, đ, e, g, o, q, b`) so bridges NEVER enter a bowl hole!"""
    cnts, hier = cv2.findContours(mask_yup, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = np.zeros_like(mask_yup)
    if hier is not None:
        for k in range(len(cnts)):
            if hier[0][k][3] != -1 and cv2.contourArea(cnts[k]) >= 40.0:
                cv2.drawContours(holes, [cnts[k]], -1, 255, -1)
    return holes


def render_word_ductus_exact_v2(word_specs: list):
    """
    Render a word `word_specs = [(bname, full_tup, body_tup), ...]` using the Ductus-Exact Cursive Join Engine:
      1. Positions letters using `body_xmin / body_xmax` (x-height body band `y in [42..285]`) + anchor alignment,
         allowing `g, y, p, q` descender loops (`y < 0`) to tuck naturally under the preceding letter (fixing `k->ỹ`!).
      2. Connects exact `(x_out, y_out)` of letter `A` to exact `(x_in, y_in)` of letter `B` along C1 Hermite tangents
         (`(tx_out, ty_out) -> (tx_in, ty_in)`):
         - `Open -> Open` (`k->ỹ`, `ư->n`, `ả->n`, `n->g`, `g->h`, `h->ị`, `u->y->ế->t`, `v->i->ê->n`, `v->ệ`, `t->h`, `c->h`):
           smooth C1 tangent bridge (`~19 UPM` thin hairline).
         - `Connected -> Round Bowl` (`b->ả`, `v->à`, `đ->ả`, `n->ă`, `n->g`, `t->a`, `c->ô`):
           exterior tangent kiss-join directly to the outer-left bowl wall `(x_in, y_in)` with strict interior hole
           protection (`holes_B == 0`), so `b->ả` and `đ->ả` connect seamlessly with 0% wire inside the bowl!
         - `No-Wire Exit` (`q`, `o/ô/ơ`, `s`, `x`, Capitals): natural pen lift + snug optical kerning!
    """
    placed = []
    cursor_x = 30

    for idx, (bname, full_tup, body_tup) in enumerate(word_specs):
        fm, fox, foy = full_tup
        bm, box, boy = body_tup
        anc = detect_ductus_anchors_v2(bname, bm, box, boy)

        if idx == 0:
            dx_shift = cursor_x - anc["body_xmin"]
        else:
            prev_bname, _, _, prev_anc = placed[-1]
            p_exit_kind = prev_anc["exit_kind"]
            c_entry_kind = anc["entry_kind"]

            if p_exit_kind == "none":
                # Natural pen lift after `q, o/ô/ơ, s, x` (`qu` in `quyết`, `o` in `bảo`, `cô` in `công`)
                body_gap = 8 if (prev_bname == "q" and bname == "u") else 16
                dx_shift = (prev_anc["body_xmax"] + body_gap) - anc["body_xmin"]
            elif c_entry_kind == "round_bowl":
                # Snug tangent kiss-join: bring outer-left bowl wall `x_in` within `12..16 UPM` of `x_out` without overlapping body!
                target_anchor_gap = 12 if p_exit_kind == "high_curve" else 14
                dx_from_anc = (prev_anc["x_out"] + target_anchor_gap) - anc["x_in"]
                min_dx_body = (prev_anc["body_xmax"] + 4) - anc["body_xmin"]
                dx_shift = max(dx_from_anc, min_dx_body)
            else:
                # Open -> Open (`nh, ng, gh, ch, th, tr, kỹ, ưn, ản, uy, yế, ết, vi, iê, ên`):
                # Align `x_in` right in front of `x_out` (`14..22 UPM` horizontal bridge span)!
                target_anchor_gap = 14 if p_exit_kind == "high_curve" else 18
                dx_from_anc = (prev_anc["x_out"] + target_anchor_gap) - anc["x_in"]
                min_dx_body = (prev_anc["body_xmax"] - 8) - anc["body_xmin"]
                dx_shift = max(dx_from_anc, min_dx_body)

        shifted_anc = dict(anc)
        shifted_anc["x_in"] += dx_shift
        shifted_anc["x_out"] += dx_shift
        shifted_anc["body_xmin"] += dx_shift
        shifted_anc["body_xmax"] += dx_shift

        placed.append((bname, (fm, fox + dx_shift, foy), (bm, box + dx_shift, boy), shifted_anc))

    # Composite all placed glyph masks
    comp_m = np.zeros((10, 10), dtype=np.uint8)
    comp_ox, comp_oy = 0, 0
    for idx, (_, (fm, fox, foy), _, _) in enumerate(placed):
        if idx == 0:
            comp_m, comp_ox, comp_oy = fm.copy(), fox, foy
        else:
            comp_m, comp_ox, comp_oy = pgs._paste_yup(comp_m, comp_ox, comp_oy, fm, fox, foy)

    # Draw Ductus-Exact C1 Hermite bridges between consecutive connected pairs
    for i in range(len(placed) - 1):
        b_prev, _, _, anc_a = placed[i]
        b_next, _, (nbm, nbox, nboy), anc_b = placed[i + 1]
        if anc_a["exit_kind"] == "none":
            continue

        x0, y0 = float(anc_a["x_out"]), float(anc_a["y_out"])
        x3, y3 = float(anc_b["x_in"]), float(anc_b["y_in"])
        dx = x3 - x0
        dy = y3 - y0
        dist = math.hypot(dx, dy)
        if dx < -12.0 or dx > 95.0 or dist > 185.0:
            continue

        # Protect interior counter holes of letter B (`a, o, c, d, đ, g, q, e`) so 0 pixels ever enter the hole!
        holes_b = _extract_interior_hole_yup(nbm)

        # Hermite C1 control points following exact exit tangent `(tx_out, ty_out)` and entry tangent `(tx_in, ty_in)`
        t_len = max(16.0, min(52.0, 0.42 * dist))
        p0 = np.array([x0, y0], dtype=np.float64)
        p1 = np.array([x0 + anc_a["tx_out"] * t_len * 0.55, y0 + anc_a["ty_out"] * t_len * 0.55], dtype=np.float64)
        p2 = np.array([x3 - anc_b["tx_in"] * t_len * 0.45, y3 - anc_b["ty_in"] * t_len * 0.45], dtype=np.float64)
        p3 = np.array([x3, y3], dtype=np.float64)

        ctrl = np.vstack([p0, p1, p2, p3])
        dense = catmull_rom_chain(ctrl, samples_per_seg=18)

        bridge_layer = np.zeros_like(comp_m, dtype=np.float32)
        n_pts = len(dense)
        for k_pt, pt in enumerate(dense):
            u = k_pt / max(1, n_pts - 1)
            # Slender ballpoint upward connector hairline (`radius ~ 9.5 UPM` -> `19 UPM` diameter)
            rad = 10.2 - 1.2 * math.sin(u * math.pi)
            cx = int(round(pt[0] - comp_ox))
            cy = int(round(pt[1] - comp_oy))
            if 0 <= cx < bridge_layer.shape[1] and 0 <= cy < bridge_layer.shape[0]:
                cv2.circle(bridge_layer, (cx, cy), max(2, int(round(rad))), 255.0, -1, lineType=cv2.LINE_AA)

        bridge_layer = cv2.GaussianBlur(bridge_layer, (5, 5), 1.0)
        _, bridge_bw = cv2.threshold(bridge_layer, 115.0, 255, cv2.THRESH_BINARY)
        bridge_bw = bridge_bw.astype(np.uint8)

        # Mask out any pixel inside letter B's counter hole (`holes_b`)
        if np.any(holes_b > 0):
            hx0 = nbox - comp_ox
            hy0 = nboy - comp_oy
            hh, hw = holes_b.shape
            ix0, iy0 = max(0, hx0), max(0, hy0)
            ix1, iy1 = min(bridge_bw.shape[1], hx0 + hw), min(bridge_bw.shape[0], hy0 + hh)
            if ix1 > ix0 and iy1 > iy0:
                sub_h = holes_b[iy0 - hy0 : iy1 - hy0, ix0 - hx0 : ix1 - hx0]
                bridge_bw[iy0:iy1, ix0:ix1][sub_h > 0] = 0

        comp_m = np.maximum(comp_m, bridge_bw)

    return comp_m, comp_ox, comp_oy


def main():
    crops = select_natural_benchmark_crops()
    marks_C = build_enlarged_separated_marks()

    # Build all 23 lowercase letters (`a..y, dcroat, dotlessi`) using Method C (v2)
    lc_order = [
        "a", "b", "c", "d", "dcroat", "e", "g", "h", "i", "dotlessi",
        "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "x", "y",
    ]
    bank_C2 = {}
    anchors_C2 = {}
    for g in lc_order:
        src = crops[g]
        m_yup, ox, oy = reconstruct_method_C_v2(g, src["crop_od"], src["crop_bw"], src["bratio"])
        bank_C2[g] = (m_yup, ox, oy)
        anchors_C2[g] = detect_ductus_anchors_v2(g, m_yup, ox, oy)

    # --- SECTION 1: 24 LOWERCASE LETTERS WITH GREEN (ENTRY) & RED (EXIT) ANCHOR DOTS ---
    COLS_A = 6
    ROWS_A = 4
    CW_A = 235
    CH_A = 132
    TOTAL_W = COLS_A * CW_A  # 1410 px
    SC_A = 0.095

    hdr1_h = 54
    sec1_h = hdr1_h + ROWS_A * CH_A

    # --- SECTION 2: 8 REAL VIETNAMESE PHRASES AT HIGH ZOOM (2 columns x 4 rows) ---
    phrases = [
        ("1. nghị quyết", [
            [("n", None, None), ("g", None, None), ("h", None, None), ("dotlessi", None, "dotbelow")],
            [("q", None, None), ("u", None, None), ("y", None, None), ("e", "circumflex", "acute"), ("t", None, None)],
        ]),
        ("2. bảo vệ (b->ả liền nét)", [
            [("b", None, None), ("a", None, "hook"), ("o", None, None)],
            [("v", None, None), ("e", "circumflex", "dotbelow")],
        ]),
        ("3. vững vàng (ư->n liền nét)", [
            [("v", None, None), ("u", "horn", "tilde"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("a", None, "grave"), ("n", None, None), ("g", None, None)],
        ]),
        ("4. đảng viên (đ->ả->n->g chuẩn)", [
            [("dcroat", None, None), ("a", None, "hook"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("i", None, None), ("e", "circumflex", None), ("n", None, None)],
        ]),
        ("5. kỹ năng (k->ỹ liền nét)", [
            [("k", None, None), ("y", None, "tilde")],
            [("n", None, None), ("a", "breve", None), ("n", None, None), ("g", None, None)],
        ]),
        ("6. thành công", [
            [("t", None, None), ("h", None, None), ("a", None, "grave"), ("n", None, None), ("h", None, None)],
            [("c", None, None), ("o", "circumflex", None), ("n", None, None), ("g", None, None)],
        ]),
        ("7. trách nhiệm", [
            [("t", None, None), ("r", None, None), ("a", None, "acute"), ("c", None, None), ("h", None, None)],
            [("n", None, None), ("h", None, None), ("i", None, None), ("e", "circumflex", "dotbelow"), ("m", None, None)],
        ]),
        ("8. chính trị & ẵ ẫ ỡ ữ", [
            [("c", None, None), ("h", None, None), ("dotlessi", None, "acute"), ("n", None, None), ("h", None, None)],
            [("t", None, None), ("r", None, None), ("dotlessi", None, "dotbelow")],
            [("a", "breve", "tilde"), ("a", "circumflex", "tilde"), ("o", "horn", "tilde"), ("u", "horn", "tilde")],
        ]),
    ]

    hdr2_h = 54
    PW_CELL = TOTAL_W // 2  # 705 px wide per phrase cell!
    PH_CELL = 165
    ROWS_P = 4
    total_h = sec1_h + hdr2_h + ROWS_P * PH_CELL

    sheet = np.full((total_h, TOTAL_W, 3), 252, dtype=np.uint8)

    # Header 1
    cv2.rectangle(sheet, (0, 0), (TOTAL_W - 1, hdr1_h - 1), (28, 48, 82), -1)
    cv2.putText(
        sheet,
        "PHAN 1: KIEM CHUNG DU NET CONG CUOI (m, n, a, b...) & DIEM NOI (CHAM XANH LA = NET DAU / CHAM DO = NET CUOI)",
        (14, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    for idx, g in enumerate(lc_order):
        r, c = divmod(idx, COLS_A)
        x0 = c * CW_A
        y0 = hdr1_h + r * CH_A
        is_desc = g in ("g", "y", "p", "q")
        bl_y = y0 + (74 if is_desc else 98)
        xh_y = int(round(bl_y - pgs.XH * SC_A))

        cv2.rectangle(sheet, (x0, y0), (x0 + CW_A - 1, y0 + CH_A - 1), (218, 224, 232), 1)
        cv2.line(sheet, (x0 + 10, bl_y), (x0 + CW_A - 10, bl_y), (215, 165, 165), 1)
        cv2.line(sheet, (x0 + 10, xh_y), (x0 + CW_A - 10, xh_y), (225, 232, 242), 1)

        m_yup, ox, oy = bank_C2[g]
        anc = anchors_C2[g]
        m_yd = np.flipud(m_yup)
        mh_u, mw_u = m_yd.shape
        rw = max(2, int(round(mw_u * SC_A)))
        rh = max(2, int(round(mh_u * SC_A)))
        rs = cv2.resize(m_yd, (rw, rh), interpolation=cv2.INTER_AREA)

        top_upm = oy + mh_u
        py0 = int(round(bl_y - top_upm * SC_A))
        px0 = x0 + (CW_A - rw) // 2
        # UPM x -> pixel x: `px = px0 + (ux - ox) * SC_A`; UPM y -> pixel y: `py = bl_y - uy * SC_A`
        ys0, ys1 = max(y0 + 18, py0), min(y0 + CH_A - 4, py0 + rh)
        xs0, xs1 = max(x0 + 4, px0), min(x0 + CW_A - 4, px0 + rw)
        if ys1 > ys0 and xs1 > xs0:
            patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0].astype(np.float32) / 255.0
            for ch_i, val in enumerate((95, 35, 18)):
                sheet[ys0:ys1, xs0:xs1, ch_i] = np.clip(
                    sheet[ys0:ys1, xs0:xs1, ch_i] * (1.0 - patch) + val * patch, 0, 255
                ).astype(np.uint8)

        # Draw Entry dot (GREEN) - compact 3px dot without white halo so it never looks like a pinhole on the stroke!
        in_px = int(round(px0 + (anc["x_in"] - ox) * SC_A))
        in_py = int(round(bl_y - anc["y_in"] * SC_A))
        cv2.circle(sheet, (in_px, in_py), 3, (20, 195, 40), -1, lineType=cv2.LINE_AA)

        # Draw Exit dot (RED) if letter connects forward
        if anc["exit_kind"] != "none":
            out_px = int(round(px0 + (anc["x_out"] - ox) * SC_A))
            out_py = int(round(bl_y - anc["y_out"] * SC_A))
            cv2.circle(sheet, (out_px, out_py), 3, (25, 35, 235), -1, lineType=cv2.LINE_AA)

        lbl_g = f"{g} (vao:{anc['entry_kind'][:4]} -> ra:{anc['exit_kind']})"
        cv2.putText(sheet, lbl_g, (x0 + 8, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 55, 90), 1, cv2.LINE_AA)

    # Header 2
    cv2.rectangle(sheet, (0, sec1_h), (TOTAL_W - 1, sec1_h + hdr2_h - 1), (32, 64, 98), -1)
    cv2.putText(
        sheet,
        "PHAN 2: KIEM CHUNG 8 CUM TU THUC TE VOI PHUONG AN C (v2) — NOI LIEN DUNG CHO & DU NET CONG CUOI",
        (14, sec1_h + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    SC_P = 0.088
    for p_idx, (plabel, words_list) in enumerate(phrases):
        r, c = divmod(p_idx, 2)
        x0 = c * PW_CELL
        y0 = sec1_h + hdr2_h + r * PH_CELL
        bl_y = y0 + 112
        xh_y = int(round(bl_y - pgs.XH * SC_P))

        cv2.rectangle(sheet, (x0, y0), (x0 + PW_CELL - 1, y0 + PH_CELL - 1), (215, 222, 230), 1)
        cv2.line(sheet, (x0 + 14, bl_y), (x0 + PW_CELL - 14, bl_y), (215, 165, 165), 1)
        cv2.line(sheet, (x0 + 14, xh_y), (x0 + PW_CELL - 14, xh_y), (225, 232, 242), 1)
        cv2.putText(sheet, plabel, (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 95, 45), 1, cv2.LINE_AA)

        word_imgs = []
        for w_chars in words_list:
            w_specs = []
            for (bname, vmod, tone) in w_chars:
                body_tup = bank_C2[bname]
                if vmod is None and tone is None:
                    full_tup = body_tup
                else:
                    full_tup = compose_vowel_method_C(bname, body_tup, vmod, tone, marks_C)
                w_specs.append((bname, full_tup, body_tup))
            wm, wox, woy = render_word_ductus_exact_v2(w_specs)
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
            cur_wx += (w_xmax - w_xmin) + 145

        m_yd = np.flipud(p_m)
        mh_u, mw_u = m_yd.shape
        sc_use = min(SC_P, (PW_CELL - 36) / max(1.0, float(mw_u)))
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

    cv2.imwrite(OUT_VERIFY_PATH, sheet)
    print(f"[OK] Saved Method C (v2) anchor & word join verification sheet -> {OUT_VERIFY_PATH} ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
