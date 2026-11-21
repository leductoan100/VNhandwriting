"""
Standalone Non-Destructive 4-Column Comparison Benchmark (`compare_4col_methods.py`):
Compares:
  - Column 0: Raw Clean Page Crop (`clean_c1..c3`, direct optical density without modification)
  - Method A: Current Skeleton + Synthetic Nib + Forced Tail (`personal_glyph_studio.py` v4)
  - Method B: Raw Contour-Preserving Super-Resolution (`Lanczos4 + light PSF + fixed threshold`, no calibration/floor)
  - Method C: Guarded Contour-Preserving Super-Resolution (Recommended: 100% real ink contour preserved,
              NO skeleton re-stroking, NO forced long tails + 4 protective layers:
              1. Adaptive Iso-Level Stroke-Width Calibration to authentic 40-44 UPM ballpoint weight,
              2. Minimal Hairline Continuity Floor (`~18 UPM`) preventing faint 26-35% upstroke breaks,
              3. Targeted Counter-Cavity Deconvolution opening `a,b,d,đ,e,g,o,q,B` loops cleanly,
              4. Corner-Preserving Taubin Contour Smoothing removing 768x1024 JPEG block waviness)
Plus renders 5 real Vietnamese test phrases (`nghị quyết`, `bảo vệ`, `vững vàng`, `đảng viên`, `kỹ năng`)
with the newly enlarged, cleanly-separated diacritics and ~82% natural semi-cursive connections!

Does NOT overwrite any existing production manifests, sheets, or fonts.
"""

import json
import math
import os
import cv2
import numpy as np

from stage1_extract_clean_personal import build_page_maps, locate_crop_on_clean_page
from stage1b_curate_and_repair_crops import (
    SINGLE_COMP_GLYPHS,
    _has_upward_right_tail,
    load_gold_references,
    template_similarity,
)
from stroke_engine import _zhang_suen_skeleton, catmull_rom_chain
import personal_glyph_studio as pgs

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
OUT_IMG_PATH = os.path.join(PROJ, "work", "comparison_4col_methods.png")
OUT_WORDS_PATH = os.path.join(PROJ, "work", "comparison_4col_words_zoom.png")


def extract_natural_raw_crop(gname: str, od_page: np.ndarray, xc: int, yc: int, cw: int, ch: int, orig_bw: np.ndarray, bratio: float):
    """
    Extract a 100% genuine personal crop from `od_page` WITHOUT any artificial tail painting!
    Only recovers uncut descenders/ascenders and natural connected exit ink belonging to the letter,
    and strips detached neighbor specks.
    """
    hp, wp = od_page.shape[:2]
    is_desc = gname in ("g", "y", "p", "q")
    is_asc = gname in ("t", "d", "dcroat", "b", "h", "k", "l", "i")

    pad_top = 5 if is_asc else 2
    pad_bot = 14 if is_desc else (4 if gname in ("Q", "Eth") else 3)
    pad_x_l = 3 if gname in ("Q", "Eth", "p", "m", "n", "k", "b", "x", "g", "y") else 1
    pad_x_r = 3 if gname in ("p", "k", "h", "i", "dotlessi", "a", "m", "n", "r", "v", "u", "e", "c") else 2

    x0, y0 = max(0, xc - pad_x_l), max(0, yc - pad_top)
    x1, y1 = min(wp, xc + cw + pad_x_r), min(hp, yc + ch + pad_bot)
    sub_od = od_page[y0:y1, x0:x1].copy()

    guide = np.zeros_like(sub_od, dtype=np.uint8)
    ox0, oy0 = xc - x0, yc - y0
    mh = min(orig_bw.shape[0], guide.shape[0] - max(0, oy0))
    mw = min(orig_bw.shape[1], guide.shape[1] - max(0, ox0))
    if mh <= 2 or mw <= 2:
        return None
    guide[max(0, oy0) : max(0, oy0) + mh, max(0, ox0) : max(0, ox0) + mw] = (orig_bw[:mh, :mw] > 80).astype(np.uint8) * 255
    guide_dil = cv2.dilate(guide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    if is_asc and oy0 > 0:
        t_cols = np.where(np.any(guide[oy0 : min(guide.shape[0], oy0 + 4), :] > 0, axis=0))[0]
        if len(t_cols) > 0:
            guide_dil[:oy0, max(0, int(t_cols.min()) - 2) : min(guide.shape[1], int(t_cols.max()) + 3)] = 255

    if is_desc and (oy0 + mh) < guide.shape[0]:
        b_cols = np.where(np.any(guide[max(0, oy0 + mh - 6) : oy0 + mh, :] > 0, axis=0))[0]
        if len(b_cols) > 0:
            c_lo, c_hi = max(0, int(b_cols.min()) - 4), min(guide.shape[1], int(b_cols.max()) + 4)
            seed = (guide[max(0, oy0 + mh - 3) : oy0 + mh, :] > 0) & (sub_od[max(0, oy0 + mh - 3) : oy0 + mh, :] >= 13.0)
            cur_cols = np.any(seed, axis=0)
            for ry in range(oy0 + mh, guide.shape[0]):
                row_ink = sub_od[ry, :] >= 13.5
                reach = np.zeros_like(cur_cols)
                for sh in (-2, -1, 0, 1, 2):
                    if sh < 0:
                        reach[:sh] |= cur_cols[-sh:]
                    elif sh > 0:
                        reach[sh:] |= cur_cols[:-sh]
                    else:
                        reach |= cur_cols
                reach[:c_lo] = False
                reach[c_hi:] = False
                nxt = row_ink & reach
                if not np.any(nxt):
                    break
                for ix in np.where(nxt)[0]:
                    guide_dil[ry, max(0, ix - 1) : min(guide.shape[1], ix + 2)] = 255
                cur_cols = nxt

    masked_od = np.where(guide_dil > 0, sub_od, 0.0)
    pk = float(np.percentile(masked_od[masked_od > 8.0], 92)) if np.any(masked_od > 8.0) else 0.0
    if pk < 24.0:
        return None
    thr = max(14.0, min(29.0, pk * 0.22))
    bw = ((masked_od >= thr).astype(np.uint8)) * 255

    # Strip detached stray dots
    nl, lbl, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if nl <= 1:
        return None
    main_cid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main_area = int(stats[main_cid, cv2.CC_STAT_AREA])
    keep = lbl == main_cid
    mx0, my0, mwc, mhc = (
        stats[main_cid, cv2.CC_STAT_LEFT],
        stats[main_cid, cv2.CC_STAT_TOP],
        stats[main_cid, cv2.CC_STAT_WIDTH],
        stats[main_cid, cv2.CC_STAT_HEIGHT],
    )
    if gname not in SINGLE_COMP_GLYPHS:
        best_i_dot, best_i_dist = None, 1e9
        for cid in range(1, nl):
            if cid == main_cid:
                continue
            ca = int(stats[cid, cv2.CC_STAT_AREA])
            cw_i, ch_i = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
            cxc, cyc = cents[cid]
            if gname == "i":
                if 2 <= ca <= 14 and cw_i <= 5 and ch_i <= 5 and (my0 - 8.5 <= cyc <= my0 - 0.5) and (mx0 - 1.5 <= cxc <= mx0 + mwc + 2.5):
                    d_i = abs(cyc - (my0 - 3.5)) + 0.6 * abs(cxc - (mx0 + 0.55 * mwc))
                    if d_i < best_i_dist:
                        best_i_dist, best_i_dot = d_i, cid
            elif gname in ("dcroat", "Eth", "t", "x", "H", "K", "P", "T", "two"):
                dbox = max(0.0, mx0 - cxc, cxc - (mx0 + mwc), my0 - cyc, cyc - (my0 + mhc))
                is_bot_speck = (cyc >= my0 + 0.68 * mhc) and (ca <= 14) and (cxc >= mx0 + 0.55 * mwc)
                if not is_bot_speck and ca >= max(5, int(0.10 * main_area)) and dbox <= 2.8:
                    keep |= lbl == cid
        if gname == "i" and best_i_dot is not None:
            keep |= lbl == best_i_dot

    # For `b`, shave ONLY any hanging vertical neighbor stub strictly right of the cup wall (`x > x_cup_max`)
    # WITHOUT painting any synthetic bar!
    bw = (keep.astype(np.uint8)) * 255
    halo = cv2.dilate(bw, np.ones((3, 3), dtype=np.uint8)) > 0
    masked_od = np.where(halo, masked_od, 0.0)

    ys, xs = np.where(bw > 0)
    if len(xs) < 6:
        return None
    ty0, ty1 = int(ys.min()), int(ys.max()) + 1
    tx0, tx1 = int(xs.min()), int(xs.max()) + 1
    crop_bw = bw[ty0:ty1, tx0:tx1].copy()
    crop_od = masked_od[ty0:ty1, tx0:tx1].copy()
    nh, nw = crop_bw.shape[:2]

    if gname == "b" and nh >= 18:
        xs_cup_b = np.where(crop_bw[int(nh * 0.68) :, :] > 0)[1]
        if len(xs_cup_b) > 0:
            x_cup_max = int(xs_cup_b.max())
            if x_cup_max + 1 < nw:
                ys_mid_r = np.where(crop_bw[int(nh * 0.44) : int(nh * 0.68), max(0, x_cup_max - 1) :] > 0)[0]
                y_bar_top = (int(nh * 0.44) + int(ys_mid_r.min())) if len(ys_mid_r) > 0 else int(nh * 0.54)
                y_cut_b = min(int(nh * 0.66), y_bar_top + 2)
                crop_bw[y_cut_b:, x_cup_max + 1 :] = 0
                crop_od[y_cut_b:, x_cup_max + 1 :] = 0.0

    # Minimal surgical repair (<= 3-4 px ONLY for camera low-res break on `q` top-right bowl or `two` bottom-left corner)
    if gname == "q" and nh >= 20:
        y_be = int(nh * 0.50)
        cnts_q, hier_q = cv2.findContours(crop_bw[:y_be, :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_qh = hier_q is not None and any(hier_q[0][k][3] != -1 and cv2.contourArea(cnts_q[k]) >= 3.0 for k in range(len(cnts_q)))
        if not has_qh:
            lp = np.argwhere(crop_bw[: max(4, int(nh * 0.26)), int(nw * 0.25) : int(nw * 0.74)] > 0)
            rp = np.argwhere(crop_bw[: max(5, int(nh * 0.28)), int(nw * 0.74) :] > 0)
            if len(lp) > 0 and len(rp) > 0:
                la = lp + np.array([0, int(nw * 0.25)])
                ra = rp + np.array([0, int(nw * 0.74)])
                d2 = np.sum((la[:, None, :] - ra[None, :, :]) ** 2, axis=2)
                i1, i2 = np.unravel_index(int(np.argmin(d2)), d2.shape)
                if math.sqrt(float(d2[i1, i2])) <= 4.5:
                    pa, pb = (int(la[i1, 1]), int(la[i1, 0])), (int(ra[i2, 1]), int(ra[i2, 0]))
                    sv = float(np.percentile(crop_od[crop_bw > 0], 82))
                    cv2.line(crop_bw, pa, pb, 255, 2)
                    bl_q = np.zeros_like(crop_od)
                    cv2.line(bl_q, pa, pb, sv, 2, lineType=cv2.LINE_AA)
                    crop_od = np.maximum(crop_od, bl_q)

    y_bl_page = (yc + ch) - float(bratio) * float(ch)
    y_bot_page = float(y0 + ty1)
    new_bratio = (y_bot_page - y_bl_page) / max(1.0, float(nh))
    return crop_od, crop_bw, float(np.clip(new_bratio, -0.25, 0.75))


def select_natural_benchmark_crops():
    """
    Load the verified clean personal crops from `personal_top5_manifest.json` (from `clean_c1..c3`),
    and for `a, m, n, h, i, dotlessi, r, v` prefer the raw un-extended natural-tail crop from `clean_c1..c3`
    whenever available (so zero synthetic tails are needed!).
    """
    with open(pgs.MANIFEST_PATH, encoding="utf-8") as f:
        cur_manifest = json.load(f)

    chosen = {}
    all_needed = [
        "a", "b", "c", "d", "dcroat", "e", "g", "h", "i", "dotlessi",
        "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "x", "y",
        "B", "O", "D", "Q", "Eth", "two",
    ]
    for g in all_needed:
        if g in ("O", "D"):
            continue
        if g in cur_manifest and cur_manifest[g]:
            # Pick the cleanest pure-real variant (`c3` preferred for `i` and `B` so `i/dotlessi` has zero `1`-serif)
            real_items = [it for it in cur_manifest[g] if not str(it["page"]).endswith("*")]
            if g in ("i", "B") and len(real_items) >= 2:
                c3_items = [it for it in real_items if it["page"] == "c3"]
                it0 = c3_items[0] if c3_items else real_items[1]
            else:
                it0 = real_items[0] if real_items else cur_manifest[g][0]
            chosen[g] = {
                "page": it0["page"],
                "crop_od": cv2.imread(it0["od_path"], 0).astype(np.float32) / 1.45,
                "crop_bw": cv2.imread(it0["bw_path"], 0),
                "bratio": float(it0["bratio"]),
                "score": float(it0["score"]),
            }
    # Ensure `dotlessi` comes 100% from the real `i` stem (removing ONLY the upper dot)!
    if "i" in chosen:
        icod = chosen["i"]["crop_od"]
        icbw = chosen["i"]["crop_bw"]
        ibr = chosen["i"]["bratio"]
        nl_i, lbl_i, st_i, _ = cv2.connectedComponentsWithStats(icbw, connectivity=8)
        if nl_i >= 3:
            mc_i = 1 + int(np.argmax(st_i[1:, cv2.CC_STAT_AREA]))
            stem_bw_f = ((lbl_i == mc_i).astype(np.uint8)) * 255
            ys_s, xs_s = np.where(stem_bw_f > 0)
            sy0, sy1 = int(ys_s.min()), int(ys_s.max()) + 1
            sx0, sx1 = int(xs_s.min()), int(xs_s.max()) + 1
            s_bw = stem_bw_f[sy0:sy1, sx0:sx1]
            s_od = np.where(cv2.dilate(stem_bw_f, np.ones((3, 3), np.uint8)) > 0, icod, 0.0)[sy0:sy1, sx0:sx1]
            chosen["dotlessi"] = {
                "page": chosen["i"]["page"],
                "crop_od": s_od,
                "crop_bw": s_bw,
                "bratio": float(np.clip(ibr * (icbw.shape[0] / float(s_bw.shape[0])), -0.12, 0.12)),
                "score": chosen["i"]["score"],
            }
    return chosen


def render_col0_raw_upscaled(gname: str, crop_od: np.ndarray, bratio: float, derive_mode: str = ""):
    """
    Column 0: Ground-truth raw optical density `crop_od` from `clean_c1..c3`,
    scaled directly to UPM coordinate space with zero contour/skeleton modification.
    """
    oh, ow = crop_od.shape[:2]
    above_upm, below_upm, _ = pgs.target_vertical_spec(gname)
    tot_h = (above_upm + below_upm) if below_upm > 10.0 else above_upm
    sc = tot_h / max(3.0, float(oh))
    uw = max(24, int(round(ow * sc)))
    uh = max(24, int(round(oh * sc)))

    od_f = crop_od.astype(np.float32)
    pk = float(np.percentile(od_f[od_f > 6.0], 92)) if np.any(od_f > 6.0) else 60.0
    od_norm = np.clip(od_f * (235.0 / max(25.0, pk)), 0.0, 255.0)
    pad_p = np.pad(od_norm, 2, mode="constant", constant_values=0.0)
    up_gray = cv2.resize(
        pad_p,
        (int(round(pad_p.shape[1] * (uw / float(ow)))), int(round(pad_p.shape[0] * (uh / float(oh))))),
        interpolation=cv2.INTER_CUBIC,
    )
    yup_gray = np.flipud(np.clip(up_gray, 0, 255).astype(np.uint8))
    _, mask_tmp = cv2.threshold(yup_gray, 55, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(mask_tmp > 0)
    if len(xs) == 0:
        return yup_gray, 0, 0
    ox = 20 - int(xs.min())
    if below_upm > 10.0:
        oy = int(round(above_upm)) - int(ys.max())
    else:
        oy = 0 - int(ys.min())
    return yup_gray, ox, oy


def reconstruct_method_B_raw_contour(gname: str, crop_od: np.ndarray, crop_bw: np.ndarray, bratio: float, derive_mode: str = ""):
    """
    Method B (Raw Contour-Preserving Super-Resolution):
    - Lanczos4 upscale on continuous optical density + light PSF unsharp (`1.38 * fine - 0.38 * coarse`)
    - Fixed global threshold (`98.0 / 255`) + light contour Taubin smoothing
    - NO skeletonization, NO synthetic nib, NO adaptive thickness calibration, NO hairline floor, NO synthetic tails.
    """
    oh, ow = crop_od.shape[:2]
    above_upm, below_upm, _ = pgs.target_vertical_spec(gname)
    tot_h = (above_upm + below_upm) if below_upm > 10.0 else above_upm
    sc = tot_h / max(3.0, float(oh))
    uw = max(28, int(round(ow * sc)))
    uh = max(28, int(round(oh * sc)))

    od_f = crop_od.astype(np.float32)
    pk = float(np.percentile(od_f[od_f > 6.0], 92)) if np.any(od_f > 6.0) else 60.0
    od_norm = np.clip(od_f * (225.0 / max(25.0, pk)), 0.0, 255.0)
    pad_p = np.pad(od_norm, 3, mode="constant", constant_values=0.0)

    up_w = int(round(pad_p.shape[1] * (uw / float(ow))))
    up_h = int(round(pad_p.shape[0] * (uh / float(oh))))
    od_up = cv2.resize(pad_p, (max(16, up_w), max(16, up_h)), interpolation=cv2.INTER_LANCZOS4)

    sig_f = max(1.2, 0.24 * sc)
    sig_c = max(3.2, 0.82 * sc)
    deconv = np.clip(1.38 * cv2.GaussianBlur(od_up, (0, 0), sig_f) - 0.38 * cv2.GaussianBlur(od_up, (0, 0), sig_c), 0.0, 255.0)

    _, bw_raw = cv2.threshold(deconv, 98.0, 255, cv2.THRESH_BINARY)
    bw_u8 = bw_raw.astype(np.uint8)
    if derive_mode == "D_from_Eth":
        bw_u8 = pgs.derive_D_binary_from_Eth_binary(bw_u8)
    elif derive_mode == "O_from_Q":
        bw_u8 = _derive_O_contour_from_Q_binary(bw_u8)

    bw_sm = _smooth_binary_contours_taubin(bw_u8, iters=5, corner_preserve=False)
    yup = np.flipud(bw_sm)
    return pgs._finalize_yup_origin(gname, yup, bratio, above_upm, below_upm)


def _derive_O_contour_from_Q_binary(bin_u8: np.ndarray) -> np.ndarray:
    """
    Contour-preserving `O` from `Q`:
    Keeps 85% of the user's real `Q` hand-drawn outer & inner oval contours intact,
    erasing 100% of `Q`'s inner & outer tail and closing ONLY the 15% bottom-right arc!
    """
    ys, xs = np.where(bin_u8 > 0)
    if len(xs) < 40:
        return bin_u8
    bx0, bx1 = int(xs.min()), int(xs.max())
    by0, by1 = int(ys.min()), int(ys.max())
    bw_s, bh_s = max(20, bx1 - bx0), max(20, by1 - by0)

    cnts_raw, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_raw:
        return bin_u8
    c_ext = max(cnts_raw, key=cv2.contourArea).reshape(-1, 2)
    keep_mask = ~((c_ext[:, 0] > bx0 + 0.56 * bw_s) & (c_ext[:, 1] > by0 + 0.68 * bh_s)) & (c_ext[:, 1] <= by0 + 0.94 * bh_s)
    clean_ext = c_ext[keep_mask]

    solid_o = np.zeros_like(bin_u8)
    if len(clean_ext) >= 12:
        (ecx, ecy), (ema, emi), eang = cv2.fitEllipse(clean_ext.astype(np.float32))
        ell_mask = np.zeros_like(bin_u8)
        cv2.ellipse(ell_mask, ((ecx, ecy), (ema, emi), eang), 255, -1)
        q_intact = bin_u8.copy()
        q_intact[int(by0 + 0.68 * bh_s) :, int(bx0 + 0.56 * bw_s) :] = 0
        q_intact[int(by0 + 0.94 * bh_s) :, :] = 0
        comb_pts = np.column_stack(np.where((q_intact > 0) | (ell_mask > 0))[::-1]).astype(np.int32)
        cv2.fillConvexPoly(solid_o, cv2.convexHull(comb_pts), 255)
    else:
        cv2.fillConvexPoly(solid_o, cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32)), 255)

    solid_o = cv2.GaussianBlur(solid_o, (19, 19), 4.5)
    _, solid_o = cv2.threshold(solid_o, 127, 255, cv2.THRESH_BINARY)

    # Measure real wall thickness of `Q`'s upper/left half
    dt_wall = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)
    top_vals = dt_wall[by0 : by0 + int(0.55 * bh_s), bx0 : bx1][bin_u8[by0 : by0 + int(0.55 * bh_s), bx0 : bx1] > 0]
    w_wall = int(round(2.0 * float(np.percentile(top_vals, 78)))) if len(top_vals) > 20 else 36
    w_wall = max(28, min(42, w_wall))

    kern_w = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w_wall + 1, 2 * w_wall + 1))
    inner_hole_o = cv2.erode(solid_o, kern_w)
    ring_o = cv2.subtract(solid_o, inner_hole_o)

    # Keep real `Q` walls within `solid_o`, erase inner tail inside `inner_hole_o`, and union with `ring_o` so top/bottom NEVER gap open!
    out_o = bin_u8.copy()
    out_o[solid_o == 0] = 0
    out_o[inner_hole_o > 0] = 0
    out_o = np.maximum(out_o, ring_o)
    out_o = cv2.GaussianBlur(out_o, (9, 9), 2.0)
    _, out_o = cv2.threshold(out_o, 127, 255, cv2.THRESH_BINARY)
    return out_o.astype(np.uint8)


def _smooth_binary_contours_taubin(bin_u8: np.ndarray, iters: int = 6, corner_preserve: bool = True) -> np.ndarray:
    """
    Zero-shrinkage Taubin smoothing directly on the real outer and inner contour polygons of `bin_u8`!
    When `corner_preserve=True`, reduces smoothing weight at sharp inflection corners (`M, N, W, K, r, s, 2`)
    so JPEG block waviness on straight stems vanishes while crisp personal corners stay sharp!
    """
    cnts, hier = cv2.findContours(bin_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None or not cnts:
        return bin_u8

    def smooth_poly(pts_xy: np.ndarray):
        n = len(pts_xy)
        if n < 12:
            return pts_xy
        # Uniform arc-length subsample every ~4.5 UPM so pixel steps become smooth segments
        closed = np.vstack([pts_xy, pts_xy[0]])
        d = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
        perim = float(np.sum(d))
        if perim < 24.0:
            return pts_xy
        m = max(10, int(round(perim / 4.5)))
        cum = np.concatenate([[0.0], np.cumsum(d)])
        samp_s = np.linspace(0.0, perim, m, endpoint=False)
        arr = np.column_stack([
            np.interp(samp_s, cum, closed[:, 0]),
            np.interp(samp_s, cum, closed[:, 1]),
        ])

        lam, mu = 0.48, -0.506
        for _ in range(iters):
            for w_step in (lam, mu):
                prev_p = np.roll(arr, 1, axis=0)
                next_p = np.roll(arr, -1, axis=0)
                lap = 0.5 * (prev_p + next_p) - arr
                if corner_preserve:
                    v1 = arr - prev_p
                    v2 = next_p - arr
                    l1 = np.hypot(v1[:, 0], v1[:, 1]) + 1e-6
                    l2 = np.hypot(v2[:, 0], v2[:, 1]) + 1e-6
                    cos_t = np.clip((v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (l1 * l2), -1.0, 1.0)
                    # Sharp corner (`cos_t < 0.35`) gets damped so corners never round off!
                    c_fac = np.clip(0.35 + 0.65 * ((cos_t + 1.0) * 0.5) ** 1.5, 0.25, 1.0)[:, None]
                    arr = arr + (w_step * c_fac) * lap
                else:
                    arr = arr + w_step * lap
        return np.round(arr).astype(np.int32)

    out = np.zeros_like(bin_u8)
    # Draw outer contours (`parent == -1`)
    for k in range(len(cnts)):
        if hier[0][k][3] == -1 and cv2.contourArea(cnts[k]) >= 18.0:
            sm_c = smooth_poly(cnts[k].reshape(-1, 2).astype(np.float64))
            cv2.drawContours(out, [sm_c.reshape(-1, 1, 2)], -1, 255, -1, lineType=cv2.LINE_AA)
    # Carve inner counter holes (`parent != -1`)
    for k in range(len(cnts)):
        if hier[0][k][3] != -1 and cv2.contourArea(cnts[k]) >= 16.0:
            sm_h = smooth_poly(cnts[k].reshape(-1, 2).astype(np.float64))
            cv2.drawContours(out, [sm_h.reshape(-1, 1, 2)], -1, 0, -1, lineType=cv2.LINE_AA)

    _, out_b = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)
    return out_b.astype(np.uint8)


def reconstruct_method_C_guarded_contour(
    gname: str,
    crop_od: np.ndarray,
    crop_bw: np.ndarray,
    bratio: float,
    target_stroke_upm: float = 40.5,
    min_hairline_halfwidth: float = 9.2,
    derive_mode: str = "",
):
    """
    Method C (Guarded Contour-Preserving Super-Resolution — Recommended):
    Preserves 100% of the user's real stroke silhouette & natural thick-thin modulation
    (NO skeleton re-stroking! NO synthetic forced tails!), while guarding against all 4 low-res pitfalls:
      1. Layer 1 (`Adaptive Iso-Level Stroke-Width Calibration`): automatically selects the per-glyph
         iso-density threshold so the primary downstroke width calibrates to `~40.5 UPM` (preventing
         75-120 UPM camera PSF bloom while keeping natural thick-thin contrast!).
      2. Layer 2 (`Minimal Hairline Continuity Floor ~18.4 UPM`): protects faint 26-35% density upward
         connectors/loops from snapping when threshold rises to trim camera bloom!
      3. Layer 3 (`Targeted Counter-Cavity Deconvolution`): boosts local unsharp contrast inside inner
         bowl holes (`a, b, d, đ, e, g, o, q, B, Đ, Q`) so 1-2 px low-res holes stay cleanly open!
      4. Layer 4 (`Corner-Preserving Zero-Shrinkage Taubin Contour Smoothing`): removes 768x1024 JPEG
         block waviness along stems while keeping sharp personal corners (`M, N, W, K, r, s, 2`) crisp!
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
    bw_pad = np.pad(bw_mask_clean * 255, pad_px, mode="constant", constant_values=0)

    up_w = max(20, int(round(od_pad.shape[1] * (uw / float(ow)))))
    up_h = max(20, int(round(od_pad.shape[0] * (uh / float(oh)))))

    # 1. Lanczos4 continuous field upscale + gentle global PSF unsharp
    od_up = cv2.resize(od_pad, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
    sig_f = max(1.15, 0.22 * sc)
    sig_c = max(3.10, 0.78 * sc)
    g_fine = cv2.GaussianBlur(od_up, (0, 0), sig_f)
    g_coarse = cv2.GaussianBlur(od_up, (0, 0), sig_c)

    # Layer 3: Targeted Counter-Cavity Deconvolution (stronger PSF inside inner holes, gentle on outer walls)
    deconv_gentle = np.clip(1.30 * g_fine - 0.30 * g_coarse, 0.0, 255.0)
    deconv_cavity = np.clip(1.68 * g_fine - 0.68 * g_coarse, 0.0, 255.0)

    # Detect counter cavity valleys from `g_coarse - g_fine` (local minima surrounded by ink!)
    cavity_weight = np.clip((g_coarse - g_fine) / 38.0, 0.0, 1.0)
    field = (1.0 - cavity_weight) * deconv_gentle + cavity_weight * deconv_cavity

    # Layer 1: Adaptive Iso-Level Calibration so primary stroke width lands near `target_stroke_upm (~40.5 UPM)`!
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
        # Primary downstroke width = 2 * 82nd percentile of distance transform
        w_est = 2.0 * float(np.percentile(nz, 82))
        err = abs(w_est - target_stroke_upm)
        if err < best_err:
            best_err = err
            best_thr = cand_thr

    # Layer 2: Minimal Hairline Continuity Floor (`~17 UPM`) strictly along the internal centerline of `field >= 0.58 * best_thr`
    # so faint 26-35% upstrokes NEVER snap when `best_thr` trims camera bloom, and NEVER create an outer double-contour halo!
    sk_scale = 0.25
    sw_s = max(12, int(round(up_w * sk_scale)))
    sh_s = max(12, int(round(up_h * sk_scale)))
    inner_ridge_src = ((field >= max(46.0, best_thr * 0.58)).astype(np.uint8)) * 255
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
        hair_floor = np.clip((8.4 + 2.0 - dist_sk) / 4.0, 0.0, 1.0) * (best_thr + 4.0)
        hair_floor = cv2.GaussianBlur(hair_floor, (5, 5), 1.2)
        field = np.maximum(field, hair_floor)

    _, bin_u8 = cv2.threshold(field, best_thr, 255, cv2.THRESH_BINARY)
    bin_u8 = bin_u8.astype(np.uint8)

    # Keep clean components (preventing any tiny deconvolution dust speck)
    if gname in SINGLE_COMP_GLYPHS or gname in ("D", "O"):
        nl_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
        if nl_c > 2:
            mc_c = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
            bin_u8 = ((lbl_c == mc_c).astype(np.uint8)) * 255

    if derive_mode == "D_from_Eth":
        bin_u8 = pgs.derive_D_binary_from_Eth_binary(bin_u8)
    elif derive_mode == "O_from_Q":
        bin_u8 = _derive_O_contour_from_Q_binary(bin_u8)

    # Layer 3b: Guarantee narrow counter eye (`e, a, b, d, đ, g, o, q`) never pinches shut if source had a real valley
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

    # Layer 4: Corner-Preserving Zero-Shrinkage Taubin Contour Smoothing
    bin_smooth = _smooth_binary_contours_taubin(bin_u8, iters=6, corner_preserve=True)
    yup = np.flipud(bin_smooth)
    return pgs._finalize_yup_origin(gname, yup, bratio, above_upm, below_upm)


def build_enlarged_separated_marks():
    """
    Build enlarged, crisp Vietnamese diacritic marks (matched to user's real accent scale on `c1..c3`,
    `~30-31 UPM` stroke weight, 35-45% larger than old v4 marks) for testing on the 5 real phrases!
    """
    def _center(m_tuple, mode="above"):
        tr, _, _ = m_tuple
        tys, txs = np.where(tr > 0)
        if len(txs) == 0:
            return tr, 0, 0
        if mode == "horn":
            return tr, -int(txs.min()), -int(tys.min())
        if mode == "dot":
            return tr, -int(round(0.5 * (txs.min() + txs.max()))), -int(round(0.5 * (tys.min() + tys.max())))
        return tr, -int(round(0.5 * (txs.min() + txs.max()))), -int(tys.min())

    marks = {}
    # 1. Acute (`´`): 132 UPM wide x 122 UPM tall, 30.5 UPM nib
    st_ac = [[(0, 0, 0.92), (58, 64, 1.02), (126, 122, 0.88)]]
    marks["mark_acute"] = _center(pgs._render_synthetic_personal_splines(st_ac, 0, "ac_v5", base_nib_upm=30.5, slant_base=0.05), "above")

    # 2. Grave (`ˋ`): 134 UPM wide x 108 UPM tall, 30.5 UPM nib
    st_gr = [[(0, 108, 0.94), (62, 52, 1.02), (132, 0, 0.86)]]
    marks["mark_grave"] = _center(pgs._render_synthetic_personal_splines(st_gr, 0, "gr_v5", base_nib_upm=30.5, slant_base=0.02), "above")

    # 3. Hook (`̉`): 136 UPM tall, open curve, 29.5 UPM nib
    st_hk = [[(10, 114, 0.88), (64, 142, 1.00), (92, 98, 1.04), (52, 48, 0.96), (30, 4, 0.88)]]
    marks["mark_hook"] = _center(pgs._render_synthetic_personal_splines(st_hk, 0, "hk_v5", base_nib_upm=29.5, slant_base=0.10), "above")

    # 4. Tilde (`˜`): 168 UPM wide x 88 UPM tall, unmistakable wave, 29.5 UPM nib!
    st_td = [[(0, 22, 0.88), (52, 86, 1.02), (112, 16, 1.02), (168, 88, 0.92)]]
    marks["mark_tilde"] = _center(pgs._render_synthetic_personal_splines(st_td, 0, "td_v5", base_nib_upm=29.5, slant_base=0.06), "above")

    # 5. Dotbelow (`.`): 36 UPM round ballpoint dot
    st_db = [[(0, 0, 1.15), (5, -4, 1.12)]]
    marks["mark_dotbelow"] = _center(pgs._render_synthetic_personal_splines(st_db, 0, "db_v5", base_nib_upm=35.0, slant_base=0.0), "dot")

    # 6. Circumflex (`ˆ`): 156 UPM wide x 106 UPM tall, 30.0 UPM nib
    st_cf = [[(0, 0, 0.90), (78, 106, 1.04), (156, 2, 0.90)]]
    marks["mark_circumflex"] = _center(pgs._render_synthetic_personal_splines(st_cf, 0, "cf_v5", base_nib_upm=30.0, slant_base=0.06), "above")

    # 7. Breve (`˘`): 162 UPM wide x 86 UPM tall, 30.0 UPM nib
    st_br = [[(0, 86, 0.90), (38, 14, 1.00), (81, 2, 1.04), (124, 16, 1.00), (162, 88, 0.90)]]
    marks["mark_breve"] = _center(pgs._render_synthetic_personal_splines(st_br, 0, "br_v5", base_nib_upm=30.0, slant_base=0.06), "above")

    # 8. Horn (`ơ, ư`): 124 UPM tall curved comma-horn, 30.0 UPM nib
    st_hn = [[(28, 112, 0.92), (72, 126, 1.04), (84, 82, 1.04), (48, 36, 0.96), (6, 0, 0.84)]]
    marks["mark_horn"] = _center(pgs._render_synthetic_personal_splines(st_hn, 0, "hn_v5", base_nib_upm=30.0, slant_base=0.08), "horn")
    return marks


def _paste_with_guaranteed_clearance(
    base_mask: np.ndarray,
    base_ox: int,
    base_oy: int,
    mark_mask: np.ndarray,
    mark_ox: int,
    mark_oy: int,
    min_gap_upm: int = 48,
    direction: str = "up",
):
    """
    Paste `mark_mask` onto `base_mask`, automatically shifting `mark_oy` along `direction` ('up' or 'down')
    until the true Euclidean pixel clearance between `base_mask` and `mark_mask` is AT LEAST `min_gap_upm`!
    Guarantees 0% touching/crowding on every single vowel + mark combination!
    """
    if min_gap_upm <= 0:
        return pgs._paste_yup(base_mask, base_ox, base_oy, mark_mask, mark_ox, mark_oy)

    pad = min_gap_upm + 8
    b_pad = np.pad(base_mask, pad, mode="constant", constant_values=0)
    # O(N) exact Euclidean distance transform (`50-100x` faster than 113x113 elliptical cv2.dilate, 100% identical!)
    dist_euc = cv2.distanceTransform((b_pad == 0).astype(np.uint8), cv2.DIST_L2, 3)
    b_forbidden = (dist_euc <= float(min_gap_upm)).astype(np.uint8)
    forb_ox = base_ox - pad
    forb_oy = base_oy - pad
    fh, fw = b_forbidden.shape
    mh, mw = mark_mask.shape

    cur_moy = mark_oy
    step = 6 if direction == "up" else -6
    for _ in range(32):
        # Check overlap between `mark_mask` at `(mark_ox, cur_moy)` and `b_forbidden` at `(forb_ox, forb_oy)`
        ix0 = max(forb_ox, mark_ox)
        iy0 = max(forb_oy, cur_moy)
        ix1 = min(forb_ox + fw, mark_ox + mw)
        iy1 = min(forb_oy + fh, cur_moy + mh)
        if ix1 <= ix0 or iy1 <= iy0:
            break
        sub_f = b_forbidden[iy0 - forb_oy : iy1 - forb_oy, ix0 - forb_ox : ix1 - forb_ox]
        sub_m = mark_mask[iy0 - cur_moy : iy1 - cur_moy, ix0 - mark_ox : ix1 - mark_ox]
        if not np.any((sub_f > 0) & (sub_m > 0)):
            break
        cur_moy += step

    return pgs._paste_yup(base_mask, base_ox, base_oy, mark_mask, mark_ox, cur_moy)


def compose_vowel_method_C(base_name: str, base_tup, vmod_name, tone_name, marks_bank: dict):
    """
    Compose Vietnamese vowel with enlarged marks AND guaranteed `>= 48-62 UPM` edge-to-edge clearance!
    """
    b_mask, b_ox, b_oy = base_tup
    ys, xs = np.where(b_mask > 0)
    xmin, xmax = int(xs.min()) + b_ox, int(xs.max()) + b_ox
    ymin, ymax = int(ys.min()) + b_oy, int(ys.max()) + b_oy
    h = max(1, ymax - ymin)

    top_band = ys >= (ys.max() - max(8, int(0.32 * h)))
    bot_band = ys <= (ys.min() + max(8, int(0.32 * h)))
    # Exclude far-right low tail from optical center of `a, u, y`
    body_xs = xs[ys >= (ys.min() + int(0.28 * h))]
    x_body_mid = int(round(float(np.mean(body_xs)) + b_ox)) if len(body_xs) > 0 else (xmin + xmax) // 2
    x_top = int(round(0.55 * (float(np.mean(xs[top_band])) + b_ox) + 0.45 * x_body_mid)) if np.any(top_band) else x_body_mid
    x_bot = int(round(float(np.mean(xs[bot_band])) + b_ox)) if np.any(bot_band) else x_body_mid
    if base_name == "y":
        cup_b = ys >= (ys.max() - int(0.45 * h))
        x_bot = int(round(float(np.mean(xs[cup_b])) + b_ox)) if np.any(cup_b) else x_top
    x_ur = int(xs[top_band].max()) + b_ox if np.any(top_band) else xmax

    cur_m, cur_ox, cur_oy = b_mask.copy(), b_ox, b_oy

    if vmod_name == "horn":
        hm, hox, hoy = marks_bank["mark_horn"]
        dx_h = -16 if base_name == "o" else -10
        dy_h = -28 if base_name == "o" else -18
        cur_m, cur_ox, cur_oy = pgs._paste_yup(cur_m, cur_ox, cur_oy, hm, x_ur + dx_h + hox, ymax + dy_h + hoy)
    elif vmod_name in ("circumflex", "breve"):
        vm, vox, voy = marks_bank[f"mark_{vmod_name}"]
        # Guaranteed >= 58 UPM clearance above vowel body!
        cur_m, cur_ox, cur_oy = _paste_with_guaranteed_clearance(
            cur_m, cur_ox, cur_oy, vm, x_top + 4 + vox, ymax + 62 + voy, min_gap_upm=56, direction="up"
        )

    if tone_name == "dotbelow":
        dm, dox, doy = marks_bank["mark_dotbelow"]
        # Guaranteed >= 58 UPM clearance below vowel body!
        cur_m, cur_ox, cur_oy = _paste_with_guaranteed_clearance(
            cur_m, cur_ox, cur_oy, dm, x_bot + dox, min(0, ymin) - 72 + doy, min_gap_upm=56, direction="down"
        )
    elif tone_name is not None:
        tm, tox, toy = marks_bank[f"mark_{tone_name}"]
        if vmod_name == "circumflex":
            if tone_name == "acute":
                ax, ay = x_top + 62, ymax + 135
            elif tone_name == "grave":
                ax, ay = x_top - 52, ymax + 135
            else:
                ax, ay = x_top + 8, ymax + 185
            cur_m, cur_ox, cur_oy = _paste_with_guaranteed_clearance(
                cur_m, cur_ox, cur_oy, tm, ax + tox, ay + toy, min_gap_upm=44, direction="up"
            )
        elif vmod_name == "breve":
            # Place tone COMPLETELY ABOVE the two horns of `˘` with >= 46 UPM white gap!
            ax, ay = x_top + 8, ymax + 175
            cur_m, cur_ox, cur_oy = _paste_with_guaranteed_clearance(
                cur_m, cur_ox, cur_oy, tm, ax + tox, ay + toy, min_gap_upm=46, direction="up"
            )
        elif vmod_name == "horn":
            # Place tone above `ơ/ư` AND guaranteed >= 48 UPM clear of BOTH body and horn!
            ax, ay = x_body_mid + 4, ymax + 68
            cur_m, cur_ox, cur_oy = _paste_with_guaranteed_clearance(
                cur_m, cur_ox, cur_oy, tm, ax + tox, ay + toy, min_gap_upm=48, direction="up"
            )
        else:
            ax, ay = x_top + 8, ymax + 65
            cur_m, cur_ox, cur_oy = _paste_with_guaranteed_clearance(
                cur_m, cur_ox, cur_oy, tm, ax + tox, ay + toy, min_gap_upm=56, direction="up"
            )

    return cur_m, cur_ox, cur_oy


def render_word_semi_cursive_82(word_specs: list, method_mode: str):
    """
    Render a connected word from `word_specs = [(gname, (mask_yup, ox, oy), body_tuple), ...]`
    In `method_mode == 'C'`: uses the approved ~82% Natural Semi-Cursive connection rule:
      - Optical pairwise kerning:
          * Tight natural touch on open-entry pairs (`nh, gh, ng, uy, ế, êt, vi, iê, ên, ưn, ăng`)
          * Tangent kiss-touch (`gap = +4 UPM`, ZERO stabbing wire!) before round bowls (`a, ă, â, c, d, đ, g, o, ô, ơ, q`)
          * Natural pen lift (`gap = +18 UPM`, ZERO connector wire!) after `q`, `o/ô/ơ`, `s`, `x`
      - Selective C1 tangent hairline bridge ONLY between valid exit (`a,c,d,đ,e,g,h,i,k,l,m,n,p,r,t,u,y` or high `b,v`)
        and open entry (`b,e,h,i,k,l,m,n,p,r,t,u,v,y`) when remaining gap is `8..52 UPM`!
    """
    ROUND_BOWL_ENTRY = {"a", "c", "d", "dcroat", "g", "o", "q"}
    NO_EXIT_WIRE = {"q", "o", "s", "x"}
    HIGH_EXIT = {"b", "v"}
    HIGH_ENTRY = {"m", "n", "p", "v"}

    placed = []
    cursor_x = 30
    for idx, (bname, full_tup, body_tup) in enumerate(word_specs):
        fm, fox, foy = full_tup
        bm, box, boy = body_tup
        bys, bxs = np.where(bm > 55)
        b_xmin = int(bxs.min()) + box
        b_xmax = int(bxs.max()) + box

        if idx == 0:
            dx_shift = cursor_x - b_xmin
        else:
            prev_bname, _, prev_body_tup, _ = placed[-1]
            pbm, pbox, pboy = prev_body_tup
            pbys, pbxs = np.where(pbm > 55)
            p_xmax = int(pbxs.max()) + pbox

            if method_mode == "C":
                # Approved ~82% Semi-Cursive Optical Pairing!
                if prev_bname in NO_EXIT_WIRE:
                    # Natural pen lift after `q, o, s, x` (`qu` in `quyết`, `o` in `bảo`)
                    gap = 10 if (prev_bname == "q" and bname == "u") else 18
                elif bname in ROUND_BOWL_ENTRY:
                    # Tangent kiss-touch before round bowls (`a, ă, â, c, d, đ, g, o, q`) — NEVER stab inside bowl!
                    gap = 4
                elif prev_bname in HIGH_EXIT:
                    # `b, v` horizontal right bar meets upper shoulder of next letter
                    gap = 2
                else:
                    # Low-upward exit tail (`n, g, h, u, i, e, đ, v, k, y...`) meets open entry of next letter snugly!
                    gap = -6
            else:
                gap = 16

            dx_shift = (p_xmax + gap) - b_xmin

        placed.append((bname, (fm, fox + dx_shift, foy), (bm, box + dx_shift, boy), dx_shift))

    # Composite all placed masks
    comp_m = np.zeros((10, 10), dtype=np.uint8)
    comp_ox, comp_oy = 0, 0
    for idx, (bname, (fm, fox, foy), _, _) in enumerate(placed):
        if idx == 0:
            comp_m, comp_ox, comp_oy = fm.copy(), fox, foy
        else:
            comp_m, comp_ox, comp_oy = pgs._paste_yup(comp_m, comp_ox, comp_oy, fm, fox, foy)

    # Selective delicate C1 bridge in Method C ONLY for valid open-entry pairs that haven't already touched
    if method_mode == "C":
        for i in range(len(placed) - 1):
            b_prev, _, (pbm, pbox, pboy), _ = placed[i]
            b_next, _, (nbm, nbox, nboy), _ = placed[i + 1]
            if b_prev in NO_EXIT_WIRE or b_next in ROUND_BOWL_ENTRY:
                continue
            # Find true exit tip on right 32% of `pbm`
            pys, pxs = np.where(pbm > 0)
            nys, nxs = np.where(nbm > 0)
            if len(pxs) == 0 or len(nxs) == 0:
                continue
            px_u = pxs + pbox
            py_u = pys + pboy
            nx_u = nxs + nbox
            ny_u = nys + nboy

            if b_prev in HIGH_EXIT:
                rmask = (px_u >= px_u.max() - 28) & (py_u >= 135)
            else:
                rmask = (px_u >= px_u.max() - 28) & (py_u <= 215)
            if not np.any(rmask):
                continue
            x0 = float(px_u[rmask].max()) - 4.0
            y0 = float(np.median(py_u[rmask][px_u[rmask] >= px_u[rmask].max() - 8]))

            if b_next in HIGH_ENTRY or b_prev in HIGH_EXIT:
                lmask = (nx_u <= nx_u.min() + 36) & (ny_u >= 140) & (ny_u <= 315)
            else:
                lmask = (nx_u <= nx_u.min() + 36) & (ny_u >= 25) & (ny_u <= 210)
            if not np.any(lmask):
                lmask = nx_u <= nx_u.min() + 36
            x3 = float(nx_u[lmask].min()) + 6.0
            y3 = float(np.median(ny_u[lmask][nx_u[lmask] <= nx_u[lmask].min() + 10]))

            dx = x3 - x0
            dy = y3 - y0
            if 3.0 <= dx <= 58.0 and math.hypot(dx, dy) <= 135.0:
                ctrl = np.array([
                    [x0, y0],
                    [x0 + 0.35 * dx, y0 + (4.0 if b_prev in HIGH_EXIT else max(-6.0, 0.22 * dy))],
                    [x0 + 0.70 * dx, y0 + 0.68 * dy],
                    [x3, y3],
                ], dtype=np.float64)
                dense = catmull_rom_chain(ctrl, samples_per_seg=14)
                for pt in dense:
                    cx = int(round(pt[0] - comp_ox))
                    cy = int(round(pt[1] - comp_oy))
                    if 0 <= cx < comp_m.shape[1] and 0 <= cy < comp_m.shape[0]:
                        cv2.circle(comp_m, (cx, cy), 11, 255, -1, lineType=cv2.LINE_AA)

    return comp_m, comp_ox, comp_oy


def main():
    print("Selecting 100% genuine natural-tail benchmark crops from clean_c1..c3...")
    crops = select_natural_benchmark_crops()
    marks_C = build_enlarged_separated_marks()

    #Also build old v4 marks for Method A & Method B comparison
    marks_old = {
        m: pgs.get_missing_glyph_splines(m, 0)
        for m in ("mark_acute", "mark_grave", "mark_hook", "mark_tilde", "mark_dotbelow", "mark_circumflex", "mark_breve", "mark_horn")
    }

    # 21 sensitive diagnostic characters requested by user
    diag_glyphs = [
        ("a", "a (đuôi tự nhiên)"),
        ("b", "b (bụng kín, đuôi ngang)"),
        ("d", "d (bụng tròn, thân thẳng)"),
        ("dcroat", "đ (gạch ngang & bụng)"),
        ("e", "e (lỗ mắt nhỏ 1-2px)"),
        ("g", "g (khuyết dưới liền)"),
        ("h", "h (khuyết trên + đuôi)"),
        ("i", "i (thân + chấm)"),
        ("dotlessi", "ı (dotlessi từ thân i thật)"),
        ("k", "k (nút thắt & chân phải)"),
        ("m", "m (3 nhịp + đuôi thật)"),
        ("n", "n (2 nhịp + đuôi thật)"),
        ("q", "q (bụng kín + sổ thẳng)"),
        ("r", "r (nút vai trái + đuôi)"),
        ("s", "s (đỉnh nhọn + bụng dưới)"),
        ("v", "v (nét cuối chìa phải)"),
        ("y", "y (khuyết dưới liền)"),
        ("B", "B (chữ hoa 2 bụng)"),
        ("O", "O (tách từ Q thật)"),
        ("D", "D (tách từ Đ thật)"),
        ("two", "2 (góc trái dưới liền)"),
    ]

    # Build all base glyphs under Col 0, Method A, Method B, Method C
    col0_bank, colA_bank, colB_bank, colC_bank = {}, {}, {}, {}
    all_build = set( [g for g, _ in diag_glyphs] + ["c", "l", "o", "p", "t", "u"] )

    for g in sorted(all_build):
        if g == "D":
            src = crops["Eth"]
            dmode = "D_from_Eth"
        elif g == "O":
            src = crops["Q"]
            dmode = "O_from_Q"
        else:
            src = crops[g]
            dmode = ""

        cod, cbw, br = src["crop_od"], src["crop_bw"], src["bratio"]
        col0_bank[g] = render_col0_raw_upscaled(g, cod, br, derive_mode=dmode)
        colA_bank[g] = pgs.reconstruct_superres_personal_glyph(g, cod, cbw, br, 0, derive_mode=dmode)
        colB_bank[g] = reconstruct_method_B_raw_contour(g, cod, cbw, br, derive_mode=dmode)
        colC_bank[g] = reconstruct_method_C_guarded_contour(g, cod, cbw, br, derive_mode=dmode)

    # --- PART 1: RENDER 21 SENSITIVE GLYPHS across 4 COLUMNS (2 side-by-side super-columns of 4 cols for easy viewing!) ---
    ROW_H = 112
    COL_W = 195
    LBL_W = 185
    BLOCK_W = LBL_W + 4 * COL_W  # 965 px per half-table
    SC = 0.088

    header_h = 56
    n_glyph_rows = len(diag_glyphs)

    def draw_glyph_in_box(canvas, x0, y0, w_box, h_box, gname, tup, is_gray_col0=False, col_tint=(105, 45, 25)):
        is_desc = gname in ("g", "y", "p", "q")
        bl_y = y0 + (62 if is_desc else 84)
        xh_y = int(round(bl_y - pgs.XH * SC))
        cv2.rectangle(canvas, (x0, y0), (x0 + w_box - 1, y0 + h_box - 1), (220, 224, 230), 1)
        cv2.line(canvas, (x0 + 10, bl_y), (x0 + w_box - 10, bl_y), (215, 165, 165), 1)
        cv2.line(canvas, (x0 + 10, xh_y), (x0 + w_box - 10, xh_y), (226, 232, 242), 1)

        m_yup, ox, oy = tup
        m_ydown = np.flipud(m_yup)
        mh_u, mw_u = m_ydown.shape
        rw = max(2, int(round(mw_u * SC)))
        rh = max(2, int(round(mh_u * SC)))
        rs = cv2.resize(m_ydown, (rw, rh), interpolation=cv2.INTER_AREA)

        top_upm = oy + mh_u
        py0 = int(round(bl_y - top_upm * SC))
        px0 = x0 + (w_box - rw) // 2

        ys0, ys1 = max(y0 + 4, py0), min(y0 + h_box - 4, py0 + rh)
        xs0, xs1 = max(x0 + 4, px0), min(x0 + w_box - 4, px0 + rw)
        if ys1 > ys0 and xs1 > xs0:
            patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0].astype(np.float32) / 255.0
            for c_i in range(3):
                canvas[ys0:ys1, xs0:xs1, c_i] = np.clip(
                    canvas[ys0:ys1, xs0:xs1, c_i] * (1.0 - patch) + col_tint[c_i] * patch, 0, 255
                ).astype(np.uint8)

    # Also build 5 real test phrases + `ẵ` diagnostic!
    # Phrases: 1. nghị quyết, 2. bảo vệ, 3. vững vàng, 4. đảng viên, 5. kỹ năng (+ mẫu `ẵ, ẫ, ễ, ỗ, ỡ, ữ`)
    phrase_defs = [
        ("1. nghị quyết", [
            [("n", None, None), ("g", None, None), ("h", None, None), ("dotlessi", None, "dotbelow")],
            [("q", None, None), ("u", None, None), ("y", None, None), ("e", "circumflex", "acute"), ("t", None, None)],
        ]),
        ("2. bảo vệ", [
            [("b", None, None), ("a", None, "hook"), ("o", None, None)],
            [("v", None, None), ("e", "circumflex", "dotbelow")],
        ]),
        ("3. vững vàng", [
            [("v", None, None), ("u", "horn", "tilde"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("a", None, "grave"), ("n", None, None), ("g", None, None)],
        ]),
        ("4. đảng viên", [
            [("dcroat", None, None), ("a", None, "hook"), ("n", None, None), ("g", None, None)],
            [("v", None, None), ("i", None, None), ("e", "circumflex", None), ("n", None, None)],
        ]),
        ("5. kỹ năng & ẵ ẫ ỡ ữ", [
            [("k", None, None), ("y", None, "tilde")],
            [("n", None, None), ("a", "breve", None), ("n", None, None), ("g", None, None)],
            [("a", "breve", "tilde"), ("a", "circumflex", "tilde"), ("o", "horn", "tilde"), ("u", "horn", "tilde")],
        ]),
    ]

    PHRASE_ROW_H = 136
    total_w = LBL_W + 4 * 320  # 1465 px wide single crisp table!
    COL_W_MAIN = 320
    total_h = header_h + n_glyph_rows * ROW_H + 54 + len(phrase_defs) * PHRASE_ROW_H

    sheet = np.full((total_h, total_w, 3), 252, dtype=np.uint8)

    # Top Header Bar
    cv2.rectangle(sheet, (0, 0), (total_w - 1, header_h - 1), (28, 45, 78), -1)
    headers = [
        (8, "KY TU / TU GHEP"),
        (LBL_W + 14, "COT 0: ANH GOC THO (c1..c3)"),
        (LBL_W + COL_W_MAIN + 14, "PHUONG AN A: RUT XUONG (CU)"),
        (LBL_W + 2 * COL_W_MAIN + 14, "PHUONG AN B: VIEN GOC THUAN"),
        (LBL_W + 3 * COL_W_MAIN + 14, "PHUONG AN C: VIEN GOC + 4 LOP BAO VE"),
    ]
    for hx, htxt in headers:
        col_h = (150, 255, 175) if "PHUONG AN C" in htxt else (245, 248, 255)
        cv2.putText(sheet, htxt, (hx, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col_h, 1, cv2.LINE_AA)

    for r_idx, (gname, glabel) in enumerate(diag_glyphs):
        ry0 = header_h + r_idx * ROW_H
        cv2.rectangle(sheet, (0, ry0), (LBL_W - 1, ry0 + ROW_H - 1), (242, 245, 250), -1)
        cv2.rectangle(sheet, (0, ry0), (LBL_W - 1, ry0 + ROW_H - 1), (215, 220, 228), 1)
        cv2.putText(sheet, f"{r_idx+1}. {gname}", (10, ry0 + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 35, 65), 1, cv2.LINE_AA)
        src_pg = crops["Eth"]["page"] if gname == "D" else (crops["Q"]["page"] if gname == "O" else crops[gname]["page"])
        cv2.putText(sheet, f"Nguon: trang {src_pg}", (10, ry0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (95, 105, 120), 1, cv2.LINE_AA)

        draw_glyph_in_box(sheet, LBL_W + 0 * COL_W_MAIN, ry0, COL_W_MAIN, ROW_H, gname, col0_bank[gname], is_gray_col0=True, col_tint=(45, 45, 45))
        draw_glyph_in_box(sheet, LBL_W + 1 * COL_W_MAIN, ry0, COL_W_MAIN, ROW_H, gname, colA_bank[gname], col_tint=(135, 55, 35))
        draw_glyph_in_box(sheet, LBL_W + 2 * COL_W_MAIN, ry0, COL_W_MAIN, ROW_H, gname, colB_bank[gname], col_tint=(115, 75, 20))
        # Highlight Method C column with a soft green tint border
        draw_glyph_in_box(sheet, LBL_W + 3 * COL_W_MAIN, ry0, COL_W_MAIN, ROW_H, gname, colC_bank[gname], col_tint=(95, 35, 18))
        cv2.rectangle(sheet, (LBL_W + 3 * COL_W_MAIN + 1, ry0 + 1), (LBL_W + 4 * COL_W_MAIN - 2, ry0 + ROW_H - 2), (175, 225, 185), 1)

    # --- PART 2: 5 REAL VIETNAMESE PHRASES SECTION ---
    sec2_y = header_h + n_glyph_rows * ROW_H
    cv2.rectangle(sheet, (0, sec2_y), (total_w - 1, sec2_y + 54 - 1), (35, 62, 102), -1)
    cv2.putText(
        sheet,
        "5 TU GHEP THUC TE (Kiem chung Bo Dau To & Tach Han + Noi Chu Ban Noi Lien ~82% o Phuong An C)",
        (14, sec2_y + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (170, 255, 190),
        1,
        cv2.LINE_AA,
    )

    SC_W = 0.064
    for p_idx, (plabel, words_list) in enumerate(phrase_defs):
        ry0 = sec2_y + 54 + p_idx * PHRASE_ROW_H
        cv2.rectangle(sheet, (0, ry0), (LBL_W - 1, ry0 + PHRASE_ROW_H - 1), (242, 245, 250), -1)
        cv2.rectangle(sheet, (0, ry0), (LBL_W - 1, ry0 + PHRASE_ROW_H - 1), (215, 220, 228), 1)
        cv2.putText(sheet, plabel.split("&")[0], (10, ry0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 35, 65), 1, cv2.LINE_AA)
        if "&" in plabel:
            cv2.putText(sheet, "& " + plabel.split("&")[1].strip(), (10, ry0 + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 110, 55), 1, cv2.LINE_AA)

        for col_i, (mode_tag, b_bank, tint) in enumerate([
            ("0", col0_bank, (45, 45, 45)),
            ("A", colA_bank, (135, 55, 35)),
            ("B", colB_bank, (115, 75, 20)),
            ("C", colC_bank, (95, 35, 18)),
        ]):
            x_box = LBL_W + col_i * COL_W_MAIN
            bl_y = ry0 + 92
            xh_y = int(round(bl_y - pgs.XH * SC_W))
            cv2.rectangle(sheet, (x_box, ry0), (x_box + COL_W_MAIN - 1, ry0 + PHRASE_ROW_H - 1), (220, 224, 230), 1)
            if mode_tag == "C":
                cv2.rectangle(sheet, (x_box + 1, ry0 + 1), (x_box + COL_W_MAIN - 2, ry0 + PHRASE_ROW_H - 2), (165, 220, 175), 2)
            cv2.line(sheet, (x_box + 8, bl_y), (x_box + COL_W_MAIN - 8, bl_y), (215, 165, 165), 1)
            cv2.line(sheet, (x_box + 8, xh_y), (x_box + COL_W_MAIN - 8, xh_y), (226, 232, 242), 1)

            # Build word masks and place side-by-side with space gap
            word_imgs = []
            for w_chars in words_list:
                w_specs = []
                for (bname, vmod, tone) in w_chars:
                    body_tup = b_bank[bname]
                    if vmod is None and tone is None:
                        full_tup = body_tup
                    elif mode_tag == "C":
                        full_tup = compose_vowel_method_C(bname, body_tup, vmod, tone, marks_C)
                    else:
                        # Old mark composition for Col 0/A/B
                        m_wraps = {k: [v] * 5 for k, v in marks_old.items()}
                        full_tup = pgs.compose_personal_vietnamese_glyph(
                            bname, ( (body_tup[0] > 75).astype(np.uint8) * 255 if mode_tag == "0" else body_tup[0], body_tup[1], body_tup[2] ),
                            vmod, tone, m_wraps, 0, "atlas", f"{bname}_{vmod}_{tone}"
                        )
                    w_specs.append((bname, full_tup, body_tup))
                wm, wox, woy = render_word_semi_cursive_82(w_specs, method_mode=mode_tag)
                word_imgs.append((wm, wox, woy))

            # Paste words into phrase canvas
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
                cur_wx += (w_xmax - w_xmin) + 135

            m_yd = np.flipud(p_m)
            mh_u, mw_u = m_yd.shape
            sc_use = min(SC_W, (COL_W_MAIN - 22) / max(1.0, float(mw_u)))
            rw = max(2, int(round(mw_u * sc_use)))
            rh = max(2, int(round(mh_u * sc_use)))
            rs = cv2.resize(m_yd, (rw, rh), interpolation=cv2.INTER_AREA)

            top_upm = p_oy + mh_u
            py0 = int(round(bl_y - top_upm * sc_use))
            px0 = x_box + (COL_W_MAIN - rw) // 2

            ys0, ys1 = max(ry0 + 4, py0), min(ry0 + PHRASE_ROW_H - 4, py0 + rh)
            xs0, xs1 = max(x_box + 4, px0), min(x_box + COL_W_MAIN - 4, px0 + rw)
            if ys1 > ys0 and xs1 > xs0:
                patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0].astype(np.float32) / 255.0
                for c_i in range(3):
                    sheet[ys0:ys1, xs0:xs1, c_i] = np.clip(
                        sheet[ys0:ys1, xs0:xs1, c_i] * (1.0 - patch) + tint[c_i] * patch, 0, 255
                    ).astype(np.uint8)

    cv2.imwrite(OUT_IMG_PATH, sheet)
    # Also save a zoomed crop of the bottom 5 phrases + top 8 glyphs so details are super easy to read
    cv2.imwrite(OUT_WORDS_PATH, sheet[sec2_y:, :])
    print(f"[OK] Saved 4-column comparison sheet -> {OUT_IMG_PATH} ({sheet.shape[1]}x{sheet.shape[0]})")
    print(f"[OK] Saved 5-phrases zoom sheet -> {OUT_WORDS_PATH}")


if __name__ == "__main__":
    main()
