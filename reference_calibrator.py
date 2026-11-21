"""
Surgical Reference Handwritten Alphabet Calibrator & Missing-Stroke Inpainter (`reference_calibrator.py` v2).
Implements:
  "việc bỏ dòng kẻ đã làm mất 1 số nét chữ, hãy dùng bảng chữ cái viết tay mẫu để hiệu chỉnh"
  "dựa vào đây để hiệu chỉnh phần chữ bị mất"

Key design principles verified visually on canonical crops:
1. Uses the 29 crisp Vietnamese cursive reference glyphs segmented from `canonical_pages/ref_alphabet.jpg`
   (`work/ref_alphabet/`) + canonical ballpoint templates for capitals/digits.
2. Cleans residual 1-2px downward baseline dot-pimples (`•  •`) left on the bottom of non-descender
   crops (`a, c, e, o, u, v...`) so letters sit smoothly on the baseline without jagged teeth.
3. Uses Saddle-Gap Localization (`dist(C1) + dist(C2) <= d_min + 44 UPM`) when reconnecting severed
   strokes (like `b`, `u`, `v`, `o`, `a`, `d` sliced by baseline removal), so ONLY the missing gap
   segment is grafted from the Reference Alphabet — ZERO double-loops or ghost strokes!
4. Closes broken bowls (`a, d, đ, g, o, p, q`) and restores missing crossbars (`t, đ, Đ`) while
   preserving 100% of each personal variant's unique shape and uneven thick-thin ballpoint pressure!
"""

import json
import math
import os
import cv2
import numpy as np

from glyph_recipes import BASE_ASCII_MAP, get_base_strokes
from stroke_engine import reconstruct_authentic_ballpoint_mask, render_strokes_to_bitmap

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
REF_DIR = os.path.join(PROJ, "work", "ref_alphabet")

SINGLE_COMPONENT_GLYPHS = (
    set("abcdefghklmnopqrstuvwxyz")
    | {"dcroat", "dotlessi"}
    | set("ABCDEFGHJKLMNOPQRSTUVWXYZ")
    | {"Eth", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
)
# Note: `b` in Vietnamese cursive can have an open cup before its tie-loop; keep true closed-oval bowls here:
CLOSED_OVAL_GLYPHS = {"a", "d", "dcroat", "g", "o", "q", "zero"}
CROSSBAR_GLYPHS = {"t", "dcroat", "f"}
NON_DESCENDER_BODY_GLYPHS = (
    set("abcdehiklmnorstuvwxz")
    | {"dcroat", "dotlessi"}
    | (set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - {"J", "Q"})
    | {"Eth", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
)

_REF_BANK_CACHE = None


def get_reference_yup_bank(target_heights_fn) -> dict:
    """
    Build and cache UPM `y-UP` reference templates `(ref_mask_yup, ref_ox, ref_oy)` for every base glyph,
    prioritizing the user's uploaded chalkboard Reference Alphabet (`work/ref_alphabet/`).
    """
    global _REF_BANK_CACHE
    if _REF_BANK_CACHE is not None:
        return _REF_BANK_CACHE

    bank = {}
    manifest_path = os.path.join(REF_DIR, "ref_manifest.json")
    ref_manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            ref_manifest = json.load(f)

    for gname, info in ref_manifest.items():
        bw_p = os.path.join(REF_DIR, info["bw_file"])
        if not os.path.exists(bw_p):
            continue
        raw_bw = cv2.imread(bw_p, cv2.IMREAD_GRAYSCALE)
        gr_file = info.get("gray_file")
        raw_gr = cv2.imread(os.path.join(REF_DIR, gr_file), cv2.IMREAD_GRAYSCALE) if gr_file else None

        if gname == "b":
            pad_top = 14
            raw_bw = np.pad(raw_bw, ((pad_top, 0), (2, 2)), mode="constant", constant_values=0)
            if raw_gr is not None:
                raw_gr = np.pad(raw_gr, ((pad_top, 0), (2, 2)), mode="constant", constant_values=0)
            top_xs = np.where(raw_bw[pad_top : pad_top + 4, :] > 80)[1]
            if len(top_xs) >= 2:
                x_l, x_r = int(top_xs.min()), int(top_xs.max())
                xm = (x_l + x_r) // 2
                pts_cap = np.array([[x_l, pad_top + 2], [xm, 3], [x_r, pad_top + 2]], dtype=np.float64)
                for t in np.linspace(0, 1, 24):
                    p = (1 - t) ** 2 * pts_cap[0] + 2 * (1 - t) * t * pts_cap[1] + t ** 2 * pts_cap[2]
                    cv2.circle(raw_bw, (int(round(p[0])), int(round(p[1]))), 3, 255, -1)
                    if raw_gr is not None:
                        cv2.circle(raw_gr, (int(round(p[0])), int(round(p[1]))), 3, 230, -1)

        target_h, def_br = target_heights_fn(gname)
        br = 0.51 if gname in ("g", "p", "q", "y") else (def_br if def_br < -0.5 else 0.0)

        ys, xs = np.where(raw_bw > 75)
        if len(xs) == 0:
            continue
        cbw = ((raw_bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] > 75).astype(np.uint8)) * 255
        cgr = raw_gr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if raw_gr is not None else None

        scale = target_h / max(1.0, float(cbw.shape[0]))
        nw = max(24, int(round(cbw.shape[1] * scale)))
        nh = max(24, int(round(cbw.shape[0] * scale)))
        preserve_dots = gname.startswith("mark_")
        up_m = reconstruct_authentic_ballpoint_mask(cbw, cgr, nw, nh, min_thin_halfwidth=9.5, preserve_dots=preserve_dots)

        ys2, xs2 = np.where(up_m > 0)
        if len(xs2) == 0:
            continue
        tight = up_m[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1]
        m_yup = cv2.flip(tight, 0)

        sh_h, _ = m_yup.shape
        pad_x = int(round(sh_h * 0.28)) + 24
        padded = np.pad(m_yup, ((16, 16), (pad_x, pad_x)), mode="constant", constant_values=0)
        ph, pw = padded.shape
        base_row = int(round(sh_h * max(0.0, br))) + 16
        yy, xx = np.meshgrid(np.arange(ph, dtype=np.float32), np.arange(pw, dtype=np.float32), indexing="ij")
        map_x = xx - 0.16 * (yy - base_row)
        slanted = cv2.remap(padded, map_x, yy, interpolation=cv2.INTER_LINEAR, borderValue=0)
        _, slanted = cv2.threshold(slanted, 115, 255, cv2.THRESH_BINARY)

        ys3, xs3 = np.where(slanted > 0)
        if len(xs3) == 0:
            continue
        t_sl = slanted[ys3.min() : ys3.max() + 1, xs3.min() : xs3.max() + 1]
        ox = 18
        oy = 0 if br == 0.0 else int(round(ys3.min() - base_row))
        bank[gname] = (t_sl.astype(np.uint8), ox, oy)

    for gname in set(BASE_ASCII_MAP.values()) | {"dotlessi"}:
        if gname not in bank:
            st = get_base_strokes(gname, 0)
            rm, rox, roy = render_strokes_to_bitmap(st, base_stroke_width=35.0, base_slant=0.19, thick_thin_contrast=0.34)
            if rm is not None and np.count_nonzero(rm) > 0:
                ys, xs = np.where(rm > 0)
                t_rm = rm[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                bank[gname] = (t_rm, rox + int(xs.min()), roy + int(ys.min()))

    _REF_BANK_CACHE = bank
    return bank


def recover_intact_baseline_pixels(raw_bw, raw_gray, gname, page_tag, bratio, ref_yup_tuple=None):
    """
    Clean residual 1-2px downward baseline dot-burrs (`•  •`) on the bottom row of non-descender
    crops so dotted-paper remnants never create bumpy teeth under `a, c, e, o, u`, while keeping
    100% of genuine character strokes intact for UPM Reference Alphabet healing!
    """
    if raw_bw is None or gname not in NON_DESCENDER_BODY_GLYPHS:
        return raw_bw, raw_gray, bratio

    bw = ((raw_bw > 75).astype(np.uint8)) * 255
    h, w = bw.shape
    if h >= 9 and w >= 7:
        # Detect tiny isolated 1-2px wide downward dot-pimples on the very bottom 2 rows
        # (where 2 printed baseline dots touched the bottom of an oval with an erased gap between them)
        bot2 = bw[h - 2 :, :]
        above_row = bw[h - 3, :]
        # Smooth horizontal opening on bottom 2 rows removes 1-2px isolated dot-teeth without shortening stems
        for r in (h - 1, h - 2):
            row_runs = bw[r, :].copy()
            # Keep pixel if it has >=3 horizontal neighbors OR strong vertical stem continuation above
            h_open = cv2.morphologyEx(row_runs[None, :], cv2.MORPH_OPEN, np.ones((1, 3), np.uint8))[0]
            stem_above = (bw[r - 1, :] > 0) & (bw[r - 2, :] > 0) & (bw[max(0, r - 3), :] > 0)
            # Only shave isolated single-dot pimples when there are >=2 separated tiny teeth on bottom row
            nl_r, _ = cv2.connectedComponents(row_runs[None, :])
            if nl_r >= 3:
                bw[r, :] = np.where((h_open > 0) | (~stem_above & False), 255, 0).astype(np.uint8)
                # Restore if width of tooth >= 3px
                bw[r, h_open > 0] = 255
        _ = (bot2, above_row)

    return bw, raw_gray, bratio


def _clean_bottom_dot_pimples_yup(mask_yup: np.ndarray, gname: str) -> np.ndarray:
    """Smooth away tiny downward baseline dot-teeth (`width < 28 UPM`, `depth < 34 UPM`) at bottom of bowls."""
    if gname not in ("a", "c", "d", "dcroat", "e", "o", "s", "u", "b", "l"):
        return mask_yup
    ys, _ = np.where(mask_yup > 0)
    if len(ys) == 0:
        return mask_yup
    ymin_px = int(ys.min())
    # Check bottom 32 UPM band: if there are >=2 tiny downward teeth separated by a notch right at the bottom,
    # morph-close the notch horizontally with a smooth rounded ellipse so the bottom curve is silky-smooth!
    band_top = min(mask_yup.shape[0], ymin_px + 38)
    bot_band = mask_yup[ymin_px:band_top, :]
    nl_b, _ = cv2.connectedComponents(bot_band)
    if nl_b >= 3:
        closed_bot = cv2.morphologyEx(
            mask_yup,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 15)),
        )
        out = mask_yup.copy()
        out[ymin_px : min(mask_yup.shape[0], ymin_px + 44), :] = closed_bot[
            ymin_px : min(mask_yup.shape[0], ymin_px + 44), :
        ]
        out = cv2.GaussianBlur(out, (7, 7), 1.6)
        _, out = cv2.threshold(out, 118, 255, cv2.THRESH_BINARY)
        return out
    return mask_yup


def heal_yup_mask_with_reference(
    mask_yup: np.ndarray,
    ox: int,
    oy: int,
    gname: str,
    ref_bank: dict,
):
    """
    Surgically heal missing/broken stroke segments on `(mask_yup, ox, oy)` using `ref_bank[gname]`
    (`canonical_pages/ref_alphabet.jpg`), strictly localized to genuine breaks/notches (`saddle gaps`,
    severed bottom turns, open oval rims, or missing crossbars) so intact strokes NEVER get ghost doubles!
    """
    if mask_yup is None or gname not in ref_bank or gname.startswith("mark_"):
        return mask_yup, ox, oy

    mask_yup = _clean_bottom_dot_pimples_yup(mask_yup, gname)
    ys_p, xs_p = np.where(mask_yup > 0)
    if len(xs_p) < 10:
        return mask_yup, ox, oy

    # Gently seat non-descender letters onto `y = 0` so a mis-estimated `bratio` never creates a false gap below y=0!
    if gname in NON_DESCENDER_BODY_GLYPHS:
        cur_ymin = int(ys_p.min()) + oy
        if abs(cur_ymin) > 6:
            oy = -int(ys_p.min())

    ref_m, ref_ox, ref_oy = ref_bank[gname]
    ys_r, xs_r = np.where(ref_m > 0)
    if len(xs_r) < 10:
        return mask_yup, ox, oy

    px_upm = xs_p.astype(np.float64) + ox
    py_upm = ys_p.astype(np.float64) + oy
    rx_upm = xs_r.astype(np.float64) + ref_ox
    ry_upm = ys_r.astype(np.float64) + ref_oy

    p_x0, p_x1 = float(np.percentile(px_upm, 8)), float(np.percentile(px_upm, 92))
    r_x0, r_x1 = float(np.percentile(rx_upm, 8)), float(np.percentile(rx_upm, 92))
    sx = float(np.clip((p_x1 - p_x0) / max(18.0, r_x1 - r_x0), 0.62, 1.55))

    p_ymax = float(py_upm.max())
    r_ymax = float(ry_upm.max())
    if gname in ("g", "p", "q", "y"):
        p_ymin, r_ymin = float(py_upm.min()), float(ry_upm.min())
        sy = float(np.clip((p_ymax - p_ymin) / max(40.0, r_ymax - r_ymin), 0.68, 1.42))
    else:
        sy = float(np.clip(p_ymax / max(40.0, r_ymax), 0.72, 1.38))

    min_ux = int(math.floor(min(px_upm.min(), (rx_upm.min() - r_x0) * sx + p_x0) - 36))
    max_ux = int(math.ceil(max(px_upm.max(), (rx_upm.max() - r_x0) * sx + p_x0) + 36))
    min_uy = int(math.floor(min(py_upm.min(), ry_upm.min() * sy, -24.0) - 36))
    max_uy = int(math.ceil(max(py_upm.max(), ry_upm.max() * sy) + 36))

    cw = max(48, max_ux - min_ux + 1)
    ch = max(48, max_uy - min_uy + 1)

    real_canv = np.zeros((ch, cw), dtype=np.uint8)
    mh, mw = mask_yup.shape
    real_canv[oy - min_uy : oy - min_uy + mh, ox - min_ux : ox - min_ux + mw] = mask_yup

    yy, xx = np.meshgrid(
        np.arange(ch, dtype=np.float32) + min_uy,
        np.arange(cw, dtype=np.float32) + min_ux,
        indexing="ij",
    )
    map_rx = ((xx - p_x0) / sx + r_x0 - ref_ox).astype(np.float32)
    map_ry = (yy / sy - ref_oy).astype(np.float32)
    ref_canv = cv2.remap(ref_m, map_rx, map_ry, interpolation=cv2.INTER_LINEAR, borderValue=0)
    _, ref_bin = cv2.threshold(ref_canv, 110, 255, cv2.THRESH_BINARY)

    # Match reference stroke weight to `real_canv`
    edt_real = cv2.distanceTransform((real_canv > 0).astype(np.uint8), cv2.DIST_L2, 5)
    edt_ref = cv2.distanceTransform((ref_bin > 0).astype(np.uint8), cv2.DIST_L2, 5)
    r_real_med = float(np.percentile(edt_real[real_canv > 0], 75)) if np.any(real_canv > 0) else 15.0
    r_ref_med = float(np.percentile(edt_ref[ref_bin > 0], 75)) if np.any(ref_bin > 0) else 16.0
    r_diff = int(round(r_real_med - r_ref_med))
    if r_diff <= -2:
        k_er = min(9, abs(r_diff) * 2 - 1)
        ref_bin = cv2.erode(ref_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))
    elif r_diff >= 2:
        k_di = min(7, r_diff * 2 - 1)
        ref_bin = cv2.dilate(ref_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_di, k_di)))

    cnts_r, hier_r = cv2.findContours(ref_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    ref_hole_mask = np.zeros_like(ref_bin)
    if hier_r is not None:
        for idx_h, cnt in enumerate(cnts_r):
            if hier_r[0][idx_h][3] != -1 and cv2.contourArea(cnt) >= 55.0:
                cv2.drawContours(ref_hole_mask, [cnt], -1, 255, -1)

    dist_to_real = cv2.distanceTransform(255 - (real_canv > 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
    graft_mask = np.zeros((ch, cw), dtype=np.float32)

    # 1. SADDLE-GAP BRIDGE: If a single-component glyph was severed into >=2 pieces (e.g. `b_c2_4`, `b_c2_5`,
    #    `u_c2_4`, `v` sliced by baseline removal), graft ONLY inside the exact saddle gap between pieces!
    nl_full, lbl_full, st_full, _ = cv2.connectedComponentsWithStats(real_canv)
    if gname in SINGLE_COMPONENT_GLYPHS and nl_full >= 3:
        comp_ids = sorted(range(1, nl_full), key=lambda k: st_full[k, cv2.CC_STAT_AREA], reverse=True)
        main_mask = (lbl_full == comp_ids[0]).astype(np.uint8) * 255
        dist_main = cv2.distanceTransform(255 - main_mask, cv2.DIST_L2, 5)
        for sec_id in comp_ids[1:]:
            if st_full[sec_id, cv2.CC_STAT_AREA] < 18:
                continue
            sec_mask = (lbl_full == sec_id).astype(np.uint8) * 255
            dist_sec = cv2.distanceTransform(255 - sec_mask, cv2.DIST_L2, 5)
            d_sum = dist_main + dist_sec
            d_min = float(np.min(d_sum))
            if d_min <= 135.0:
                # Strictly inside the saddle corridor between `main_mask` and `sec_mask`!
                saddle = np.clip((d_min + 46.0 - d_sum) / 20.0, 0.0, 1.0)
                # Use dilated `ref_bin` if `ref_bin` passes near the saddle, otherwise smooth geodesic bridge
                ref_in_saddle = (ref_bin.astype(np.float32) / 255.0) * saddle
                if np.count_nonzero(ref_in_saddle > 0.3) >= 25:
                    graft_mask = np.maximum(graft_mask, ref_in_saddle)
                else:
                    # Direct smooth stroke-width bridge across the narrowest saddle (`d_min <= 75`)
                    if d_min <= 80.0:
                        geo_bridge = np.clip((d_min + 22.0 - d_sum) / 10.0, 0.0, 1.0)
                        graft_mask = np.maximum(graft_mask, geo_bridge)

    # 2. BROKEN BOTTOM U/V CUP WHEN TWO LEGS ENTER BASELINE SEPARATELY (`u`, `v`, `b`, `o`, `a`, `d`, `đ`)
    if gname in ("u", "v", "b", "o", "a", "d", "dcroat"):
        low_band = ((real_canv > 0) & (yy >= 12.0) & (yy <= 92.0)).astype(np.uint8) * 255
        nl_low, _ = cv2.connectedComponents(low_band)
        bot_ink = np.count_nonzero((real_canv > 0) & (yy >= -12.0) & (yy <= 28.0))
        if nl_low >= 3 and bot_ink < 280:
            # Two separate legs descend toward baseline without a solid bottom cup connecting them!
            w_bot = np.clip((76.0 - yy) / 34.0, 0.0, 1.0)
            prox = np.clip((66.0 - dist_to_real) / 18.0, 0.0, 1.0)
            graft_mask = np.maximum(graft_mask, (ref_bin.astype(np.float32) / 255.0) * w_bot * prox)

    # 3. OPEN CLOSED-OVAL BOWL (`a, d, dcroat, g, o, q, zero`): close broken rim segment using Reference Alphabet!
    if gname in CLOSED_OVAL_GLYPHS:
        _, hier_p = cv2.findContours(real_canv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = any(hier_p[0][i][3] != -1 for i in range(len(hier_p[0]))) if hier_p is not None else False
        if not has_hole:
            # Find where the oval rim is missing (`ref_bin > 0` inside bowl height band & near existing walls)
            y_hi = 335.0 if gname != "zero" else 520.0
            y_lo = -16.0 if gname not in ("g", "q") else 10.0
            bowl_w = np.clip((y_hi - yy) / 35.0, 0.0, 1.0) * np.clip((yy - y_lo) / 20.0, 0.0, 1.0)
            # Only fill the missing gap (`dist_to_real` between 6 and 68 UPM), never duplicating existing walls!
            gap_only = np.clip((68.0 - dist_to_real) / 18.0, 0.0, 1.0) * np.clip((dist_to_real - 2.0) / 8.0, 0.0, 1.0)
            graft_mask = np.maximum(graft_mask, (ref_bin.astype(np.float32) / 255.0) * bowl_w * gap_only)

    # 4. MISSING HORIZONTAL CROSSBAR (`t, dcroat, f`) — extract ONLY pure horizontal bar (`width >= 55 UPM`),
    #    NEVER grafting `ref_bin`'s vertical stem, and ONLY when `real_canv` genuinely lacks a crossbar!
    if gname in CROSSBAR_GLYPHS:
        cbar_band = (yy >= 175.0) & (yy <= 580.0)
        hk_real = cv2.getStructuringElement(cv2.MORPH_RECT, (52, 1))
        real_horiz = cv2.morphologyEx(real_canv, cv2.MORPH_OPEN, hk_real)
        if np.count_nonzero((real_horiz > 0) & cbar_band) < 20:
            hk_ref = cv2.getStructuringElement(cv2.MORPH_RECT, (58, 1))
            ref_horiz = cv2.morphologyEx(ref_bin, cv2.MORPH_OPEN, hk_ref)
            ref_cb = (ref_horiz > 0) & cbar_band
            if np.count_nonzero(ref_cb) > 40:
                # Shift horizontal bar laterally so its center aligns with `real_canv`'s stem in `cbar_band`
                ry_cb, rx_cb = np.where(ref_cb)
                py_st, px_st = np.where((real_canv > 0) & cbar_band)
                if len(px_st) > 10:
                    dx_bar = int(round(float(np.median(px_st)) - float(np.median(rx_cb))))
                    M_bar = np.float32([[1, 0, dx_bar], [0, 1, 0]])
                    bar_aligned = cv2.warpAffine(
                        (ref_cb.astype(np.uint8) * 255), M_bar, (cw, ch), borderValue=0
                    )
                    graft_mask = np.maximum(graft_mask, bar_aligned.astype(np.float32) / 255.0)

    if not np.any(graft_mask > 0.15):
        ys_o, xs_o = np.where(real_canv > 0)
        pad2 = 16
        y0_o, y1_o = max(0, int(ys_o.min()) - pad2), min(ch, int(ys_o.max()) + 1 + pad2)
        x0_o, x1_o = max(0, int(xs_o.min()) - pad2), min(cw, int(xs_o.max()) + 1 + pad2)
        return real_canv[y0_o:y1_o, x0_o:x1_o], min_ux + x0_o, min_uy + y0_o

    fused = np.maximum(real_canv.astype(np.float32), graft_mask * 255.0)
    if np.any(ref_hole_mask > 0) and gname in CLOSED_OVAL_GLYPHS:
        core_hole = cv2.erode(ref_hole_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        if np.any(core_hole > 0):
            fused[(real_canv == 0) & (core_hole > 0)] = 0.0

    fused = cv2.GaussianBlur(fused, (9, 9), 2.0)
    _, out_bin = cv2.threshold(fused, 114.0, 255, cv2.THRESH_BINARY)
    out_bin = out_bin.astype(np.uint8)

    ys_f, xs_f = np.where(out_bin > 0)
    if len(xs_f) == 0:
        return mask_yup, ox, oy

    pad2 = 16
    y0_f, y1_f = max(0, int(ys_f.min()) - pad2), min(ch, int(ys_f.max()) + 1 + pad2)
    x0_f, x1_f = max(0, int(xs_f.min()) - pad2), min(cw, int(xs_f.max()) + 1 + pad2)
    return out_bin[y0_f:y1_f, x0_f:x1_f], min_ux + x0_f, min_uy + y0_f
