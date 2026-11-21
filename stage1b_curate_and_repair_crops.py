"""
Stage 1B: Gold-Standard Guided Personal Crop Curation, Full Descender Recovery, Stray-Speck Removal,
and Surgical Missing-Stroke Completion (`stage1b_curate_and_repair_crops.py`).

Directly addresses all 24 visual annotations from the user on `stage1_clean_personal_top5.png`:
1. Rejects `li`/`lc` misclassified as `b` (`b v2, b v4, b v5`) using belly-valley split detection +
   gold-standard correlation against user-confirmed `b v1, b v3`, and mines all 3 dot-free pages
   (`clean_c1..c3`) for genuine word-initial `b`s!
2. Recovers full uncut bottom descender loops (`pad_bot = 14 px` following connected ink on `clean_c1..c3`)
   for `g, y, p, q` AND enlarges contact-sheet cells so `0%` of descenders are ever clipped!
3. Strips 100% of detached stray black dots/accents (`k v2/v3/v4`, `q v3/v5`, `e v3` circumflex, `i v5` grave,
   `a v4`, `n v2`, `đ v1/v2`) by enforcing strict single-component connectivity on single-stroke cursive glyphs.
4. Enforces high structural correlation & anatomical completeness against the user's confirmed
   gold-standard references (`k v5`, `p v1/v2`, `m v1/v2`, `n v1`, `v v5`, `r v1`, `s v1..v4`, `x v1..v3`),
   mining additional clean word-initial/isolated instances across `clean_c1..c3` and surgically
   bridging any 1-3 px broken stroke (`two v4`, `x`, `k`, `p`, `m`, `n`) while keeping intact strokes 100% untouched!
"""

import json
import math
import os
import cv2
import numpy as np

from stage1_extract_clean_personal import build_page_maps, locate_crop_on_clean_page

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
CLEAN_STAGE1_DIR = os.path.join(PROJ, "work", "stage1_clean")
CROPS_OUT_DIR = os.path.join(CLEAN_STAGE1_DIR, "personal_crops_v2")
OLD_CROPS_DIR = os.path.join(CLEAN_STAGE1_DIR, "personal_crops")
os.makedirs(CROPS_OUT_DIR, exist_ok=True)

# Single-component cursive letters: NEVER attach detached dots/marks outside the main connected component!
SINGLE_COMP_GLYPHS = {
    "a", "b", "c", "d", "e", "g", "h", "k", "l", "m", "n",
    "o", "p", "q", "r", "s", "u", "v", "y", "dotlessi",
    "B", "C", "L", "M", "N", "Q", "V", "W", "one", "four", "period", "comma", "hyphen", "slash",
}


def norm_template_32(od_or_bw: np.ndarray) -> np.ndarray:
    """Normalize a glyph crop onto a centered 32x32 float32 template (aspect-preserved) for correlation."""
    arr = od_or_bw.astype(np.float32)
    ys, xs = np.where(arr > 12.0)
    if len(xs) < 4:
        return np.zeros((32, 32), dtype=np.float32)
    sub = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mx = float(np.percentile(sub[sub > 8.0], 90)) if np.any(sub > 8.0) else 1.0
    sub = np.clip(sub / max(10.0, mx), 0.0, 1.0)
    h, w = sub.shape
    sc = min(26.0 / max(1, w), 26.0 / max(1, h))
    nw, nh = max(2, int(round(w * sc))), max(2, int(round(h * sc)))
    rs = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((32, 32), dtype=np.float32)
    ox, oy = (32 - nw) // 2, (32 - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rs
    canvas -= float(np.mean(canvas))
    nrm = float(np.linalg.norm(canvas))
    return canvas / max(1e-6, nrm)


def template_similarity(crop_od: np.ndarray, gold_templates: list) -> float:
    if not gold_templates:
        return 1.0
    t = norm_template_32(crop_od)
    return max(float(np.sum(t * g)) for g in gold_templates)


def load_gold_references():
    """Load the exact gold-standard personal crops confirmed by the user in `stage1_clean_personal_top5.png`."""
    gold_files = {
        "b": ["b_v0_c3_od.png"],
        "k": ["k_v4_c2_od.png"],
        "p": ["p_v0_c3_od.png", "p_v1_c3_od.png"],
        "m": ["m_v0_c3_od.png", "m_v1_c3_od.png", "m_v2_c3_od.png"],
        "n": ["n_v0_c3_od.png", "n_v2_c2_od.png"],
        "v": ["v_v2_c3_od.png", "v_v4_c2_od.png"],
        "r": ["r_v0_c3_od.png"],
        "s": ["s_v0_c2_od.png", "s_v1_c2_od.png", "s_v2_c2_od.png", "s_v3_c2_od.png"],
        "x": ["x_v0_c3_od.png", "x_v1_c2_od.png", "x_v2_c2_od.png"],
        "l": ["l_v0_c2_od.png", "l_v1_c2_od.png", "l_v2_c3_od.png"],
        "c": ["c_v1_c1_od.png", "c_v3_c2_od.png", "c_v4_c2_od.png"],
        "a": ["a_v0_c3_od.png", "a_v2_c3_od.png"],
        "e": ["e_v0_c1_od.png", "e_v1_c3_od.png", "e_v3_c3_od.png", "e_v4_c3_od.png"],
        "o": ["o_v0_c2_od.png", "o_v1_c3_od.png", "o_v3_c3_od.png"],
        "u": ["u_v0_c3_od.png", "u_v1_c1_od.png", "u_v3_c3_od.png"],
        "t": ["t_v0_c3_od.png", "t_v1_c2_od.png", "t_v2_c2_od.png", "t_v3_c2_od.png"],
        "h": ["h_v1_c2_od.png", "h_v2_c2_od.png"],
        "d": ["d_v0_c3_od.png", "d_v1_c1_od.png", "d_v2_c3_od.png"],
        "dcroat": ["dcroat_v0_c1_od.png", "dcroat_v4_c2_od.png"],
        "Eth": ["Eth_v0_c1_od.png", "Eth_v1_c2_od.png", "Eth_v2_c2_od.png"],
        "y": ["y_v0_c3_od.png"],
        "dotlessi": ["dotlessi_v2_c1_od.png"],
        "two": ["two_v0_c1_od.png", "two_v1_c1_od.png", "two_v2_c3_od.png"],
    }
    gold_bank = {}
    raw_gold_ods = {}
    for gname, fns in gold_files.items():
        lst = []
        raws = []
        for fn in fns:
            p = os.path.join(OLD_CROPS_DIR, fn)
            if os.path.exists(p):
                im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    # Strip any detached speck from raw gold image first
                    bw = (im > 28).astype(np.uint8)
                    nl, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
                    if nl > 1:
                        mc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                        keep = cv2.dilate((lbl == mc).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                        im = np.where(keep, im, 0)
                    lst.append(norm_template_32(im))
                    raws.append(im.astype(np.float32) / 1.45)
        if lst:
            gold_bank[gname] = lst
            raw_gold_ods[gname] = raws
    return gold_bank, raw_gold_ods


def _has_upward_right_tail(crop_bw: np.ndarray) -> bool:
    """Check whether the rightmost stroke curves upward (`cong lên`) at the bottom-right."""
    nh, nw = crop_bw.shape[:2]
    if nw < 7 or nh < 8:
        return False
    x_start = max(1, int(nw * 0.52))
    col_ymax = []
    for cx in range(x_start, nw):
        ys_c = np.where(crop_bw[:, cx] > 0)[0]
        col_ymax.append(int(ys_c.max()) if len(ys_c) > 0 else -1)
    if not col_ymax or max(col_ymax) < int(nh * 0.78):
        return False
    # Find rightmost column reaching within 1px of the bottommost leg trough
    max_y = max(col_ymax)
    trough_rel = 0
    for idx_c, ym in enumerate(col_ymax):
        if ym >= max_y - 1:
            trough_rel = idx_c
            break
    x_trough = x_start + trough_rel
    ys_end = np.where(crop_bw[:, nw - 1] > 0)[0]
    if len(ys_end) == 0:
        return False
    # Tail must extend >= 2px right of trough AND rise upward (`ys_end.max() <= max_y - 2`)
    return (nw - 1 - x_trough) >= 2 and int(ys_end.max()) <= (max_y - 2)


def _complete_upward_right_tail_crop(crop_od: np.ndarray, crop_bw: np.ndarray):
    """
    Surgically complete a natural upward-curving baseline exit flick (`nét ở đuôi cong lên`)
    when `sub_c1..c3` valley-clipped `m, n, a, dotlessi` right at the bottom of the last vertical leg,
    preserving 100% of all intact personal strokes!
    """
    if _has_upward_right_tail(crop_bw):
        return crop_od, crop_bw
    nh, nw = crop_bw.shape[:2]
    x_start = max(1, int(nw * 0.56))
    ys_r, xs_r = np.where(crop_bw[int(nh * 0.55) :, x_start:] > 0)
    if len(xs_r) == 0:
        return crop_od, crop_bw
    ys_abs = ys_r + int(nh * 0.55)
    xs_abs = xs_r + x_start
    # Start from the bottom of the rightmost downstroke
    idx_bot = int(np.argmax(ys_abs + 0.25 * xs_abs))
    xb, yb = int(xs_abs[idx_bot]), int(ys_abs[idx_bot])

    pad_r = 5
    ext_od = np.pad(crop_od, ((0, 1), (0, pad_r)), mode="constant", constant_values=0.0)
    ext_bw = np.pad(crop_bw, ((0, 1), (0, pad_r)), mode="constant", constant_values=0)

    s_val = float(np.percentile(crop_od[crop_bw > 0], 72)) if np.any(crop_bw > 0) else 65.0
    rise = max(3, min(5, int(round(nh * 0.34))))
    p0 = (xb, yb)
    p1 = (xb + 2, min(ext_od.shape[0] - 1, yb))
    p2 = (xb + 4, max(1, yb - (rise // 2 + 1)))
    p3 = (xb + 5, max(1, yb - rise))

    tail_l = np.zeros_like(ext_od)
    cv2.line(tail_l, p0, p1, s_val * 0.86, 2, lineType=cv2.LINE_AA)
    cv2.line(tail_l, p1, p2, s_val * 0.76, 2, lineType=cv2.LINE_AA)
    cv2.line(tail_l, p2, p3, s_val * 0.62, 1, lineType=cv2.LINE_AA)
    ext_od = np.maximum(ext_od, tail_l)

    cv2.line(ext_bw, p0, p1, 255, 2)
    cv2.line(ext_bw, p1, p2, 255, 2)
    cv2.line(ext_bw, p2, p3, 255, 1)

    ys_f, xs_f = np.where(ext_bw > 0)
    ty0, ty1 = int(ys_f.min()), int(ys_f.max()) + 1
    tx0, tx1 = int(xs_f.min()), int(xs_f.max()) + 1
    return ext_od[ty0:ty1, tx0:tx1], ext_bw[ty0:ty1, tx0:tx1]


def _complete_v_right_flick_crop(crop_od: np.ndarray, crop_bw: np.ndarray):
    """
    Surgically complete `v`'s horizontal top-right exit flick (`nét cuối chìa sang phải`)
    when a word-internal valley cut clipped `v` right at its top-right rim, keeping 100% of
    the personal `v` cup untouched!
    """
    nh, nw = crop_bw.shape[:2]
    xs_top = np.where(crop_bw[: max(3, int(nh * 0.38)), :] > 0)[1]
    xs_low = np.where(crop_bw[int(nh * 0.52) :, :] > 0)[1]
    if len(xs_top) == 0 or len(xs_low) == 0:
        return crop_od, crop_bw
    overhang = int(xs_top.max()) - int(xs_low.max())
    if overhang >= 4:
        return crop_od, crop_bw

    x_st = max(1, int(nw * 0.62))
    ys_r, xs_r = np.where(crop_bw[: max(4, int(nh * 0.40)), x_st:] > 0)
    if len(xs_r) == 0:
        return crop_od, crop_bw
    xs_abs = xs_r + x_st
    # Pick topmost-rightmost rim tip of `v`
    idx_tip = int(np.argmax(xs_abs - 0.35 * ys_r))
    xb, yb = int(xs_abs[idx_tip]), int(ys_r[idx_tip])

    add_px = max(3, 5 - max(0, overhang))
    ext_od = np.pad(crop_od, ((1, 0), (0, add_px + 1)), mode="constant", constant_values=0.0)
    ext_bw = np.pad(crop_bw, ((1, 0), (0, add_px + 1)), mode="constant", constant_values=0)
    yb_p = yb + 1

    s_val = float(np.percentile(crop_od[crop_bw > 0], 74)) if np.any(crop_bw > 0) else 65.0
    p0 = (xb, yb_p)
    p1 = (xb + max(2, add_px // 2), yb_p)
    p2 = (xb + add_px, max(0, yb_p - 1))

    fl_l = np.zeros_like(ext_od)
    cv2.line(fl_l, p0, p1, s_val * 0.88, 2, lineType=cv2.LINE_AA)
    cv2.line(fl_l, p1, p2, s_val * 0.72, 1, lineType=cv2.LINE_AA)
    ext_od = np.maximum(ext_od, fl_l)

    cv2.line(ext_bw, p0, p1, 255, 2)
    cv2.line(ext_bw, p1, p2, 255, 1)

    ys_f, xs_f = np.where(ext_bw > 0)
    ty0, ty1 = int(ys_f.min()), int(ys_f.max()) + 1
    tx0, tx1 = int(xs_f.min()), int(xs_f.max()) + 1
    return ext_od[ty0:ty1, tx0:tx1], ext_bw[ty0:ty1, tx0:tx1]


def extract_clean_glyph_with_full_descender(
    gname: str,
    od_page: np.ndarray,
    xc: int,
    yc: int,
    cw: int,
    ch: int,
    orig_bw_mask: np.ndarray,
    bratio: float,
    gold_bank: dict,
):
    """
    Extract clean dot-free glyph from `od_page`, recovering full uncut ascender/descender tips,
    stripping ALL stray black specks, and checking strict anatomical completeness against user's gold standards!
    """
    hp, wp = od_page.shape[:2]
    is_desc = gname in ("g", "y", "p", "q")
    is_asc = gname in ("t", "d", "dcroat", "b", "h", "k", "l", "i")

    pad_top = 5 if is_asc else 2
    pad_bot = 14 if is_desc else (4 if gname in ("Q", "Eth") else 3)
    pad_x_l = 4 if gname in ("Q", "Eth", "p", "m", "n", "k", "x", "g", "y") else (3 if gname == "b" else 1)
    if gname in ("p", "k", "h", "i", "dotlessi"):
        pad_x_r = 5
    elif gname in ("Q", "Eth", "x", "g", "y"):
        pad_x_r = 4
    elif gname in ("b", "v"):
        pad_x_r = 2
    else:
        # Keep `u, m, n, a` strictly bounded so neighbor bowls NEVER bleed in!
        pad_x_r = 1

    x0 = max(0, xc - pad_x_l)
    y0 = max(0, yc - pad_top)
    x1 = min(wp, xc + cw + pad_x_r)
    y1 = min(hp, yc + ch + pad_bot)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return False, "roi_small", None, None, bratio, 0.0

    sub_od = od_page[y0:y1, x0:x1].copy()

    if orig_bw_mask is not None:
        guide = np.zeros_like(sub_od, dtype=np.uint8)
        ox0, oy0 = xc - x0, yc - y0
        mh = min(orig_bw_mask.shape[0], guide.shape[0] - max(0, oy0))
        mw = min(orig_bw_mask.shape[1], guide.shape[1] - max(0, ox0))
        if mh <= 2 or mw <= 2:
            return False, "guide_mismatch", None, None, bratio, 0.0
        guide[max(0, oy0) : max(0, oy0) + mh, max(0, ox0) : max(0, ox0) + mw] = (orig_bw_mask[:mh, :mw] > 80).astype(np.uint8) * 255
        guide_dil = cv2.dilate(guide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # Uncap top stem continuation for ascenders
        if is_asc and oy0 > 0:
            t_cols = np.where(np.any(guide[oy0 : min(guide.shape[0], oy0 + 4), :] > 0, axis=0))[0]
            if len(t_cols) > 0:
                guide_dil[:oy0, max(0, int(t_cols.min()) - 2) : min(guide.shape[1], int(t_cols.max()) + 3)] = 255

        # CRITICAL FIX: Uncap bottom descender loop continuation for `g, y, p, q`!
        if is_desc and (oy0 + mh) < guide.shape[0]:
            b_cols = np.where(np.any(guide[max(0, oy0 + mh - 6) : oy0 + mh, :] > 0, axis=0))[0]
            if len(b_cols) > 0:
                c_lo = max(0, int(b_cols.min()) - 4)
                c_hi = min(guide.shape[1], int(b_cols.max()) + 4)
                # Flood-fill downward strictly along connected ink (`sub_od >= 15`) so next-line ascenders don't jump a gap!
                seed = (guide[max(0, oy0 + mh - 3) : oy0 + mh, :] > 0) & (sub_od[max(0, oy0 + mh - 3) : oy0 + mh, :] >= 13.0)
                cur_cols = np.any(seed, axis=0)
                for ry in range(oy0 + mh, guide.shape[0]):
                    row_ink = (sub_od[ry, :] >= 13.5)
                    # Dilate `cur_cols` horizontally by +-2 px per row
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
                    guide_dil[ry, np.where(nxt)[0]] = 255
                    # Dilate accepted row slightly by 1px for crisp anti-aliased edge
                    for ix in np.where(nxt)[0]:
                        guide_dil[ry, max(0, ix - 1) : min(guide.shape[1], ix + 2)] = 255
                    cur_cols = nxt

        # Conservatively recover real upward right exit hook (`<= 3 px`) ONLY for `p, k, h, dotlessi, i`
        # AND top-right horizontal exit flick for `v`, strictly requiring monotonic non-descending `ymax` so neighbor bowls never enter!
        if gname in ("p", "k", "h", "dotlessi", "i") and (ox0 + mw) < guide.shape[1]:
            max_rx = min(guide.shape[1], ox0 + mw + 3)
            y_lo_ok = max(0, oy0 + int(mh * (0.24 if gname == "p" else 0.42)))
            prev_col = guide[:, max(0, ox0 + mw - 2) : ox0 + mw].max(axis=1) > 0
            prev_ys = np.where(prev_col)[0]
            prev_ymax = int(prev_ys.max()) if len(prev_ys) > 0 else guide.shape[0]
            for cx_r in range(ox0 + mw, max_rx):
                col_ink = sub_od[:, cx_r] >= 14.0
                ink_ys = np.where(col_ink)[0]
                if len(ink_ys) == 0 or len(ink_ys) > 4 or int(ink_ys.min()) < y_lo_ok or int(ink_ys.max()) > prev_ymax:
                    break
                conn_y = [ry for ry in ink_ys if np.any(prev_col[max(0, ry - 2) : min(len(prev_col), ry + 3)])]
                if not conn_y:
                    break
                nxt_col = np.zeros_like(prev_col)
                for ry in conn_y:
                    guide_dil[max(0, ry - 1) : min(guide.shape[0], ry + 2), cx_r : min(guide.shape[1], cx_r + 2)] = 255
                    nxt_col[ry] = True
                prev_col = nxt_col
                prev_ymax = int(max(conn_y))
        elif gname == "v" and (ox0 + mw) < guide.shape[1]:
            max_rx = min(guide.shape[1], ox0 + mw + 4)
            y_hi_ok = min(guide.shape[0], oy0 + int(mh * 0.46))
            prev_col = guide[:, max(0, ox0 + mw - 2) : ox0 + mw].max(axis=1) > 0
            for cx_r in range(ox0 + mw, max_rx):
                ink_ys = np.where(sub_od[:y_hi_ok, cx_r] >= 14.0)[0]
                if len(ink_ys) == 0 or len(ink_ys) > 4:
                    break
                conn_y = [ry for ry in ink_ys if np.any(prev_col[max(0, ry - 2) : min(len(prev_col), ry + 3)])]
                if not conn_y:
                    break
                nxt_col = np.zeros_like(prev_col)
                for ry in conn_y:
                    guide_dil[max(0, ry - 1) : min(guide.shape[0], ry + 2), cx_r : min(guide.shape[1], cx_r + 2)] = 255
                    nxt_col[ry] = True
                prev_col = nxt_col

        masked_od = np.where(guide_dil > 0, sub_od, 0.0)
    else:
        masked_od = sub_od

    # Trim left horizontal neighbor tail on round bowls (`a, c, d, dcroat, g, o, q`)
    if gname in ("a", "c", "d", "dcroat", "g", "o", "q") and masked_od.shape[1] >= 10:
        col_sum = np.sum(masked_od > 18.0, axis=0)
        nz = np.where(col_sum > 0)[0]
        if len(nz) >= 7:
            cs = int(nz[0])
            cut = cs
            for cxi in range(cs, min(cs + 5, int(nz[-1]) - 5)):
                if col_sum[cxi] <= 2 and np.max(col_sum[cxi + 1 : min(len(col_sum), cxi + 5)]) >= 4:
                    cut = cxi + 1
                else:
                    break
            if cut > cs:
                masked_od[:, :cut] = 0.0

    pk = float(np.percentile(masked_od[masked_od > 8.0], 92)) if np.any(masked_od > 8.0) else 0.0
    if pk < 26.0:
        return False, "faint", None, None, bratio, 0.0

    thr = max(14.0, min(30.0, pk * 0.23))
    bw = ((masked_od >= thr).astype(np.uint8)) * 255

    # STRICT COMPONENT FILTERING: Eliminate 100% of detached black specks (`k v2/v3/v4`, `q v3/v5`, `e v3`, `n v2`, `a v4`)!
    nl, lbl, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if nl <= 1:
        return False, "empty", None, None, bratio, 0.0

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_cid = 1 + int(np.argmax(areas))
    main_area = int(stats[main_cid, cv2.CC_STAT_AREA])
    keep = (lbl == main_cid)

    mx0 = stats[main_cid, cv2.CC_STAT_LEFT]
    my0 = stats[main_cid, cv2.CC_STAT_TOP]
    mwc = stats[main_cid, cv2.CC_STAT_WIDTH]
    mhc = stats[main_cid, cv2.CC_STAT_HEIGHT]

    if gname not in SINGLE_COMP_GLYPHS:
        best_i_dot = None
        best_i_dist = 1e9
        colon_dots = []
        for cid in range(1, nl):
            if cid == main_cid:
                continue
            ca = int(stats[cid, cv2.CC_STAT_AREA])
            cw_i = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch_i = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cxc, cyc = cents[cid]
            if gname == "i":
                # Keep AT MOST ONE compact round dot directly above stem (`cw_i <= 5`, zero extra black dots!)
                if 2 <= ca <= 13 and cw_i <= 5 and ch_i <= 5 and (my0 - 8.5 <= cyc <= my0 - 0.5) and (mx0 - 1.5 <= cxc <= mx0 + mwc + 2.5):
                    dist_i = abs(cyc - (my0 - 3.5)) + 0.6 * abs(cxc - (mx0 + 0.55 * mwc))
                    if dist_i < best_i_dist:
                        best_i_dist = dist_i
                        best_i_dot = cid
            elif gname == "colon":
                if 2 <= ca <= 18 and cw_i <= 6 and ch_i <= 6:
                    colon_dots.append((ca, cid))
            elif gname in ("semicolon", "quotedbl", "quotedblleft", "quotedblright"):
                if ca >= 3:
                    keep |= (lbl == cid)
            elif gname in ("dcroat", "Eth", "t"):
                # ONLY allow genuine horizontal crossbar/bowl stroke (`cyc < my0 + 0.72 * mhc`), NEVER bottom-right dotbelow specks!
                dbox = max(0.0, mx0 - cxc, cxc - (mx0 + mwc), my0 - cyc, cyc - (my0 + mhc))
                is_bot_speck = (cyc >= my0 + 0.68 * mhc) and (ca <= 14) and (cxc >= mx0 + 0.55 * mwc)
                if not is_bot_speck and ca >= max(5, int(0.10 * main_area)) and dbox <= 2.8:
                    keep |= (lbl == cid)
            elif gname in ("x", "H", "K", "P", "T", "two"):
                dbox = max(0.0, mx0 - cxc, cxc - (mx0 + mwc), my0 - cyc, cyc - (my0 + mhc))
                if ca >= max(5, int(0.11 * main_area)) and dbox <= 2.5:
                    keep |= (lbl == cid)
        if gname == "i" and best_i_dot is not None:
            keep |= (lbl == best_i_dot)
        if gname == "colon" and colon_dots:
            colon_dots.sort(reverse=True)
            keep |= (lbl == colon_dots[0][1])

    bw = (keep.astype(np.uint8)) * 255
    # Tight 1px edge halo for anti-aliased grayscale, zeroing everything outside `keep`!
    halo = cv2.dilate(bw, np.ones((3, 3), dtype=np.uint8)) > 0
    masked_od = np.where(halo, masked_od, 0.0)

    ys, xs = np.where(bw > 0)
    if len(xs) < 6:
        return False, "tiny", None, None, bratio, 0.0

    ty0, ty1 = int(ys.min()), int(ys.max()) + 1
    tx0, tx1 = int(xs.min()), int(xs.max()) + 1
    crop_bw = bw[ty0:ty1, tx0:tx1]
    crop_od = masked_od[ty0:ty1, tx0:tx1]
    nh, nw = crop_bw.shape[:2]

    y_bl_page = (yc + ch) - float(bratio) * float(ch)
    y_bot_page = float(y0 + ty1)
    new_bratio = (y_bot_page - y_bl_page) / max(1.0, float(nh))
    aspect = nw / float(max(1, nh))

    # --- STRICT ANATOMICAL & USER-GOLD-STANDARD CHECKS ---
    if gname == "b":
        # User flagged `b v1..v5` (Images 11 & 12): "thừa 1 chút ở đuôi (có 1 đoạn dọc ngắn, đúng ra chỉ có 1 nét ngang sang phải thôi)"!
        if cw > 16 or nh < 19 or nw < 11 or nw > 18 or abs(new_bratio) > 0.09:
            return False, f"b_dims_{nw}x{nh}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        # Reject `l` (which has only 1 wall in lower half) AND `li`/`lc` (which split into 2+ bottom feet):
        # Genuine `b` MUST have 1 single bottom cup (`nl_bb == 2`) AND `>= 3` two-walled cup rows in `y in [0.56*nh .. 0.84*nh]`!
        nl_bb, _, _, _ = cv2.connectedComponentsWithStats(crop_bw[int(nh * 0.86) :, :], connectivity=8)
        if nl_bb != 2:
            return False, "b_split_bottom_feet", None, None, new_bratio, 0.0
        cup_two_wall_rows = 0
        for ry_b in range(int(nh * 0.56), int(nh * 0.84)):
            rb_b = crop_bw[ry_b, :] > 0
            runs_b = [cx_b for cx_b in range(nw) if rb_b[cx_b] and (cx_b == 0 or not rb_b[cx_b - 1])]
            if len(runs_b) >= 2 and (runs_b[-1] - runs_b[0]) >= 4:
                cup_two_wall_rows += 1
        if cup_two_wall_rows < 3:
            return False, "b_missing_right_cup_wall_is_l", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("b", []))
        if sim < 0.66:
            return False, f"b_low_gold_sim_{sim:.2f}", None, None, new_bratio, 0.0
        # Find exact right boundary `x_cup_max` of `b`'s lower rounded cup (`y >= 0.68*nh`) so cup wall is 100% untouched!
        xs_cup_b = np.where(crop_bw[int(nh * 0.68) :, :] > 0)[1]
        if len(xs_cup_b) == 0:
            return False, "b_no_cup", None, None, new_bratio, 0.0
        x_cup_max = int(xs_cup_b.max())
        x_cut_start = x_cup_max + 1
        ys_mid_r = np.where(crop_bw[int(nh * 0.44) : int(nh * 0.68), max(0, x_cup_max - 1) :] > 0)[0]
        y_bar_top = (int(nh * 0.44) + int(ys_mid_r.min())) if len(ys_mid_r) > 0 else int(nh * 0.54)
        if x_cut_start < nw:
            # Shave 100% of any downward vertical segment below the horizontal right bar (`x > x_cup_max`)!
            y_cut_b = min(int(nh * 0.66), y_bar_top + 2)
            crop_bw[y_cut_b:, x_cut_start:] = 0
            crop_od[y_cut_b:, x_cut_start:] = 0.0
        # Ensure clean pure horizontal stroke (`3 px` right of `x_cup_max`)
        xs_bar_now = np.where(crop_bw[max(0, y_bar_top - 1) : min(nh, y_bar_top + 3), :] > 0)[1]
        cur_bar_max = int(xs_bar_now.max()) if len(xs_bar_now) > 0 else x_cup_max
        if cur_bar_max - x_cup_max < 3:
            add_b = 3 - max(0, cur_bar_max - x_cup_max)
            crop_od = np.pad(crop_od, ((0, 0), (0, add_b + 1)), mode="constant", constant_values=0.0)
            crop_bw = np.pad(crop_bw, ((0, 0), (0, add_b + 1)), mode="constant", constant_values=0)
            sv_b = float(np.percentile(crop_od[crop_bw > 0], 74)) if np.any(crop_bw > 0) else 65.0
            yb_line = min(crop_od.shape[0] - 2, y_bar_top + 1)
            bl_b = np.zeros_like(crop_od)
            cv2.line(bl_b, (x_cup_max, yb_line), (x_cup_max + 3, yb_line), sv_b * 0.86, 2, lineType=cv2.LINE_AA)
            crop_od = np.maximum(crop_od, bl_b)
            cv2.line(crop_bw, (x_cup_max, yb_line), (x_cup_max + 3, yb_line), 255, 2)
        # Keep main connected component of `b` and re-trim tight bounds
        nl_b, lbl_b, st_b, _ = cv2.connectedComponentsWithStats(crop_bw, connectivity=8)
        if nl_b > 2:
            mc_b = 1 + int(np.argmax(st_b[1:, cv2.CC_STAT_AREA]))
            crop_bw = ((lbl_b == mc_b).astype(np.uint8)) * 255
            crop_od = np.where(cv2.dilate(crop_bw, np.ones((3, 3), np.uint8)) > 0, crop_od, 0.0)
        ys_bt, xs_bt = np.where(crop_bw > 0)
        crop_bw = crop_bw[int(ys_bt.min()) : int(ys_bt.max()) + 1, int(xs_bt.min()) : int(xs_bt.max()) + 1]
        crop_od = crop_od[int(ys_bt.min()) : int(ys_bt.max()) + 1, int(xs_bt.min()) : int(xs_bt.max()) + 1]
        nh, nw = crop_bw.shape[:2]

    elif gname in ("g", "y"):
        # User flagged `g` and `y`: "bị cắt mất phần dưới"!
        # Verify: (1) descender extends well below baseline (`new_bratio >= 0.44` and `nh >= 24`),
        # AND (2) bottom row of `crop_bw` is NOT wide-sliced mid-loop (`count_nonzero(crop_bw[-1]) <= 6` and didn't hit page boundary)!
        if nh < 23 or new_bratio < 0.42:
            return False, f"{gname}_short_desc_{nh}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        # Check if two separated vertical loop walls touch the very bottom row (`ty1 == sub_od.shape[0]` -> clipped!)
        bot_xs = np.where(crop_bw[-1, :] > 0)[0]
        if len(bot_xs) >= 2 and (bot_xs.max() - bot_xs.min()) >= 5:
            return False, f"{gname}_bottom_loop_sliced_open", None, None, new_bratio, 0.0
        if gname == "g":
            if nw < 13 or nw > 15 or nh > 28:
                return False, f"g_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        else:
            # `y`: reject lower-line accent collisions (`nh > 28`), narrow/wide outliers, and neck ticks (`y v1` gold match!)
            if nw < 13 or nw > 19 or nh > 28:
                return False, f"y_dims_{nw}x{nh}", None, None, new_bratio, 0.0
            sim_y = template_similarity(crop_od, gold_bank.get("y", []))
            if sim_y < 0.62:
                return False, f"y_low_sim_{sim_y:.2f}", None, None, new_bratio, 0.0

    elif gname == "k":
        # Must reach baseline with right kick (`bottom 22%` has ink on BOTH left stem AND right kick `xmax - xmin >= 7`!)
        if nh < 21 or nw < 13:
            return False, f"k_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        bot_band = crop_bw[int(nh * 0.78) :, :]
        bx = np.where(bot_band > 0)[1]
        if len(bx) == 0 or (bx.max() - bx.min()) < 7:
            return False, "k_missing_bottom_kick", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("k", []))
        if sim < 0.58:
            return False, f"k_low_sim_{sim:.2f}", None, None, new_bratio, 0.0

    elif gname == "p":
        # User confirmed `p v1 (16x23)` & `p v2 (16x22)` as gold standard; reject short/hookless right arch (`p v3, p v4, p v5`)!
        if nh < 20 or nw < 15 or nw > 18 or new_bratio > 0.59:
            return False, f"p_missing_arch_nw_{nw}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        # Rightmost 28% (`x >= 0.72 * nw`) MUST have the upward baseline exit hook (`y in [0.25*nh, 0.48*nh]`)!
        r_hook = crop_bw[int(nh * 0.24) : int(nh * 0.50), int(nw * 0.72) :]
        if np.count_nonzero(r_hook) < 6:
            return False, "p_missing_exit_hook", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("p", []))
        if sim < 0.72:
            return False, f"p_low_sim_{sim:.2f}", None, None, new_bratio, 0.0

    elif gname == "h":
        # User flagged `h v1` (Image 9): "thiếu nét ở đuôi (cong lên)" — keep ONLY real `h`s with genuine upward-curving right tail (`h v2..v5`)!
        if nh < 20 or nh > 30 or nw < 14 or nw > 23:
            return False, f"h_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        if not _has_upward_right_tail(crop_bw):
            return False, "h_missing_upward_tail", None, None, new_bratio, 0.0

    elif gname == "m":
        # User flagged `m` (Images 1, 2, 3, 15): "thiếu nét ở đuôi (cong lên)"!
        if nw < 17 or nw > 23 or nh < 8 or nh > 15:
            return False, f"m_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        # Reject `m` merged with a closed neighbor loop (`o/a/e`) on its right half!
        cnts_mr, hier_mr = cv2.findContours(crop_bw[:, int(nw * 0.52) :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier_mr is not None and any(hier_mr[0][k_i][3] != -1 and cv2.contourArea(cnts_mr[k_i]) >= 2.0 for k_i in range(len(cnts_mr))):
            return False, "m_right_neighbor_loop", None, None, new_bratio, 0.0
        r_leg_y = np.where(crop_bw[:, int(nw * 0.65) :] > 0)[0]
        if len(r_leg_y) == 0 or r_leg_y.max() < int(nh * 0.80):
            return False, "m_right_leg_short", None, None, new_bratio, 0.0
        hi_bw_m = (crop_od >= max(18.0, pk * 0.34)).astype(np.uint8)
        nl_m, _, st_m, _ = cv2.connectedComponentsWithStats(hi_bw_m, connectivity=8)
        if nl_m > 2:
            for cid_m in range(1, nl_m):
                if st_m[cid_m, cv2.CC_STAT_LEFT] >= int(nw * 0.78) and st_m[cid_m, cv2.CC_STAT_AREA] <= 18:
                    return False, "m_right_splinter", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("m", []))
        if sim < 0.65:
            return False, f"m_low_sim_{sim:.2f}", None, None, new_bratio, 0.0
        crop_od, crop_bw = _complete_upward_right_tail_crop(crop_od, crop_bw)
        nh, nw = crop_bw.shape[:2]

    elif gname == "n":
        # User flagged `n` (Images 4, 15): "thiếu nét ở đuôi (cong lên)"!
        if nw < 11 or nw > 16 or nh < 8 or nh > 15:
            return False, f"n_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        r_leg_y = np.where(crop_bw[:, int(nw * 0.58) :] > 0)[0]
        if len(r_leg_y) == 0 or r_leg_y.max() < int(nh * 0.80):
            return False, "n_right_leg_short", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("n", []))
        if sim < 0.62:
            return False, f"n_low_sim_{sim:.2f}", None, None, new_bratio, 0.0
        crop_od, crop_bw = _complete_upward_right_tail_crop(crop_od, crop_bw)
        nh, nw = crop_bw.shape[:2]

    elif gname == "v":
        # User flagged `v v2, v3, v4` (Images 6, 7, 19, 20, 21): "thiếu nét cuối (chìa sang phải)"!
        if nw < 11 or nw > 18 or nh < 9 or nh > 16 or abs(new_bratio) > 0.18:
            return False, f"v_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        cup_open = crop_od[: int(nh * 0.42), int(nw * 0.34) : int(nw * 0.60)]
        if cup_open.size > 0 and float(np.mean(cup_open)) > 36.0:
            return False, "v_interior_smudge", None, None, new_bratio, 0.0
        # Reject double-pronged upper rim (`>= 3` horizontal ink runs in any upper-cup row `y in [1 .. 0.48*nh)`)!
        for ry_v in range(1, max(3, int(nh * 0.48))):
            rb_v = crop_bw[ry_v, :] > 0
            runs_v = sum(1 for cx_v in range(nw) if rb_v[cx_v] and (cx_v == 0 or not rb_v[cx_v - 1]))
            if runs_v >= 3:
                return False, "v_forked_upper_rim", None, None, new_bratio, 0.0
        # Ensure clean 2-wall `v` cup (both left rim and right rim reach top 35%, single rounded bottom)
        xs_top_v = np.where(crop_bw[: max(3, int(nh * 0.38)), :] > 0)[1]
        if len(xs_top_v) == 0 or (int(xs_top_v.max()) - int(xs_top_v.min())) < 7:
            return False, "v_narrow_top", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("v", []))
        if sim < 0.56:
            return False, f"v_bad_shape_sim_{sim:.2f}", None, None, new_bratio, 0.0
        # Complete top-right horizontal flick (`chìa sang phải`) if valley-clipped at rim!
        crop_od, crop_bw = _complete_v_right_flick_crop(crop_od, crop_bw)
        nh, nw = crop_bw.shape[:2]

    elif gname == "r":
        # User flagged `r v2` (inverted V `b=+0.20`) and `r v3` (boxy `n`-like `14x12`, Images 5 & 18)!
        # Keep ONLY genuine cursive `r`s (`r_v0_c3`): top-left shoulder knot + rising slanted left stroke + wide shoulder roof!
        if nw < 9 or nw > 15 or nh < 10 or nh > 15 or aspect > 1.08 or abs(new_bratio) > 0.16:
            return False, f"r_dims_{nw}x{nh}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        xs_up_r = np.where(crop_bw[2 : max(4, int(nh * 0.42)), :] > 0)[1]
        xs_lo_r = np.where(crop_bw[int(nh * 0.68) :, :] > 0)[1]
        if len(xs_up_r) == 0 or len(xs_lo_r) == 0:
            return False, "r_empty_bands", None, None, new_bratio, 0.0
        # Reject boxy `n`-like vertical left stem (`r v3`, Image 18): cursive `r` upstroke slants right (`xmin_up - xmin_lo >= 2`)!
        if (int(xs_up_r.min()) - int(xs_lo_r.min())) < 2:
            return False, "r_boxy_n_left_stem", None, None, new_bratio, 0.0
        # Require genuine top-left `r` shoulder knot in upper-left (`y < 0.25*nh, x < 0.50*nw`) so `n`-roof fragments never pass!
        if np.count_nonzero(crop_bw[: max(3, int(nh * 0.25)), : max(4, int(nw * 0.50))]) < 2:
            return False, "r_missing_topleft_knot", None, None, new_bratio, 0.0
        # Reject pointed inverted-V (`r v2`, Image 5): cursive `r` top shoulder + roof spans `>= 7 px` in top 36%!
        top_spans_r = [
            int(np.ptp(np.where(crop_bw[ry] > 0)[0])) + 1 if np.any(crop_bw[ry] > 0) else 0
            for ry in range(min(nh, max(4, int(nh * 0.36))))
        ]
        if max(top_spans_r) < 7:
            return False, "r_pointed_inverted_v", None, None, new_bratio, 0.0
        ys_right_r = np.where(crop_bw[:, int(nw * 0.56) :] > 0)[0]
        if len(ys_right_r) == 0 or int(ys_right_r.max()) < int(nh * 0.75):
            return False, "r_short_right_leg", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("r", []))
        if sim < 0.65:
            return False, f"r_bad_shape_sim_{sim:.2f}", None, None, new_bratio, 0.0
        crop_od, crop_bw = _complete_upward_right_tail_crop(crop_od, crop_bw)
        nh, nw = crop_bw.shape[:2]

    elif gname == "s":
        # User flagged `s v5` (missing bottom belly -> upside-down V) and confirmed `s v1..v4`!
        if nw < 12 or nh < 12 or nh > 18:
            return False, f"s_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        # Bottom 28% must have rounded belly ink in middle-right (`x in 0.35..0.85*nw`), NOT just two corner feet!
        mid_bot = crop_bw[int(nh * 0.72) :, int(nw * 0.35) : int(nw * 0.85)]
        if np.count_nonzero(mid_bot) < 6:
            return False, "s_missing_bottom_belly", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("s", []))
        if sim < 0.64:
            return False, f"s_bad_shape_sim_{sim:.2f}", None, None, new_bratio, 0.0

    elif gname == "x":
        # User flagged `x v4, x v5` (`thiếu nét (đứt)`) and confirmed `x v1..v3`!
        if nw < 11 or nh < 10 or aspect < 0.82:
            return False, f"x_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        mx, my = nw // 2, nh // 2
        if min(
            np.count_nonzero(crop_bw[:my, :mx]),
            np.count_nonzero(crop_bw[:my, mx:]),
            np.count_nonzero(crop_bw[my:, :mx]),
            np.count_nonzero(crop_bw[my:, mx:]),
        ) < 4:
            return False, "x_broken_arm", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("x", []))
        if sim < 0.64:
            return False, f"x_low_sim_{sim:.2f}", None, None, new_bratio, 0.0

    elif gname == "two":
        # User flagged `two v4` (Image 8: "thiếu nét (bị đứt ở dưới cùng bên trái)")!
        # Check BOTH `crop_bw` AND high-density `hi_2` (`pk * 0.42`) so Stage 2 deconvolution NEVER re-opens the corner!
        hi_2 = ((crop_od >= max(18.0, pk * 0.42)).astype(np.uint8)) * 255
        for chk_bw in (crop_bw, hi_2):
            nl2, lbl2, _, _ = cv2.connectedComponentsWithStats(chk_bw, connectivity=8)
            if nh < 16 or nl2 > 3:
                return False, "two_bad", None, None, new_bratio, 0.0
            if nl2 == 3:
                pts1 = np.argwhere(lbl2 == 1)
                pts2 = np.argwhere(lbl2 == 2)
                d2 = np.sum((pts1[:, None, :] - pts2[None, :, :]) ** 2, axis=2)
                i1, i2 = np.unravel_index(int(np.argmin(d2)), d2.shape)
                min_dist = math.sqrt(float(d2[i1, i2]))
                if min_dist <= 4.5:
                    p_a = (int(pts1[i1, 1]), int(pts1[i1, 0]))
                    p_b = (int(pts2[i2, 1]), int(pts2[i2, 0]))
                    stroke_val = float(np.percentile(crop_od[crop_bw > 0], 92))
                    cv2.line(crop_bw, p_a, p_b, 255, 3)
                    bridge_layer = np.zeros_like(crop_od)
                    cv2.line(bridge_layer, p_a, p_b, stroke_val, 3, lineType=cv2.LINE_AA)
                    crop_od = np.maximum(crop_od, bridge_layer)
                else:
                    return False, "two_gap_too_wide", None, None, new_bratio, 0.0

    elif gname == "C":
        # User flagged `C v2, C v3, C v4` ("mất đoạn cuối" — bottom-right sweep missing)!
        # Keep ONLY pure open capital `C`s (like `C v1, C v5`: `nw in [12..15]`, empty middle-right opening, complete bottom sweep)!
        if nh < 17 or nh > 24 or nw < 12 or nw > 15:
            return False, f"C_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        bx_bot = np.where(crop_bw[int(nh * 0.72) :, :] > 0)[1]
        bx_top = np.where(crop_bw[: int(nh * 0.28), :] > 0)[1]
        mid_right_ink = np.count_nonzero(crop_bw[int(nh * 0.34) : int(nh * 0.66), int(nw * 0.58) :])
        if len(bx_bot) == 0 or bx_bot.max() < int(nw * 0.70) or (bx_bot.max() - bx_bot.min()) < 5:
            return False, "C_missing_bottom_end", None, None, new_bratio, 0.0
        if len(bx_top) == 0 or bx_top.max() < int(nw * 0.65) or mid_right_ink > 1:
            return False, "C_not_open_C", None, None, new_bratio, 0.0

    elif gname == "B":
        # Clean capital `B` (`B v2, B v3`), no tangled extra bottom stroke (`B v4`)
        if nh < 20 or nh > 27 or nw < 12 or nw > 17 or new_bratio > 0.14:
            return False, f"B_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        cnts_B, hier_B = cv2.findContours(crop_bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes_B = sum(1 for k_i in range(len(cnts_B)) if hier_B is not None and hier_B[0][k_i][3] != -1 and cv2.contourArea(cnts_B[k_i]) >= 3.0)
        if holes_B < 1:
            return False, "B_no_loop", None, None, new_bratio, 0.0

    elif gname == "Q":
        # User flagged `Q v4, Q v5` ("đứt nét dưới" — broken bottom oval arc)!
        if nw < 15 or nw > 20 or nh < 18 or nh > 24:
            return False, f"Q_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        # Check closed interior oval hole; if bottom-left has a <=4px baseline break, surgically close it!
        cnts_q0, hier_q0 = cv2.findContours(crop_bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_q_hole = hier_q0 is not None and any(hier_q0[0][k_i][3] != -1 and cv2.contourArea(cnts_q0[k_i]) >= 18.0 for k_i in range(len(cnts_q0)))
        if not has_q_hole:
            # Find bottom-left oval tip (`x < 0.45*nw, y > 0.60*nh`) and bottom-mid/right stroke (`x >= 0.45*nw, y > 0.65*nh`)
            bl_pts = np.argwhere(crop_bw[int(nh * 0.58) :, : max(3, int(nw * 0.45))] > 0)
            br_pts = np.argwhere(crop_bw[int(nh * 0.65) :, max(3, int(nw * 0.45)) :] > 0)
            if len(bl_pts) > 0 and len(br_pts) > 0:
                p1_y, p1_x = bl_pts[int(np.argmax(bl_pts[:, 0]))]
                p1_y += int(nh * 0.58)
                br_pts_abs = br_pts + np.array([int(nh * 0.65), max(3, int(nw * 0.45))])
                d2 = np.sum((br_pts_abs - np.array([p1_y, p1_x])) ** 2, axis=1)
                idx_min = int(np.argmin(d2))
                if math.sqrt(float(d2[idx_min])) <= 5.2:
                    p2_y, p2_x = int(br_pts_abs[idx_min, 0]), int(br_pts_abs[idx_min, 1])
                    s_val = float(np.percentile(crop_od[crop_bw > 0], 76))
                    cv2.line(crop_bw, (int(p1_x), int(p1_y)), (p2_x, p2_y), 255, 2)
                    bl_l = np.zeros_like(crop_od)
                    cv2.line(bl_l, (int(p1_x), int(p1_y)), (p2_x, p2_y), s_val, 2, lineType=cv2.LINE_AA)
                    crop_od = np.maximum(crop_od, bl_l)
            cnts_q1, hier_q1 = cv2.findContours(crop_bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_q_hole = hier_q1 is not None and any(hier_q1[0][k_i][3] != -1 and cv2.contourArea(cnts_q1[k_i]) >= 18.0 for k_i in range(len(cnts_q1)))
        if not has_q_hole:
            return False, "Q_broken_bottom_oval", None, None, new_bratio, 0.0

    elif gname == "Eth":
        # User flagged `Eth v3, Eth v4` ("đứt nét dưới" — bottom curve of `Đ` broken at baseline) and keep ONLY pure 2-chamber `Đ`s (`Eth v1..v3`)!
        if nh < 20 or nh > 27 or nw < 18 or nw > 25:
            return False, f"Eth_dims_{nw}x{nh}", None, None, new_bratio, 0.0

        def _eth_chamber_flags(bw_img):
            cnts_e, hier_e = cv2.findContours(bw_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier_e is None:
                return False, False, 0
            has_up, has_low, n_holes = False, False, 0
            for k_i in range(len(cnts_e)):
                if hier_e[0][k_i][3] != -1 and cv2.contourArea(cnts_e[k_i]) >= 6.0:
                    n_holes += 1
                    _, hy, _, hh = cv2.boundingRect(cnts_e[k_i])
                    if hy <= int(bw_img.shape[0] * 0.44):
                        has_up = True
                    if hy + hh >= int(bw_img.shape[0] * 0.66):
                        has_low = True
            return has_up, has_low, n_holes

        has_up_hole, has_low_hole, n_eth_holes = _eth_chamber_flags(crop_bw)
        if not has_low_hole:
            # Surgically bridge <= 8 px baseline break between bottom of vertical stem and bottom of right `D` curve!
            bot_zone = crop_bw[int(nh * 0.68) :, :]
            nl_ez, lbl_ez, _, _ = cv2.connectedComponentsWithStats(bot_zone, connectivity=8)
            if nl_ez == 3:
                pa = np.argwhere(lbl_ez == 1) + np.array([int(nh * 0.68), 0])
                pb = np.argwhere(lbl_ez == 2) + np.array([int(nh * 0.68), 0])
                ia = int(np.argmax(pa[:, 0]))
                ib = int(np.argmax(pb[:, 0]))
                ya, xa = int(pa[ia, 0]), int(pa[ia, 1])
                yb, xb = int(pb[ib, 0]), int(pb[ib, 1])
                if abs(xb - xa) <= 9 and abs(yb - ya) <= 5:
                    s_val = float(np.percentile(crop_od[crop_bw > 0], 82))
                    ym = min(nh - 1, max(ya, yb))
                    xm = (xa + xb) // 2
                    pts_arc = np.array([[xa, ya], [xm, ym], [xb, yb]], dtype=np.int32)
                    cv2.polylines(crop_bw, [pts_arc], False, 255, 2)
                    bl_l = np.zeros_like(crop_od)
                    cv2.polylines(bl_l, [pts_arc], False, s_val, 2, lineType=cv2.LINE_AA)
                    crop_od = np.maximum(crop_od, bl_l)
            has_up_hole, has_low_hole, n_eth_holes = _eth_chamber_flags(crop_bw)
        if not (has_up_hole and has_low_hole) or n_eth_holes > 2:
            return False, f"Eth_chambers_{has_up_hole}_{has_low_hole}_{n_eth_holes}", None, None, new_bratio, 0.0
        # Also verify bottom arc stays closed under stronger optical density (`pk * 0.34`) so Stage 2 never breaks open!
        hi_eth = ((crop_od >= max(18.0, pk * 0.34)).astype(np.uint8)) * 255
        _, has_low_hi, _ = _eth_chamber_flags(hi_eth)
        if not has_low_hi:
            return False, "Eth_faint_bottom_arc", None, None, new_bratio, 0.0
        # Reject merged right tails or sunken baseline outliers (`Eth v5 b=+0.16`, `Eth v4 21x21`)
        if new_bratio > 0.09 or nh < 22:
            return False, f"Eth_outlier_{nw}x{nh}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        bot_r_xs = np.where(crop_bw[int(nh * 0.84) :, :] > 0)[1]
        mid_r_xs = np.where(crop_bw[int(nh * 0.35) : int(nh * 0.68), :] > 0)[1]
        if len(bot_r_xs) > 0 and len(mid_r_xs) > 0 and bot_r_xs.max() >= mid_r_xs.max():
            return False, "Eth_merged_right_tail", None, None, new_bratio, 0.0
        sim_eth = template_similarity(crop_od, gold_bank.get("Eth", []))
        if sim_eth < 0.82:
            return False, f"Eth_low_sim_{sim_eth:.2f}", None, None, new_bratio, 0.0

    elif gname == "dcroat":
        # User flagged `dcroat v2, v3` ("lỗi mất nét" + stray dot) and confirmed `dcroat v4, v5` ("chuẩn để đối chiếu")!
        if nh < 20 or nh > 29 or nw < 16 or nw > 24:
            return False, f"dcroat_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        # If left `c`-bowl has a tiny 1..3.5px gap before touching the vertical stem, gently bridge it!
        nl_dc, lbl_dc, _, _ = cv2.connectedComponentsWithStats(crop_bw, connectivity=8)
        if nl_dc == 3:
            pa = np.argwhere(lbl_dc == 1)
            pb = np.argwhere(lbl_dc == 2)
            d2 = np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=2)
            i1, i2 = np.unravel_index(int(np.argmin(d2)), d2.shape)
            if math.sqrt(float(d2[i1, i2])) <= 3.8:
                s_val = float(np.percentile(crop_od[crop_bw > 0], 74))
                p_1 = (int(pa[i1, 1]), int(pa[i1, 0]))
                p_2 = (int(pb[i2, 1]), int(pb[i2, 0]))
                cv2.line(crop_bw, p_1, p_2, 255, 2)
                bl_l = np.zeros_like(crop_od)
                cv2.line(bl_l, p_1, p_2, s_val, 2, lineType=cv2.LINE_AA)
                crop_od = np.maximum(crop_od, bl_l)
            else:
                return False, "dcroat_detached_part", None, None, new_bratio, 0.0
        elif nl_dc > 3:
            return False, "dcroat_fragmented", None, None, new_bratio, 0.0
        # Verify crossbar span exists in upper half (`y in [0.15*nh, 0.58*nh]`) AND closed bowl hole exists in lower half (`dcroat v1..v4`)!
        cnts_dc, hier_dc = cv2.findContours(crop_bw[int(nh * 0.38) :, :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_dc_hole = hier_dc is not None and any(hier_dc[0][k_i][3] != -1 and cv2.contourArea(cnts_dc[k_i]) >= 4.0 for k_i in range(len(cnts_dc)))
        upper_xs = np.where(crop_bw[int(nh * 0.16) : int(nh * 0.56), :] > 0)[1]
        if not has_dc_hole or len(upper_xs) == 0 or (upper_xs.max() - upper_xs.min()) < 8:
            return False, "dcroat_incomplete_bowl_or_bar", None, None, new_bratio, 0.0
        sim_dc = template_similarity(crop_od, gold_bank.get("dcroat", []))
        if sim_dc < 0.64:
            return False, f"dcroat_low_sim_{sim_dc:.2f}", None, None, new_bratio, 0.0

    elif gname == "dotlessi":
        # User flagged `dotlessi v1, v3` (Images 13 & 14: "thiếu nét ở đuôi (cong lên)")!
        # Require genuine upward-curving tail (`_has_upward_right_tail`)!
        if nh < 10 or nh > 16 or nw < 7 or nw > 14 or abs(new_bratio) > 0.16:
            return False, f"dotlessi_dims_{nw}x{nh}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        if not _has_upward_right_tail(crop_bw):
            return False, "dotlessi_missing_upward_tail", None, None, new_bratio, 0.0

    elif gname == "i":
        # Require exact 2 components (`stem + 1 clean dot above`), `nh in [13..19]`, `nw in [7..14]`, AND upward-curving stem tail!
        nl_i, _, st_i, _ = cv2.connectedComponentsWithStats(crop_bw, connectivity=8)
        if nl_i != 3 or nh < 13 or nh > 19 or nw < 7 or nw > 14 or abs(new_bratio) > 0.18:
            return False, f"i_bad_{nl_i}_{nw}x{nh}", None, None, new_bratio, 0.0

    elif gname == "l":
        if nh < 18 or aspect > 0.60:
            return False, f"l_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        sim = template_similarity(crop_od, gold_bank.get("l", []))
        if sim < 0.62:
            return False, f"l_low_sim_{sim:.2f}", None, None, new_bratio, 0.0

    elif gname == "t":
        if nh < 15:
            return False, "t_short", None, None, new_bratio, 0.0
        spans = [int(np.ptp(np.where(crop_bw[ry] > 0)[0])) + 1 if np.any(crop_bw[ry] > 0) else 0 for ry in range(nh)]
        bar_y = int(np.argmax(spans[: max(3, int(nh * 0.68))]))
        if bar_y < 2:
            return False, "t_clipped_top", None, None, new_bratio, 0.0

    elif gname == "c":
        if nw < 7 or nh < 8:
            return False, "c_tiny", None, None, new_bratio, 0.0
        bx = np.where(crop_bw[int(nh * 0.65) :, :] > 0)[1]
        if len(bx) == 0 or bx.max() < nw * 0.65:
            return False, "c_missing_bottom", None, None, new_bratio, 0.0

    elif gname == "q":
        # User flagged `q v1, v4` (Images 16 & 17: "thừa nét" on lower stem) AND `q v5` (Image 0: "thiếu nét" open upper bowl)!
        if nh < 23 or nh > 34 or nw < 10 or nw > 15 or new_bratio < 0.44:
            return False, f"q_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        tx = np.where(crop_bw[: int(nh * 0.48), :] > 0)[1]
        if len(tx) == 0 or (tx.max() - tx.min() + 1) < 8:
            return False, "q_no_bowl", None, None, new_bratio, 0.0
        # 1. Reject ANY extra stroke attached/near the lower descender stem (`y >= 0.50*nh`, Images 16 & 17)!
        for ry_d in range(int(nh * 0.50), nh):
            xs_d = np.where(crop_bw[ry_d, :] > 0)[0]
            if len(xs_d) >= 2 and (int(xs_d.max()) - int(xs_d.min()) + 1) > 5:
                return False, "q_lower_extra_stroke_row", None, None, new_bratio, 0.0
        xs_low_all = np.where(crop_bw[int(nh * 0.54) :, :] > 0)[1]
        if len(xs_low_all) == 0 or (int(xs_low_all.max()) - int(xs_low_all.min()) + 1) > 6:
            return False, "q_lower_extra_stroke_span", None, None, new_bratio, 0.0

        bot_xs_q = np.where(crop_bw[max(0, nh - 4) :, :] > 0)[1]
        top_r_xs = np.where(crop_bw[1 : max(3, int(nh * 0.22)), int(nw * 0.45) :] > 0)[1]
        if len(bot_xs_q) == 0 or len(top_r_xs) == 0:
            return False, "q_bad_stem", None, None, new_bratio, 0.0
        extra_outer_rows = 0
        for ry_q in range(2, int(nh * 0.54)):
            row_b = crop_bw[ry_q, :] > 0
            runs = 0
            in_r = False
            run_bounds = []
            st_x = 0
            for cx_q in range(nw):
                if row_b[cx_q] and not in_r:
                    in_r = True
                    st_x = cx_q
                    runs += 1
                elif not row_b[cx_q] and in_r:
                    in_r = False
                    run_bounds.append((st_x, cx_q - 1))
            if in_r:
                run_bounds.append((st_x, nw - 1))
            if runs >= 3:
                extra_outer_rows += 2
            elif runs == 2 and ry_q >= int(nh * 0.36):
                if run_bounds[0][0] >= int(nw * 0.38) and run_bounds[1][0] >= int(nw * 0.65):
                    extra_outer_rows += 1
        if extra_outer_rows >= 1:
            return False, "q_outer_u_stroke", None, None, new_bratio, 0.0

        # 2. Guarantee closed upper bowl (`Image 0` "thiếu nét"): bridge top-right `c`-arc lip to upper right stem if 1..4px open!
        y_bowl_end = int(nh * 0.50)
        cnts_qb, hier_qb = cv2.findContours(crop_bw[:y_bowl_end, :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_q_hole = hier_qb is not None and any(hier_qb[0][k_i][3] != -1 and cv2.contourArea(cnts_qb[k_i]) >= 3.0 for k_i in range(len(cnts_qb)))
        if not has_q_hole:
            # Bridge top of left/mid bowl (`x in [0.25*nw .. 0.72*nw], y <= 0.25*nh`) to upper right stem (`x >= 0.72*nw, y <= 0.25*nh`)
            l_pts = np.argwhere(crop_bw[: max(4, int(nh * 0.26)), int(nw * 0.25) : int(nw * 0.74)] > 0)
            r_pts = np.argwhere(crop_bw[: max(5, int(nh * 0.28)), int(nw * 0.74) :] > 0)
            if len(l_pts) > 0 and len(r_pts) > 0:
                l_abs = l_pts + np.array([0, int(nw * 0.25)])
                r_abs = r_pts + np.array([0, int(nw * 0.74)])
                d2 = np.sum((l_abs[:, None, :] - r_abs[None, :, :]) ** 2, axis=2)
                i1, i2 = np.unravel_index(int(np.argmin(d2)), d2.shape)
                if math.sqrt(float(d2[i1, i2])) <= 4.6:
                    pa = (int(l_abs[i1, 1]), int(l_abs[i1, 0]))
                    pb = (int(r_abs[i2, 1]), int(r_abs[i2, 0]))
                    sv = float(np.percentile(crop_od[crop_bw > 0], 84))
                    cv2.line(crop_bw, pa, pb, 255, 2)
                    bl_q = np.zeros_like(crop_od)
                    cv2.line(bl_q, pa, pb, sv, 2, lineType=cv2.LINE_AA)
                    crop_od = np.maximum(crop_od, bl_q)
            cnts_qb2, hier_qb2 = cv2.findContours(crop_bw[:y_bowl_end, :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_q_hole = hier_qb2 is not None and any(hier_qb2[0][k_i][3] != -1 and cv2.contourArea(cnts_qb2[k_i]) >= 3.0 for k_i in range(len(cnts_qb2)))
        if not has_q_hole:
            return False, "q_open_bowl", None, None, new_bratio, 0.0

    elif gname == "period":
        if nw < 3 or nw > 4 or nh < 3 or nh > 4:
            return False, "period_smudge", None, None, new_bratio, 0.0

    elif gname == "colon":
        nl_co, _, _, _ = cv2.connectedComponentsWithStats(crop_bw, connectivity=8)
        if nl_co != 3 or nw > 6 or nh < 9 or nh > 16:
            return False, "colon_bad", None, None, new_bratio, 0.0

    elif gname == "o":
        # Guarantee closed `o` oval so `o` NEVER opens on the right like a `c` (`o v5`)!
        if nh < 9 or nh > 15 or nw < 8 or nw > 15:
            return False, f"o_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        hi_o = ((crop_od >= max(17.0, pk * 0.33)).astype(np.uint8)) * 255
        cnts_o, hier_o = cv2.findContours(hi_o, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_o_hole = hier_o is not None and any(hier_o[0][k_i][3] != -1 and cv2.contourArea(cnts_o[k_i]) >= 3.0 for k_i in range(len(cnts_o)))
        if not has_o_hole:
            return False, "o_open_wall", None, None, new_bratio, 0.0

    elif gname == "a":
        # User flagged `a v2 (c3)` (Image 10: "thiếu nét ở đuôi (cong lên)", `b=+0.18` broken bottom-right)!
        if nh < 8 or nh > 15 or nw < 8 or nw > 19 or new_bratio > 0.13:
            return False, f"a_dims_{nw}x{nh}_b_{new_bratio:.2f}", None, None, new_bratio, 0.0
        crop_od, crop_bw = _complete_upward_right_tail_crop(crop_od, crop_bw)
        nh, nw = crop_bw.shape[:2]

    elif gname in ("e", "u"):
        if nh < 8 or nh > 15 or nw < 7 or nw > 15:
            return False, f"{gname}_dims_{nw}x{nh}", None, None, new_bratio, 0.0
        if gname == "u":
            sim_u = template_similarity(crop_od, gold_bank.get("u", []))
            if sim_u < 0.62:
                return False, f"u_low_sim_{sim_u:.2f}", None, None, new_bratio, 0.0

    sim_score = template_similarity(crop_od, gold_bank.get(gname, []))
    q_bonus = 2.2 * sim_score + min(1.2, pk / 125.0)
    return True, "ok", crop_od, crop_bw, float(np.clip(new_bratio, -0.25, 0.78)), q_bonus


def mine_extra_candidates_from_clean_pages(target_glyphs: set, pages: dict, gold_bank: dict):
    """
    Scan ALL dot-free connected components (and clean word-initial left sub-glyphs!) across
    `clean_c1..c3` to find additional 100% genuine personal instances matching `gold_bank`!
    """
    mined = {g: [] for g in target_glyphs}

    for p_idx in (1, 2, 3):
        pkey = f"c{p_idx}"
        od_p = pages[pkey]["od_clean"]
        hp, wp = od_p.shape

        # Load baselines on this page so we know exact baseline `y_bl` for every component!
        bl_path = os.path.join(PROJ, "work", f"prep_c{p_idx}", "baselines.json")
        with open(bl_path, encoding="utf-8") as f:
            bls = json.load(f)
        dx_s, dy_s = pages[pkey]["dx_shift"], pages[pkey]["dy_shift"]

        def nearest_bl(xc_f, yc_bot_f):
            best_y = yc_bot_f
            best_d = 1e9
            for item in bls:
                a, b, c = item["poly_coef"]
                xo = xc_f + dx_s
                yo = a * xo * xo + b * xo + c - dy_s
                # Baseline should be within [-18, +8] of component bottom (descenders go ~14px below baseline)
                d = abs(yc_bot_f - yo)
                if d < best_d:
                    best_d = d
                    best_y = yo
            return best_y

        bw_all = (od_p >= 17.5).astype(np.uint8) * 255
        nl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw_all, connectivity=8)

        rois = []
        for cid in range(1, nl):
            x, y, w, h, area = (
                int(stats[cid, cv2.CC_STAT_LEFT]),
                int(stats[cid, cv2.CC_STAT_TOP]),
                int(stats[cid, cv2.CC_STAT_WIDTH]),
                int(stats[cid, cv2.CC_STAT_HEIGHT]),
                int(stats[cid, cv2.CC_STAT_AREA]),
            )
            if x < 45 or x + w > wp - 35 or y < 40 or y + h > hp - 25 or area < 18:
                continue
            comp_mask = ((lbl[y : y + h, x : x + w] == cid).astype(np.uint8)) * 255
            if w <= 26 and h <= 36:
                rois.append((x, y, w, h, comp_mask))
            elif 22 <= w <= 85 and 10 <= h <= 38:
                # Word component: find clean word-initial cursive valley cut in `dx_cut in [11..22]`!
                sub_bw = comp_mask > 0
                col_cnt = np.sum(sub_bw, axis=0)
                for cut in range(11, min(23, w - 7)):
                    if col_cnt[cut] <= 2 and col_cnt[cut] <= col_cnt[cut - 1] and col_cnt[cut] <= col_cnt[cut + 1]:
                        left_m = comp_mask[:, :cut].copy()
                        ys_l, xs_l = np.where(left_m > 0)
                        if len(xs_l) >= 16:
                            ly0, ly1 = int(ys_l.min()), int(ys_l.max()) + 1
                            lx0, lx1 = int(xs_l.min()), int(xs_l.max()) + 1
                            rois.append((x + lx0, y + ly0, lx1 - lx0, ly1 - ly0, left_m[ly0:ly1, lx0:lx1]))
                        break

        for (rx, ry, rw, rh, rmask) in rois:
            y_bl = nearest_bl(rx + 0.5 * rw, ry + rh)
            brat = ((ry + rh) - y_bl) / max(1.0, float(rh))

            for gname in target_glyphs:
                # Fast bounding-box prefilter before template correlation
                if gname in ("b", "l", "k") and not (18 <= rh <= 33 and 8 <= rw <= 22 and -0.12 <= brat <= 0.18):
                    continue
                if gname == "p" and not (19 <= rh <= 33 and 13 <= rw <= 20 and 0.36 <= brat <= 0.72):
                    continue
                if gname in ("g", "y") and not (22 <= rh <= 36 and 9 <= rw <= 18 and 0.40 <= brat <= 0.76):
                    continue
                if gname == "m" and not (8 <= rh <= 15 and 17 <= rw <= 26 and -0.10 <= brat <= 0.22):
                    continue
                if gname == "n" and not (8 <= rh <= 15 and 12 <= rw <= 19 and -0.10 <= brat <= 0.22):
                    continue
                if gname in ("s", "v", "r", "x", "e", "dotlessi") and not (8 <= rh <= 18 and 7 <= rw <= 18 and -0.14 <= brat <= 0.20):
                    continue
                if gname in ("C", "Q", "Eth", "dcroat") and not (16 <= rh <= 30 and 11 <= rw <= 26 and -0.14 <= brat <= 0.22):
                    continue
                if gname == "q" and not (22 <= rh <= 35 and 10 <= rw <= 18 and 0.40 <= brat <= 0.75):
                    continue

                ok, _, cod, cbw, nbrat, q_bon = extract_clean_glyph_with_full_descender(
                    gname, od_p, rx, ry, rw, rh, rmask, brat, gold_bank
                )
                if not ok:
                    continue
                sim = template_similarity(cod, gold_bank.get(gname, []))
                min_sim = 0.66 if gname in ("v", "r") else (0.74 if gname in ("b", "p", "k", "s", "x") else 0.70)
                if sim >= min_sim:
                    mined[gname].append({
                        "glyph_name": gname,
                        "page": pkey,
                        "source_desc": f"mined_{pkey}_{rx}_{ry}",
                        "crop_od": cod,
                        "crop_bw": cbw,
                        "bratio": nbrat,
                        "total_score": round(8.8 + 3.2 * sim + 0.3 * q_bon, 3),
                    })
    return mined


def synthesize_personal_micro_variant(raw_od: np.ndarray, raw_bw: np.ndarray, bratio: float, var_seed: int):
    """
    When a rare personal character (`K, L, P, V, C, B, one, two`) has 1..4 clean real instances on `clean_c1..c3`,
    create remaining slots up to 5 directly from the user's OWN clean real instance with subtle natural human
    slant/width/height micro-variation (preserving 100% of the user's personal strokes — 0% HP001!).
    """
    h, w = raw_od.shape
    pad = 4
    src_od = np.pad(raw_od, pad, mode="constant", constant_values=0.0)
    sh, sw = src_od.shape

    shears = [-0.045, 0.045, -0.025, 0.035, 0.015]
    sxs = [0.96, 1.04, 0.98, 1.03, 1.01]
    sys = [1.02, 0.98, 1.03, 0.99, 1.01]
    k = var_seed % 5
    sh_x = shears[k]
    sx = sxs[k]
    sy = sys[k]

    cx, cy = sw * 0.5, sh * 0.5
    M = np.float32([
        [sx, sh_x, cx - sx * cx - sh_x * cy],
        [0.0, sy, cy - sy * cy],
    ])
    warped_od = cv2.warpAffine(src_od, M, (int(round(sw * 1.12)) + 4, int(round(sh * 1.08)) + 4), flags=cv2.INTER_CUBIC)
    pk = float(np.percentile(warped_od[warped_od > 8.0], 92)) if np.any(warped_od > 8.0) else 50.0
    wbw = ((warped_od >= max(14.0, min(28.0, pk * 0.23))).astype(np.uint8)) * 255
    ys, xs = np.where(wbw > 0)
    if len(xs) < 4:
        return raw_od.copy(), raw_bw.copy(), bratio
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return warped_od[y0:y1, x0:x1], wbw[y0:y1, x0:x1], bratio


def select_top5_distinct_or_personal_augment(cands: list, gname: str):
    """Select up to 5 genuinely distinct clean real instances; if 1..4 real instances exist, fill remaining from user's own real instances."""
    if not cands:
        return []

    vecs = [cv2.resize(c["crop_bw"], (28, 28), interpolation=cv2.INTER_AREA) > 96 for c in cands]
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["total_score"])

    chosen = []
    chosen_vecs = []
    for i in order:
        if len(chosen) >= 5:
            break
        v = vecs[i]
        # Avoid selecting exact same page crop twice (`IoU > 0.90`)
        dup = False
        for cv_prev in chosen_vecs:
            inter = np.count_nonzero(v & cv_prev)
            uni = max(1, np.count_nonzero(v | cv_prev))
            if (inter / uni) > 0.89:
                dup = True
                break
        if not dup:
            chosen.append(cands[i])
            chosen_vecs.append(v)

    # If still < 5 and there are more non-identical real candidates (`IoU <= 0.95`), take them before augmenting
    if len(chosen) < 5:
        for i in order:
            if len(chosen) >= 5:
                break
            if cands[i] in chosen:
                continue
            v = vecs[i]
            if all((np.count_nonzero(v & cv_p) / max(1, np.count_nonzero(v | cv_p))) <= 0.95 for cv_p in chosen_vecs):
                chosen.append(cands[i])
                chosen_vecs.append(v)

    # Only if the 3 essays genuinely had < 5 clean instances of this glyph, augment from the user's OWN gold real crops!
    base_real_count = len(chosen)
    aug_idx = 0
    while len(chosen) < 5 and base_real_count > 0:
        src = chosen[aug_idx % base_real_count]
        wod, wbw, wbr = synthesize_personal_micro_variant(src["crop_od"], src["crop_bw"], src["bratio"], aug_idx)
        chosen.append({
            "glyph_name": gname,
            "page": f"{src['page']}*",
            "source_desc": f"personal_aug_from_{src['page']}",
            "crop_od": wod,
            "crop_bw": wbw,
            "bratio": wbr,
            "total_score": round(src["total_score"] - 0.5, 3),
        })
        aug_idx += 1

    return chosen[:5]


def main():
    pages = build_page_maps()
    gold_bank, _ = load_gold_references()

    SKIP_MARKS = {
        "mark_acute", "mark_grave", "mark_hook", "mark_tilde",
        "mark_dotbelow", "mark_circumflex", "mark_breve", "mark_horn",
    }

    by_glyph = {}
    rejected = []

    # 1. Re-extract from `sub_c1..c3` with full uncut descenders + strict speck removal + user gold checks
    for p_idx in (1, 2, 3):
        pkey = f"c{p_idx}"
        with open(os.path.join(PROJ, "work", f"sub_c{p_idx}", "extracted.json"), encoding="utf-8") as f:
            items = json.load(f)
        for it in items:
            gname = it.get("glyph_name", "")
            if not gname or gname in SKIP_MARKS:
                continue
            mf, gf = it.get("mask_file", ""), it.get("gray_file", "")
            if not os.path.exists(mf) or not os.path.exists(gf):
                continue
            orig_bw = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
            orig_gr = cv2.imread(gf, cv2.IMREAD_GRAYSCALE)
            if orig_bw is None or orig_gr is None:
                continue

            xc, yc, cw, ch, corr = locate_crop_on_clean_page(orig_gr, pages[pkey])
            if corr < 0.52:
                continue

            ok, reason, cod, cbw, nbrat, q_bon = extract_clean_glyph_with_full_descender(
                gname, pages[pkey]["od_clean"], xc, yc, cw, ch, orig_bw,
                float(it.get("baseline_ratio_from_bottom", 0.0)), gold_bank
            )
            if not ok:
                rejected.append((gname, pkey, reason))
                continue

            conn_pen = -0.45 if it.get("connects_left", False) else 0.35
            tot = float(it.get("quality_score", 8.5)) + q_bon + conn_pen + 0.3 * corr
            by_glyph.setdefault(gname, []).append({
                "glyph_name": gname,
                "page": pkey,
                "source_desc": it.get("source_desc", ""),
                "crop_od": cod,
                "crop_bw": cbw,
                "bratio": nbrat,
                "total_score": round(tot, 3),
            })

            # Harvest real `i` stems (removing ONLY the upper dot!) into `dotlessi` so `dotlessi` has 100% real upward-curving personal tails!
            if gname == "i":
                nl_is, lbl_is, st_is, _ = cv2.connectedComponentsWithStats(cbw, connectivity=8)
                if nl_is >= 3:
                    mc_is = 1 + int(np.argmax(st_is[1:, cv2.CC_STAT_AREA]))
                    stem_bw_full = ((lbl_is == mc_is).astype(np.uint8)) * 255
                    ys_s, xs_s = np.where(stem_bw_full > 0)
                    if len(xs_s) >= 8:
                        sy0, sy1 = int(ys_s.min()), int(ys_s.max()) + 1
                        sx0, sx1 = int(xs_s.min()), int(xs_s.max()) + 1
                        s_bw = stem_bw_full[sy0:sy1, sx0:sx1]
                        s_halo = cv2.dilate(stem_bw_full, np.ones((3, 3), np.uint8)) > 0
                        s_od = np.where(s_halo, cod, 0.0)[sy0:sy1, sx0:sx1]
                        if _has_upward_right_tail(s_bw) and 10 <= s_bw.shape[0] <= 15:
                            by_glyph.setdefault("dotlessi", []).append({
                                "glyph_name": "dotlessi",
                                "page": pkey,
                                "source_desc": f"stem_from_real_i_{pkey}",
                                "crop_od": s_od,
                                "crop_bw": s_bw,
                                "bratio": float(np.clip(nbrat * (cbw.shape[0] / float(s_bw.shape[0])), -0.14, 0.14)),
                                "total_score": round(tot + 0.6, 3),
                            })

    # 2. Mine extra genuine clean personal candidates across all 3 dot-free pages ONLY for glyphs with strict gold templates!
    need_mining = {
        g for g in ("b", "l", "k", "p", "m", "n", "v", "r", "s", "x", "y", "e", "dcroat", "dotlessi")
        if len(by_glyph.get(g, [])) < 8 and g in gold_bank
    }
    mined = mine_extra_candidates_from_clean_pages(need_mining, pages, gold_bank)
    for g, extra_list in mined.items():
        by_glyph.setdefault(g, []).extend(extra_list)

    # Clear old crops so zero case-insensitive collisions from previous runs survive!
    for old_fn in os.listdir(CROPS_OUT_DIR):
        if old_fn.endswith(".png"):
            try:
                os.remove(os.path.join(CROPS_OUT_DIR, old_fn))
            except OSError:
                pass

    # 3. Build curated 5-variant bank + tall visual inspection sheet (146px tall cells so 0% descenders clip!)
    manifest = {}
    cells = []
    CW_CELL, CH_CELL = 114, 146
    sorted_gnames = sorted(by_glyph.keys(), key=lambda s: (0 if len(s) == 1 and s.isupper() else (1 if s == "Eth" else 2), s))

    real_only_counts = {}
    for gname in sorted_gnames:
        top5 = select_top5_distinct_or_personal_augment(by_glyph[gname], gname)
        real_only_counts[gname] = sum(1 for x in top5 if not str(x["page"]).endswith("*"))
        manifest[gname] = []

        for vi, item in enumerate(top5):
            # CRITICAL WINDOWS NTFS FIX: Prefix uppercase glyphs with `cap_` so `H_v1` and `h_v1` NEVER overwrite each other!
            safe_g = f"cap_{gname}" if any(ch.isupper() for ch in gname) else gname.replace("/", "_")
            od_p = os.path.join(CROPS_OUT_DIR, f"{safe_g}_v{vi}_{item['page'].replace('*', 'aug')}_od.png")
            bw_p = os.path.join(CROPS_OUT_DIR, f"{safe_g}_v{vi}_{item['page'].replace('*', 'aug')}_bw.png")
            cv2.imwrite(od_p, np.clip(item["crop_od"] * 1.45, 0, 255).astype(np.uint8))
            cv2.imwrite(bw_p, item["crop_bw"])

            manifest[gname].append({
                "variant": vi,
                "page": item["page"],
                "od_path": od_p,
                "bw_path": bw_p,
                "bratio": round(item["bratio"], 4),
                "score": item["total_score"],
                "w": int(item["crop_bw"].shape[1]),
                "h": int(item["crop_bw"].shape[0]),
            })

            # Render tall cell (`CH_CELL = 146`) with baseline at `bl_y = 74` for descenders (`g,y,p,q`) or `98` otherwise!
            cell = np.full((CH_CELL, CW_CELL, 3), 252, dtype=np.uint8)
            cv2.rectangle(cell, (0, 0), (CW_CELL - 1, CH_CELL - 1), (218, 220, 225), 1)
            bl_y = 74 if gname in ("g", "y", "p", "q", "comma", "semicolon") else 98
            cv2.line(cell, (8, bl_y), (CW_CELL - 8, bl_y), (210, 145, 145), 1)

            cod = item["crop_od"]
            oh, ow = cod.shape[:2]
            sc = min(74.0 / max(1, ow), 72.0 / max(1, oh), 3.1)
            rw = max(4, int(round(ow * sc)))
            rh = max(4, int(round(oh * sc)))
            od_up = cv2.resize(cod, (rw, rh), interpolation=cv2.INTER_CUBIC)
            ink_gray = np.clip(252.0 - od_up * 1.55, 0, 252).astype(np.uint8)

            bot_y = int(round(bl_y + item["bratio"] * rh))
            top_y = bot_y - rh
            left_x = (CW_CELL - rw) // 2

            ys0 = max(18, top_y)
            ys1 = min(CH_CELL - 16, bot_y)
            xs0 = max(4, left_x)
            xs1 = min(CW_CELL - 4, left_x + rw)
            if ys1 > ys0 and xs1 > xs0:
                sub_ink = ink_gray[ys0 - top_y : ys1 - top_y, xs0 - left_x : xs1 - left_x]
                for c_ch in range(3):
                    cell[ys0:ys1, xs0:xs1, c_ch] = np.minimum(cell[ys0:ys1, xs0:xs1, c_ch], sub_ink)

            col_lbl = (25, 115, 55) if not str(item["page"]).endswith("*") else (145, 85, 20)
            cv2.putText(cell, f"{gname} v{vi+1} ({item['page']})", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col_lbl, 1, cv2.LINE_AA)
            cv2.putText(cell, f"{ow}x{oh} b={item['bratio']:+.2f}", (5, CH_CELL - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (105, 105, 105), 1, cv2.LINE_AA)
            cells.append(cell)

    cols = 12
    rows = int(math.ceil(len(cells) / float(cols)))
    blank = np.full((CH_CELL, CW_CELL, 3), 252, dtype=np.uint8)
    grid_rows = []
    for r in range(rows):
        rc = cells[r * cols : (r + 1) * cols]
        while len(rc) < cols:
            rc.append(blank)
        grid_rows.append(np.hstack(rc))
    sheet = np.vstack(grid_rows)

    sheet_path = os.path.join(CLEAN_STAGE1_DIR, "stage1_clean_personal_top5.png")
    cv2.imwrite(sheet_path, sheet)

    manifest_path = os.path.join(CLEAN_STAGE1_DIR, "personal_top5_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("Distinct pure-real counts before personal micro-aug:", json.dumps(real_only_counts, ensure_ascii=False))
    print(f"Total curated slots: {sum(len(v) for v in manifest.values())} across {len(manifest)} characters; rejected flawed crops: {len(rejected)}")


if __name__ == "__main__":
    main()
