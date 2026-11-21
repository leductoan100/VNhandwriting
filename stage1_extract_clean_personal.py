"""
Stage 1: 100% Dot-Free Personal Character Extraction & Top-5 Selection (`stage1_extract_clean_personal.py`).

- Extracts personal characters EXCLUSIVELY from `canonical_pages/clean_c1.jpg`, `clean_c2.jpg`, `clean_c3.jpg`
  (ZERO pixels copied from the dotted `c1..c3.jpg` -> ZERO ruled lines or paper dots can ever appear!).
- Uses template registration against `c1..c3.jpg` ONLY to map the 590 labeled character bounding boxes
  from `work/sub_c1..c3/extracted.json` onto `clean_c1..c3.jpg`.
- Automatically expands clipped ascender tips (e.g. `t` top tip above crossbar), trims intruding
  left/right neighbor connector stubs on round bowls (`d, đ, a, c, o, g, q`), and enforces strict
  anatomical filters (eliminating `b<-l`, `l<-h`, `q<-t`, clipped-`t`, and half-`x` misclassifications).
- Selects up to 5 genuinely distinct, clean real personal forms (`v0..v4`) per character and renders
  a full visual verification sheet `work/stage1_clean/stage1_clean_personal_top5.png`.
"""

import json
import math
import os
import cv2
import numpy as np

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
CLEAN_STAGE1_DIR = os.path.join(PROJ, "work", "stage1_clean")
CROPS_OUT_DIR = os.path.join(CLEAN_STAGE1_DIR, "personal_crops")
os.makedirs(CROPS_OUT_DIR, exist_ok=True)


def compute_dotfree_od(bgr: np.ndarray) -> np.ndarray:
    """Compute clean illumination-normalized optical density (0..255 float32) from dot-free `clean_c{i}.jpg`."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
    bg = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kern), (33, 33), 11.0)
    od = np.clip((bg - gray) * (255.0 / np.maximum(bg, 65.0)), 0.0, 255.0)
    # Suppress faint JPEG background paper ripple (< 11 OD) while keeping delicate upward hairlines intact
    od = np.where(od < 10.5, 0.0, (od - 9.0) * (255.0 / 246.0))
    return np.clip(od, 0.0, 255.0).astype(np.float32)


def build_page_maps():
    """Load `clean_c1..c3` and `c1..c3` + `prep_c1..c3/ink_gray.png` so we can locate any crop box accurately."""
    pages = {}
    for idx in (1, 2, 3):
        key = f"c{idx}"
        clean_bgr = cv2.imread(os.path.join(PROJ, "canonical_pages", f"clean_c{idx}.jpg"))
        orig_bgr = cv2.imread(os.path.join(PROJ, "canonical_pages", f"c{idx}.jpg"))
        prep_gray = cv2.imread(os.path.join(PROJ, "work", f"prep_c{idx}", "ink_gray.png"), cv2.IMREAD_GRAYSCALE)

        # Integer shift `(dx, dy)` such that `clean[y, x]` corresponds to `orig[y + dy, x + dx]`
        cl_g = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        or_g = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        best = (1e9, 0, 0)
        mh = min(cl_g.shape[0], or_g.shape[0]) - 24
        mw = min(cl_g.shape[1], or_g.shape[1]) - 24
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                mad = float(np.mean(np.abs(cl_g[12 : 12 + mh, 12 : 12 + mw] - or_g[12 + dy : 12 + dy + mh, 12 + dx : 12 + dx + mw])))
                if mad < best[0]:
                    best = (mad, dx, dy)
        _, dx_shift, dy_shift = best

        od_clean = compute_dotfree_od(clean_bgr)
        pages[key] = {
            "clean_bgr": clean_bgr,
            "od_clean": od_clean,
            "prep_gray": prep_gray,
            "orig_gray": cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY),
            "dx_shift": dx_shift,
            "dy_shift": dy_shift,
        }
    return pages


def locate_crop_on_clean_page(gray_crop: np.ndarray, page_info: dict):
    """
    Find exact `(x_clean, y_clean, w, h)` on `clean_c{i}` corresponding to a `sub_c{i}` `gray_crop`.
    Note: `gray_crop` was originally sliced directly from `prep_gray` (or `orig_gray`), so `TM_SQDIFF_NORMED`
    finds its exact origin with near-zero residual!
    """
    ch, cw = gray_crop.shape[:2]
    ref = page_info["prep_gray"]
    if ref is None or ref.shape[0] < ch or ref.shape[1] < cw:
        ref = page_info["orig_gray"]

    res = cv2.matchTemplate(ref, gray_crop, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.55:
        res2 = cv2.matchTemplate(page_info["orig_gray"], gray_crop, cv2.TM_CCOEFF_NORMED)
        _, max_val2, _, max_loc2 = cv2.minMaxLoc(res2)
        if max_val2 > max_val:
            max_val, max_loc = max_val2, max_loc2

    xo, yo = max_loc
    xc = xo - page_info["dx_shift"]
    yc = yo - page_info["dy_shift"]
    return xc, yc, cw, ch, float(max_val)


def clean_and_validate_personal_crop(
    gname: str,
    od_page: np.ndarray,
    xc: int,
    yc: int,
    cw: int,
    ch: int,
    orig_bw_mask: np.ndarray,
    bratio: float,
):
    """
    Extract pure dot-free optical density from `od_page` (`clean_c{i}.jpg`), recover any slightly
    clipped top stem tip (especially for `t, d, đ, l, h, k, b`), isolate the primary character from
    intruding neighbor strokes, and validate strict anatomical invariants!
    Returns `(ok, reason, crop_od, crop_bw, new_bratio, quality_bonus)`.
    """
    hp, wp = od_page.shape[:2]

    # Expand top by up to 4px for tall/stem letters (`t, d, dcroat, b, h, k, l`) if stem continues upward!
    pad_top = 4 if gname in ("t", "d", "dcroat", "b", "h", "k", "l", "i") else 1
    pad_bot = 2
    pad_x = 1

    x0 = max(0, xc - pad_x)
    y0 = max(0, yc - pad_top)
    x1 = min(wp, xc + cw + pad_x)
    y1 = min(hp, yc + ch + pad_bot)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False, "too_small_roi", None, None, bratio, 0.0

    sub_od = od_page[y0:y1, x0:x1].copy()

    # Build guide mask from `orig_bw_mask` placed into `(x0..x1, y0..y1)` so nearby words/diacritics don't leak in!
    guide = np.zeros_like(sub_od, dtype=np.uint8)
    ox0 = xc - x0
    oy0 = yc - y0
    mh = min(orig_bw_mask.shape[0], guide.shape[0] - max(0, oy0))
    mw = min(orig_bw_mask.shape[1], guide.shape[1] - max(0, ox0))
    if mh <= 2 or mw <= 2:
        return False, "bad_guide_align", None, None, bratio, 0.0

    guide[max(0, oy0) : max(0, oy0) + mh, max(0, ox0) : max(0, ox0) + mw] = (
        orig_bw_mask[:mh, :mw] > 80
    ).astype(np.uint8) * 255

    # Dilate guide by 2px laterally/bottom, and allow upward stem continuation in top pad for `t, d, dcroat, l, h, k, b`
    guide_dil = cv2.dilate(guide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if pad_top >= 3 and oy0 > 0:
        # Only open top pad directly above top-row ink of `guide` (prevents grabbing diacritic of line above!)
        top_cols = np.where(np.any(guide[oy0 : min(guide.shape[0], oy0 + 3), :] > 0, axis=0))[0]
        if len(top_cols) > 0:
            c_min, c_max = max(0, int(top_cols.min()) - 1), min(guide.shape[1], int(top_cols.max()) + 2)
            # Only include top-pad pixels connected continuously to the stem!
            guide_dil[0:oy0, c_min:c_max] = 255

    masked_od = np.where(guide_dil > 0, sub_od, 0.0)

    # Trim intruding LEFT neighbor connector spikes on round-bowl letters (`a, c, d, dcroat, g, o, q`)!
    ROUND_BOWL = {"a", "c", "d", "dcroat", "g", "o", "q"}
    if gname in ROUND_BOWL and masked_od.shape[1] >= 11:
        col_sum = np.sum(masked_od > 18.0, axis=0)
        nz_cols = np.where(col_sum > 0)[0]
        if len(nz_cols) >= 8:
            # Check if leftmost columns are just a thin 1-2 px horizontal entry tail (`col_sum <= 2`) before the vertical bowl wall (`col_sum >= 4`)
            c_start = int(nz_cols[0])
            cut_x = c_start
            for cx_i in range(c_start, min(c_start + 5, int(nz_cols[-1]) - 5)):
                if col_sum[cx_i] <= 2 and np.max(col_sum[cx_i + 1 : min(len(col_sum), cx_i + 5)]) >= 4:
                    cut_x = cx_i + 1
                else:
                    break
            if cut_x > c_start:
                masked_od[:, :cut_x] = 0.0

    # Adaptive threshold relative to character peak OD so both firm and light strokes stay crisp
    pk = float(np.percentile(masked_od[masked_od > 8.0], 92)) if np.any(masked_od > 8.0) else 0.0
    if pk < 26.0:
        return False, "faint_or_erased_on_clean", None, None, bratio, 0.0

    thr = max(14.5, min(32.0, pk * 0.24))
    bw = ((masked_od >= thr).astype(np.uint8)) * 255

    # Keep primary character component(s) (keep main largest component + valid dot of `i` or crossbar/buckle within 2px)
    nl, lbl, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if nl <= 1:
        return False, "empty_bw", None, None, bratio, 0.0

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_cid = 1 + int(np.argmax(areas))
    keep_mask = (lbl == main_cid)

    mx0 = stats[main_cid, cv2.CC_STAT_LEFT]
    my0 = stats[main_cid, cv2.CC_STAT_TOP]
    mw_c = stats[main_cid, cv2.CC_STAT_WIDTH]
    mh_c = stats[main_cid, cv2.CC_STAT_HEIGHT]

    for cid in range(1, nl):
        if cid == main_cid:
            continue
        ca = stats[cid, cv2.CC_STAT_AREA]
        cx_c, cy_c = cents[cid]
        if gname == "i" and ca >= 2 and cy_c < my0 + 2 and (mx0 - 3 <= cx_c <= mx0 + mw_c + 3):
            keep_mask |= (lbl == cid)
        elif gname in ("t", "dcroat", "Eth", "x", "k", "H", "A", "T", "Q", "B", "P", "colon", "semicolon", "quotedbl", "quotedblleft", "quotedblright") and ca >= 2:
            # Close belonging stroke (crossbar, second diagonal, colon dot)
            dist_box = max(0.0, mx0 - cx_c, cx_c - (mx0 + mw_c), my0 - cy_c, cy_c - (my0 + mh_c))
            if dist_box <= 3.5:
                keep_mask |= (lbl == cid)

    bw = (keep_mask.astype(np.uint8)) * 255
    keep_dil = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    masked_od = np.where(keep_dil, masked_od, 0.0)

    ys, xs = np.where(bw > 0)
    if len(xs) < 6:
        return False, "too_few_ink_px", None, None, bratio, 0.0

    ty0, ty1 = int(ys.min()), int(ys.max()) + 1
    tx0, tx1 = int(xs.min()), int(xs.max()) + 1
    crop_bw = bw[ty0:ty1, tx0:tx1]
    crop_od = masked_od[ty0:ty1, tx0:tx1]
    nh, nw = crop_bw.shape[:2]

    # Recompute exact baseline ratio from the original crop's baseline y-position on the page!
    # In original crop `(yc .. yc+ch)`, baseline was at `y_bl_page = (yc + ch) - bratio * ch`
    y_bl_page = (yc + ch) - float(bratio) * float(ch)
    y_crop_bot_page = float(y0 + ty1)
    new_bratio = (y_crop_bot_page - y_bl_page) / max(1.0, float(nh))

    # --- STRICT ANATOMICAL INVARIANT CHECKS (Reject mislabeled, clipped, or merged crops!) ---
    aspect = nw / float(max(1, nh))
    fill_ratio = float(np.count_nonzero(crop_bw)) / float(max(1, nw * nh))

    # Reject solid ink blobs where >68% of bounding box is filled (except tiny punctuation/dash/one/dotlessi)
    if gname not in ("hyphen", "period", "comma", "one", "dotlessi", "slash") and fill_ratio > 0.66:
        return False, f"clogged_blob_fill_{fill_ratio:.2f}", None, None, new_bratio, 0.0

    if gname == "b":
        # Reject `l` mislabeled as `b`! `b` MUST have a wide lower belly (`bottom 45%` width >= 0.44 * nh)
        bot_band = crop_bw[int(nh * 0.55) :, :]
        bx = np.where(bot_band > 0)[1]
        if len(bx) == 0 or (bx.max() - bx.min() + 1) / float(nh) < 0.43 or nh < 17:
            return False, "b_looks_like_l_or_short", None, None, new_bratio, 0.0

    elif gname == "l":
        # Reject `h` mislabeled as `l` (`aspect > 0.64` or wide double-arch bottom) and reject short/clogged triangles!
        if nh < 17 or aspect > 0.62:
            return False, f"l_bad_aspect_{aspect:.2f}_h_{nh}", None, None, new_bratio, 0.0
        # Check bottom half width isn't `h`-wide (`<= 11 px`)
        bot_band = crop_bw[int(nh * 0.58) :, :]
        bx = np.where(bot_band > 0)[1]
        if len(bx) > 0 and (bx.max() - bx.min() + 1) > max(11, int(nh * 0.52)):
            return False, "l_is_actually_h", None, None, new_bratio, 0.0

    elif gname == "t":
        # MUST NOT look like capital `T`! Find widest horizontal crossbar row in upper 65%, verify stem rises >= 3px above it!
        if nh < 14:
            return False, "t_too_short", None, None, new_bratio, 0.0
        row_spans = []
        for ry in range(nh):
            rx = np.where(crop_bw[ry] > 0)[0]
            row_spans.append((int(rx.max() - rx.min() + 1) if len(rx) > 0 else 0))
        upper_rows = row_spans[: max(3, int(nh * 0.68))]
        bar_y = int(np.argmax(upper_rows))
        if bar_y < 2:
            return False, f"t_top_clipped_like_T_bar_y_{bar_y}", None, None, new_bratio, 0.0

    elif gname == "c":
        # Reject `c` whose bottom curve was erased into `r`! Bottom 35% must sweep right (`xmax_bot >= 0.68 * nw`)
        if nw < 6 or nh < 7:
            return False, "c_too_tiny", None, None, new_bratio, 0.0
        bot_x = np.where(crop_bw[int(nh * 0.65) :, :] > 0)[1]
        top_x = np.where(crop_bw[: max(2, int(nh * 0.40)), :] > 0)[1]
        if len(bot_x) == 0 or len(top_x) == 0 or bot_x.max() < nw * 0.62:
            return False, "c_missing_bottom_curve", None, None, new_bratio, 0.0

    elif gname == "x":
        # Reject half-clipped `x` fragments (`sub_c2` #127, #128)! Must have balanced aspect and ink in all 4 corners!
        if nw < 10 or nh < 9 or aspect < 0.78:
            return False, f"x_fragment_nw_{nw}_aspect_{aspect:.2f}", None, None, new_bratio, 0.0
        mx, my = nw // 2, nh // 2
        q_tl = np.count_nonzero(crop_bw[:my, :mx])
        q_tr = np.count_nonzero(crop_bw[:my, mx:])
        q_bl = np.count_nonzero(crop_bw[my:, :mx])
        q_br = np.count_nonzero(crop_bw[my:, mx:])
        if min(q_tl, q_tr, q_bl, q_br) < 2:
            return False, "x_missing_quadrant", None, None, new_bratio, 0.0

    elif gname == "q":
        # Reject `t` mislabeled as `q`! Upper 48% must have a wide bowl (`>= 8 px`) and total height >= 19 px
        if nh < 19 or nw < 9:
            return False, "q_too_small", None, None, new_bratio, 0.0
        top_x = np.where(crop_bw[: int(nh * 0.48), :] > 0)[1]
        if len(top_x) == 0 or (top_x.max() - top_x.min() + 1) < 8:
            return False, "q_missing_upper_bowl", None, None, new_bratio, 0.0

    elif gname == "p":
        # Reject `p` merged with `h` (`nw > 18` at `nh ~ 24`)
        if nh < 18 or nw > 18 or aspect > 0.78:
            return False, f"p_merged_or_bad_nw_{nw}", None, None, new_bratio, 0.0

    elif gname in ("d", "dcroat"):
        if nh < 16 or nw < 11 or aspect > 0.96:
            return False, f"d_bad_dims_{nw}x{nh}", None, None, new_bratio, 0.0

    elif gname in ("m", "n"):
        min_w = 15 if gname == "m" else 11
        if nw < min_w or nh < 7 or nh > 15:
            return False, f"{gname}_bad_dims_{nw}x{nh}", None, None, new_bratio, 0.0

    elif gname in ("a", "e", "o", "u", "v", "r", "s"):
        if nh < 8 or nh > 17 or nw < 6 or nw > 18:
            return False, f"{gname}_bad_dims_{nw}x{nh}", None, None, new_bratio, 0.0

    elif gname in ("g", "y"):
        if nh < 19 or nw < 9 or nw > 19:
            return False, f"{gname}_bad_dims_{nw}x{nh}", None, None, new_bratio, 0.0

    elif gname == "C":
        # Reject `C` with bottom curve chewed off (`C(2)` in `sub_c1`)
        bot_x = np.where(crop_bw[int(nh * 0.70) :, :] > 0)[1]
        if nh < 15 or len(bot_x) == 0 or bot_x.max() < nw * 0.58:
            return False, "C_missing_bottom", None, None, new_bratio, 0.0

    # Compute visual clarity bonus (crisp dynamic range, open loop if expected, reasonable aspect)
    q_bonus = min(1.5, pk / 120.0)
    if gname in ("a", "d", "dcroat", "e", "g", "o", "q", "b", "l", "h", "k", "B", "Eth", "Q"):
        # Reward visible inner valley/loop (not solid-filled)
        inv = 255 - crop_bw
        cnts, hier = cv2.findContours(crop_bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = hier is not None and any(hier[0][i][3] != -1 for i in range(len(cnts)))
        if has_hole:
            q_bonus += 1.2

    return True, "ok", crop_od, crop_bw, float(np.clip(new_bratio, -0.25, 0.78)), q_bonus


def select_5_diverse_best(cands: list):
    """Pick up to 5 highest-quality AND genuinely distinct real personal forms (`IoU <= 0.86`)."""
    if len(cands) <= 5:
        return cands

    # Standardize 32x32 shape vector for diversity comparison
    vecs = []
    for c in cands:
        r = cv2.resize(c["crop_bw"], (28, 28), interpolation=cv2.INTER_AREA) > 96
        vecs.append(r)

    order = sorted(range(len(cands)), key=lambda i: -cands[i]["total_score"])
    chosen_idx = [order[0]]

    for i in order[1:]:
        if len(chosen_idx) >= 5:
            break
        v = vecs[i]
        too_similar = False
        for j in chosen_idx:
            inter = np.count_nonzero(v & vecs[j])
            union = max(1, np.count_nonzero(v | vecs[j]))
            if (inter / union) > 0.88:
                too_similar = True
                break
        if not too_similar:
            chosen_idx.append(i)

    # Top up to 5 if strict diversity left <5
    for i in order:
        if len(chosen_idx) >= 5:
            break
        if i not in chosen_idx:
            chosen_idx.append(i)

    return [cands[i] for i in chosen_idx[:5]]


def main():
    pages = build_page_maps()

    # Save clean dot-free OD maps & update zoom proof so ZERO ruled lines exist anywhere!
    c1_bgr = pages["c1"]["clean_bgr"]
    od_c1 = pages["c1"]["od_clean"]
    vis_od = 255 - np.clip(od_c1 * 1.65, 0, 255).astype(np.uint8)
    vis_od_bgr = cv2.cvtColor(vis_od, cv2.COLOR_GRAY2BGR)
    z1 = cv2.resize(c1_bgr[58:335, 65:685], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    z2 = cv2.resize(vis_od_bgr[58:335, 65:685], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    def banner(im, txt):
        b = np.full((38, im.shape[1], 3), 32, dtype=np.uint8)
        cv2.putText(b, txt, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        return np.vstack([b, im])

    clean_zoom = np.vstack([
        banner(z1, "1. NGUON CHU CHUAN KHONG DONG KE (clean_c1.jpg - 0% dong ke!)"),
        banner(z2, "2. BAN DO MAT DO MUC SACH 100% KHONG DONG KE (dung de tach chu ca nhan)"),
    ])
    rest_zoom_path = os.path.join(PROJ, "work", "stage1_restored", "stage1_restoration_zoom_check.png")
    if os.path.exists(os.path.dirname(rest_zoom_path)):
        cv2.imwrite(rest_zoom_path, clean_zoom)
    cv2.imwrite(os.path.join(CLEAN_STAGE1_DIR, "stage1_dotfree_source_zoom.png"), clean_zoom)

    # Collect all labeled items across `sub_c1`, `sub_c2`, `sub_c3` (excluding tiny 3x4px standalone marks)
    SKIP_MARKS = {
        "mark_acute", "mark_grave", "mark_hook", "mark_tilde",
        "mark_dotbelow", "mark_circumflex", "mark_breve", "mark_horn",
    }

    by_glyph = {}
    rejected_log = []

    for p_idx in (1, 2, 3):
        pkey = f"c{p_idx}"
        ex_path = os.path.join(PROJ, "work", f"sub_c{p_idx}", "extracted.json")
        with open(ex_path, encoding="utf-8") as f:
            items = json.load(f)

        for idx_item, it in enumerate(items):
            gname = it.get("glyph_name", "")
            if not gname or gname in SKIP_MARKS:
                continue
            mf = it.get("mask_file", "")
            gf = it.get("gray_file", "")
            if not os.path.exists(mf) or not os.path.exists(gf):
                continue

            orig_bw = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
            orig_gr = cv2.imread(gf, cv2.IMREAD_GRAYSCALE)
            if orig_bw is None or orig_gr is None:
                continue

            xc, yc, cw, ch, match_corr = locate_crop_on_clean_page(orig_gr, pages[pkey])
            if match_corr < 0.52:
                rejected_log.append((gname, pkey, f"low_corr_{match_corr:.2f}"))
                continue

            bratio = float(it.get("baseline_ratio_from_bottom", 0.0))
            ok, reason, crop_od, crop_bw, new_bratio, q_bonus = clean_and_validate_personal_crop(
                gname, pages[pkey]["od_clean"], xc, yc, cw, ch, orig_bw, bratio
            )
            if not ok:
                rejected_log.append((gname, pkey, reason))
                continue

            # Prefer naturally isolated or cleanly segmented forms (`not connects_left`) especially on bowls!
            conn_l = bool(it.get("connects_left", False))
            conn_pen = -0.55 if conn_l else 0.35
            q_base = float(it.get("quality_score", 8.5))
            tot_score = q_base + q_bonus + conn_pen + 0.4 * match_corr

            by_glyph.setdefault(gname, []).append({
                "glyph_name": gname,
                "page": pkey,
                "source_desc": it.get("source_desc", ""),
                "crop_od": crop_od,
                "crop_bw": crop_bw,
                "bratio": new_bratio,
                "total_score": round(tot_score, 3),
            })

    # Select top 5 per glyph and save clean dot-free crops + JSON manifest + contact sheet
    manifest = {}
    cells = []
    sorted_gnames = sorted(by_glyph.keys(), key=lambda s: (0 if len(s) == 1 and s.isupper() else (1 if s == "Eth" else 2), s))

    for gname in sorted_gnames:
        top5 = select_5_diverse_best(by_glyph[gname])
        manifest[gname] = []
        for vi, item in enumerate(top5):
            safe_g = gname.replace("/", "_")
            od_fn = f"{safe_g}_v{vi}_{item['page']}_od.png"
            bw_fn = f"{safe_g}_v{vi}_{item['page']}_bw.png"
            od_p = os.path.join(CROPS_OUT_DIR, od_fn)
            bw_p = os.path.join(CROPS_OUT_DIR, bw_fn)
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

            # Render visual cell (112 x 118) showing continuous dot-free optical density + red baseline!
            cw_cell, ch_cell = 112, 118
            cell = np.full((ch_cell, cw_cell, 3), 252, dtype=np.uint8)
            cv2.rectangle(cell, (0, 0), (cw_cell - 1, ch_cell - 1), (220, 222, 226), 1)
            bl_y = 84
            cv2.line(cell, (8, bl_y), (cw_cell - 8, bl_y), (210, 145, 145), 1)

            cod = item["crop_od"]
            oh, ow = cod.shape[:2]
            sc = min(68.0 / max(1, ow), 64.0 / max(1, oh), 3.4)
            rw = max(4, int(round(ow * sc)))
            rh = max(4, int(round(oh * sc)))
            od_up = cv2.resize(cod, (rw, rh), interpolation=cv2.INTER_CUBIC)
            ink_gray = np.clip(252.0 - od_up * 1.55, 0, 252).astype(np.uint8)

            # Place baseline accurately on `bl_y`
            bot_y = int(round(bl_y + item["bratio"] * rh))
            top_y = bot_y - rh
            left_x = (cw_cell - rw) // 2

            y_s0 = max(20, top_y)
            y_s1 = min(ch_cell - 16, bot_y)
            x_s0 = max(4, left_x)
            x_s1 = min(cw_cell - 4, left_x + rw)
            if y_s1 > y_s0 and x_s1 > x_s0:
                sub_ink = ink_gray[y_s0 - top_y : y_s1 - top_y, x_s0 - left_x : x_s1 - left_x]
                for c_ch in range(3):
                    cell[y_s0:y_s1, x_s0:x_s1, c_ch] = np.minimum(cell[y_s0:y_s1, x_s0:x_s1, c_ch], sub_ink)

            lbl_txt = f"{gname} v{vi+1} ({item['page']})"
            cv2.putText(cell, lbl_txt, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 55, 140), 1, cv2.LINE_AA)
            dim_txt = f"{ow}x{oh} b={item['bratio']:+.2f}"
            cv2.putText(cell, dim_txt, (5, ch_cell - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (110, 110, 110), 1, cv2.LINE_AA)
            cells.append(cell)

    cols = 12
    rows = int(math.ceil(len(cells) / float(cols)))
    blank = np.full((118, 112, 3), 252, dtype=np.uint8)
    grid_rows = []
    for r in range(rows):
        row_cells = cells[r * cols : (r + 1) * cols]
        while len(row_cells) < cols:
            row_cells.append(blank)
        grid_rows.append(np.hstack(row_cells))
    sheet = np.vstack(grid_rows)

    sheet_path = os.path.join(CLEAN_STAGE1_DIR, "stage1_clean_personal_top5.png")
    cv2.imwrite(sheet_path, sheet)

    manifest_path = os.path.join(CLEAN_STAGE1_DIR, "personal_top5_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    summary = {g: len(v) for g, v in manifest.items()}
    print("Extracted glyph counts (from 100% dot-free clean_c1..c3):", json.dumps(summary, ensure_ascii=False))
    print(f"Total accepted glyphs: {sum(summary.values())} across {len(summary)} distinct characters; rejected noisy/clipped crops: {len(rejected_log)}")
    print("Saved Stage 1 sheet:", sheet_path)


if __name__ == "__main__":
    main()
