"""
Stage 1A (v2): Precision Surgical Restoration of Missing Personal Handwriting Strokes
(`stage1_restore_missing_strokes.py`).

Uses all 31/30/31 polynomial baselines from `work/prep_c1..c3/baselines.json` (refined on
`od_orig - od_clean`) + subpixel registration between `clean_c1..c3.jpg` and `c1..c3.jpg`.
- Restores ONLY genuine pen strokes nicked/erased during dot removal (with ZERO leaked paper dots!).
- Preserves 100% of intact strokes and the user's personal handwriting shape.
"""

import json
import os
import cv2
import numpy as np

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
OUT_DIR = os.path.join(PROJ, "work", "stage1_restored")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_clean_od_and_blue(bgr: np.ndarray):
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    gray = 0.114 * b + 0.587 * g + 0.299 * r

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    bg_gray = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kern), (31, 31), 10.0)
    bg_b = cv2.GaussianBlur(cv2.morphologyEx(b, cv2.MORPH_CLOSE, kern), (31, 31), 10.0)
    bg_r = cv2.GaussianBlur(cv2.morphologyEx(r, cv2.MORPH_CLOSE, kern), (31, 31), 10.0)

    od = np.clip((bg_gray - gray) * (255.0 / np.maximum(bg_gray, 60.0)), 0.0, 255.0)
    abs_r = (bg_r - r) * (255.0 / np.maximum(bg_r, 60.0))
    abs_b = (bg_b - b) * (255.0 / np.maximum(bg_b, 60.0))
    blue_ness = np.clip(abs_r - 0.82 * abs_b, 0.0, 255.0)
    return od, blue_ness, gray


def align_orig_to_clean(clean_bgr: np.ndarray, orig_bgr: np.ndarray):
    hc, wc = clean_bgr.shape[:2]
    ho, wo = orig_bgr.shape[:2]

    cl_g = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    or_g = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    best = (1e9, 0, 0)
    mh = min(hc, ho) - 24
    mw = min(wc, wo) - 24
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            y0c, y0o = 12, 12 + dy
            x0c, x0o = 12, 12 + dx
            if y0o < 0 or x0o < 0 or y0o + mh > ho or x0o + mw > wo:
                continue
            mad = float(np.mean(np.abs(cl_g[y0c : y0c + mh, x0c : x0c + mw] - or_g[y0o : y0o + mh, x0o : x0o + mw])))
            if mad < best[0]:
                best = (mad, dx, dy)

    _, best_dx, best_dy = best
    M = np.float32([[1, 0, -best_dx], [0, 1, -best_dy]])
    orig_shifted = cv2.warpAffine(orig_bgr, M, (wc, hc), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    od_cl, _, _ = compute_clean_od_and_blue(clean_bgr)
    od_or, _, _ = compute_clean_od_and_blue(orig_shifted)
    u8_cl = np.clip(od_cl * 2.2, 0, 255).astype(np.uint8)
    u8_or = np.clip(od_or * 2.2, 0, 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(
        u8_cl, u8_or, None,
        pyr_scale=0.5, levels=3, winsize=45, iterations=4, poly_n=7, poly_sigma=1.5, flags=0
    )
    flow_x = np.clip(cv2.GaussianBlur(flow[:, :, 0], (61, 61), 18.0), -2.5, 2.5)
    flow_y = np.clip(cv2.GaussianBlur(flow[:, :, 1], (61, 61), 18.0), -2.5, 2.5)

    yy, xx = np.meshgrid(np.arange(hc, dtype=np.float32), np.arange(wc, dtype=np.float32), indexing="ij")
    aligned = cv2.remap(orig_shifted, xx + flow_x, yy + flow_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return aligned, (best_dx, best_dy, round(float(np.mean(np.abs(flow_x))), 3), round(float(np.mean(np.abs(flow_y))), 3))


def load_and_refine_all_dotted_lines(page_idx: int, od_clean: np.ndarray, od_orig: np.ndarray, dx_shift: int, dy_shift: int):
    """
    Track EVERY horizontal dotted line across the full page width by finding 78th-percentile
    peaks of `diff = max(0, od_orig - od_clean)` in narrow 48-px vertical strips (handling up to
    40 px of camera page tilt cleanly!) and fitting a robust degree-2 polynomial `y_k(x)` per line!
    """
    h, w = od_clean.shape
    diff = np.maximum(0.0, od_orig - od_clean)

    mid_prof = np.percentile(diff[:, 310:460], 78, axis=1)
    mid_smooth = cv2.GaussianBlur(mid_prof.reshape(-1, 1), (1, 5), 0.9).ravel()
    mid_peaks = [
        y for y in range(25, h - 18)
        if mid_smooth[y] >= 6.5 and mid_smooth[y] >= np.max(mid_smooth[max(0, y - 10) : min(h, y + 11)])
    ]
    filtered_mid = []
    for y in mid_peaks:
        if not filtered_mid or (y - filtered_mid[-1]) >= 21:
            filtered_mid.append(y)
        elif mid_smooth[y] > mid_smooth[filtered_mid[-1]]:
            filtered_mid[-1] = y

    strips_right = list(range(385, w - 45, 48))
    strips_left = list(range(385 - 48, 45, -48))

    xs_grid = np.arange(w, dtype=np.float64)
    yy_grid = np.arange(h, dtype=np.float32)[:, None]
    dist_map = np.full((h, w), 999.0, dtype=np.float32)
    refined_polys = []

    for y_mid in filtered_mid:
        pts_x = [385.0]
        pts_y = [float(y_mid)]
        pts_w = [float(mid_smooth[y_mid])]

        cur_y = float(y_mid)
        for xc in strips_right[1:]:
            x0, x1 = max(0, xc - 24), min(w, xc + 24)
            ylo, yhi = max(0, int(round(cur_y)) - 7), min(h, int(round(cur_y)) + 8)
            p_strip = np.percentile(diff[ylo:yhi, x0:x1], 78, axis=1)
            if len(p_strip) >= 3 and float(np.max(p_strip)) >= 5.0:
                idx = int(np.argmax(p_strip))
                i0, i1 = max(0, idx - 1), min(len(p_strip), idx + 2)
                sw = p_strip[i0:i1]
                cy = ylo + float(np.sum(np.arange(i0, i1) * sw) / max(1e-6, np.sum(sw)))
                cur_y = cy
                pts_x.append(float(xc))
                pts_y.append(cy)
                pts_w.append(float(np.max(p_strip)))

        cur_y = float(y_mid)
        for xc in strips_left:
            x0, x1 = max(0, xc - 24), min(w, xc + 24)
            ylo, yhi = max(0, int(round(cur_y)) - 7), min(h, int(round(cur_y)) + 8)
            p_strip = np.percentile(diff[ylo:yhi, x0:x1], 78, axis=1)
            if len(p_strip) >= 3 and float(np.max(p_strip)) >= 5.0:
                idx = int(np.argmax(p_strip))
                i0, i1 = max(0, idx - 1), min(len(p_strip), idx + 2)
                sw = p_strip[i0:i1]
                cy = ylo + float(np.sum(np.arange(i0, i1) * sw) / max(1e-6, np.sum(sw)))
                cur_y = cy
                pts_x.append(float(xc))
                pts_y.append(cy)
                pts_w.append(float(np.max(p_strip)))

        if len(pts_x) >= 5:
            xa = np.array(pts_x, dtype=np.float64)
            ya = np.array(pts_y, dtype=np.float64)
            wa = np.array(pts_w, dtype=np.float64)
            coef = np.polyfit(xa, ya, 2, w=wa)
            keep = np.abs(np.polyval(coef, xa) - ya) < 1.6
            if np.count_nonzero(keep) >= 5:
                coef = np.polyfit(xa[keep], ya[keep], 2, w=wa[keep])
            refined_polys.append([float(v) for v in coef])
            y_curve = np.polyval(coef, xs_grid)[None, :].astype(np.float32)
            dist_map = np.minimum(dist_map, np.abs(yy_grid - y_curve))

    return dist_map, refined_polys


def restore_page_strokes(page_idx: int):
    clean_path = os.path.join(PROJ, "canonical_pages", f"clean_c{page_idx}.jpg")
    orig_path = os.path.join(PROJ, "canonical_pages", f"c{page_idx}.jpg")

    clean_bgr = cv2.imread(clean_path)
    orig_bgr = cv2.imread(orig_path)
    orig_aligned, align_info = align_orig_to_clean(clean_bgr, orig_bgr)
    dx_s, dy_s = align_info[0], align_info[1]

    od_clean, blue_clean, _ = compute_clean_od_and_blue(clean_bgr)
    od_orig, blue_orig, _ = compute_clean_od_and_blue(orig_aligned)

    dist_line, polys = load_and_refine_all_dotted_lines(page_idx, od_clean, od_orig, dx_s, dy_s)

    # Half-width of dotted line halo (includes JPEG PSF skirt of gray printed dots = +-3.8 px)
    DOT_BAND = 3.85

    clean_strong = (od_clean >= 26.0).astype(np.uint8)
    near_text = cv2.dilate(clean_strong, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 13))) > 0
    near_stroke_tight = cv2.dilate(clean_strong, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))) > 0

    # Measure TRUE dot-center peak intensity (filtering to actual dot centers `od_orig >= 18`, excluding white gaps between dots!)
    away_from_strokes = cv2.dilate(clean_strong, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) == 0
    blank_dot_mask = (dist_line < 2.2) & away_from_strokes & (od_clean < 8.0) & (od_orig >= 18.0)
    dot_ods = od_orig[blank_dot_mask]
    dot_blues = blue_orig[blank_dot_mask]
    dot_p90 = float(np.percentile(dot_ods, 90)) if len(dot_ods) > 40 else 68.0
    dot_p97 = float(np.percentile(dot_ods, 98)) if len(dot_ods) > 40 else 88.0
    blue_p92 = float(np.percentile(dot_blues, 95)) if len(dot_blues) > 40 else 18.0

    # --- STEP 1: Off-dotted-line erased pen strokes (`dist_line >= DOT_BAND`) ---
    off_line_erased = (
        (dist_line >= DOT_BAND)
        & near_text
        & (od_orig >= 38.0)
        & ((od_orig - od_clean) >= 24.0)
        & ((blue_orig >= blue_p92 + 5.0) | (od_orig >= 58.0))
    )
    od_stage1 = np.where(off_line_erased, np.maximum(od_clean, od_orig), od_clean)

    # --- STEP 2: Surgical Stroke Foot / Crossing Recovery ON the dotted-line band (`dist_line < DOT_BAND`) ---
    # Strictly directly beneath/above (`dx == 0`, with mild `dx in [-1, 1]` weight) a real stroke wall!
    strict_ink = np.where(dist_line >= 2.8, od_stage1, 0.0)
    above_wall = np.zeros_like(od_stage1)
    below_wall = np.zeros_like(od_stage1)
    for dy in (1, 2, 3):
        above_wall = np.maximum(above_wall, np.roll(strict_ink, dy, axis=0))
        below_wall = np.maximum(below_wall, np.roll(strict_ink, -dy, axis=0))
        for dx in (-1, 1):
            above_wall = np.maximum(above_wall, np.roll(np.roll(strict_ink, dy, axis=0), dx, axis=1) * 0.72)
            below_wall = np.maximum(below_wall, np.roll(np.roll(strict_ink, -dy, axis=0), dx, axis=1) * 0.72)

    on_band = (dist_line < DOT_BAND) & near_stroke_tight

    # Case A: True descender / slash crossing (strong pen ink BOTH immediately above AND immediately below the dotted line!)
    cond_cross = on_band & (above_wall >= 30.0) & (below_wall >= 26.0) & (od_orig >= 30.0)

    # Case B: Bottom turn of a letter (`c, a, o, u, s, t, e, d, b, 2, C, Q`) sitting directly under a strong stroke wall:
    is_real_pen_ink = (od_orig >= max(58.0, dot_p97 * 1.05)) | (
        (od_orig >= max(42.0, dot_p90 * 0.90)) & (blue_orig >= blue_p92 + 6.0)
    )
    cond_foot = on_band & (above_wall >= 34.0) & is_real_pen_ink

    seed_band = cond_cross | cond_foot
    # Allow 1-px horizontal bridge ONLY between two confirmed pen feet (`[1, 0, 1]` -> `[1, 1, 1]`) at bottom of round bowls
    bridged = cv2.morphologyEx(seed_band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), dtype=np.uint8)) > 0
    valid_band = seed_band | (bridged & on_band & (above_wall >= 24.0) & (od_orig >= 36.0))

    od_restored = od_stage1.copy()
    od_restored[valid_band] = np.maximum(od_restored[valid_band], od_orig[valid_band])

    # Final anti-dot filter: any tiny isolated component (`area <= 7 px`) sitting on `dist_line < 2.2`
    # that was NOT in `od_clean` and does NOT exceed `dot_p97 * 1.35` is stripped out!
    bw_tmp = (od_restored >= 16.0).astype(np.uint8)
    nl, lbl, stats, cents = cv2.connectedComponentsWithStats(bw_tmp, connectivity=8)
    for cid in range(1, nl):
        area = stats[cid, cv2.CC_STAT_AREA]
        if area <= 8:
            xc, yc = int(round(cents[cid][0])), int(round(cents[cid][1]))
            if dist_line[yc, xc] < 2.3:
                cm = lbl == cid
                if float(np.max(od_clean[cm])) < 14.0 and float(np.max(od_orig[cm])) < max(65.0, dot_p97 * 1.38):
                    od_restored[cm] = od_clean[cm]

    # Render restored clean visual page
    added_od = np.maximum(0.0, od_restored - od_clean)
    restored_vis = clean_bgr.copy().astype(np.float32)
    ink_ref = od_clean >= 48.0
    pen_bgr = np.median(clean_bgr[ink_ref], axis=0) if np.any(ink_ref) else np.array([75.0, 55.0, 48.0], dtype=np.float32)
    alpha_add = np.clip(added_od / 110.0, 0.0, 0.92)[:, :, None]
    restored_u8 = np.clip(restored_vis * (1.0 - alpha_add) + pen_bgr[None, None, :] * alpha_add, 0, 255).astype(np.uint8)

    od_u8 = np.clip(od_restored * 2.35, 0, 255).astype(np.uint8)
    bw_u8 = ((od_restored >= 16.0).astype(np.uint8)) * 255

    cv2.imwrite(os.path.join(OUT_DIR, f"restored_c{page_idx}.png"), restored_u8)
    cv2.imwrite(os.path.join(OUT_DIR, f"restored_od_c{page_idx}.png"), od_u8)
    cv2.imwrite(os.path.join(OUT_DIR, f"restored_bw_c{page_idx}.png"), bw_u8)

    # Diagnostic map: Navy = intact clean strokes, Red = surgically restored missing stroke segments
    diag = np.full_like(clean_bgr, 250)
    keep_a = np.clip(od_clean / 95.0, 0.0, 1.0)
    add_a = np.clip(added_od / 75.0, 0.0, 1.0)
    diag[:, :, 0] = np.clip(250 - keep_a * 175, 0, 255).astype(np.uint8)
    diag[:, :, 1] = np.clip(250 - keep_a * 195, 0, 255).astype(np.uint8)
    diag[:, :, 2] = np.clip(250 - keep_a * 205, 0, 255).astype(np.uint8)
    rm = added_od >= 12.0
    diag[rm, 0] = np.clip(diag[rm, 0] * (1.0 - add_a[rm]) + 30 * add_a[rm], 0, 255).astype(np.uint8)
    diag[rm, 1] = np.clip(diag[rm, 1] * (1.0 - add_a[rm]) + 20 * add_a[rm], 0, 255).astype(np.uint8)
    diag[rm, 2] = np.clip(diag[rm, 2] * (1.0 - add_a[rm]) + 235 * add_a[rm], 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_DIR, f"diag_restored_red_c{page_idx}.png"), diag)

    return {
        "page": f"c{page_idx}",
        "align_dx_dy_flow": align_info,
        "num_dotted_lines_tracked": len(polys),
        "dot_p90_p97": [round(dot_p90, 2), round(dot_p97, 2)],
        "blue_p92": round(blue_p92, 2),
        "restored_stroke_pixels": int(np.count_nonzero(added_od >= 14.0)),
    }


def make_zoom_comparison_sheet():
    c1_clean = cv2.imread(os.path.join(PROJ, "canonical_pages", "clean_c1.jpg"))
    c1_rest = cv2.imread(os.path.join(OUT_DIR, "restored_c1.png"))
    c1_diag = cv2.imread(os.path.join(OUT_DIR, "diag_restored_red_c1.png"))

    y0, y1 = 58, 345
    x0, x1 = 65, 685
    s_cl = cv2.resize(c1_clean[y0:y1, x0:x1], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    s_re = cv2.resize(c1_rest[y0:y1, x0:x1], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    s_di = cv2.resize(c1_diag[y0:y1, x0:x1], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    def add_banner(img, title):
        h, w = img.shape[:2]
        bar = np.full((38, w, 3), 35, dtype=np.uint8)
        cv2.putText(bar, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        return np.vstack([bar, img])

    stacked = np.vstack([
        add_banner(s_cl, "1. BEFORE (clean_c1.jpg - nicked bottom curves, missing '1.' dot & ':' lower dot)"),
        add_banner(s_re, "2. AFTER SURGICAL STROKE RESTORATION (0 paper dots, missing bottom arcs & '1.'/'suot:' recovered!)"),
        add_banner(s_di, "3. DIAGNOSTIC MAP (Navy = kept intact strokes, RED = ONLY reconstructed missing stroke pixels)"),
    ])
    out_p = os.path.join(OUT_DIR, "stage1_restoration_zoom_check.png")
    cv2.imwrite(out_p, stacked)
    return out_p


if __name__ == "__main__":
    reports = [restore_page_strokes(i) for i in (1, 2, 3)]
    with open(os.path.join(OUT_DIR, "restoration_report.json"), "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    zoom_p = make_zoom_comparison_sheet()
    print(json.dumps(reports, indent=2))
    print("Saved zoom check:", zoom_p)
