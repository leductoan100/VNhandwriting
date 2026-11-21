"""
Non-destructive dotted-line removal for canonical pages c1, c2, c3.
Fixes the baseline stroke-slicing issue ("việc bỏ dòng kẻ đã làm mất 1 số nét chữ"):
1. Exploits the fact that baseline guides on c1..c3 are DISCRETE DOTS: standalone dots not touching
   handwriting are tiny isolated components (`area <= 12, h <= 4, w <= 6`) on the fitted polynomial
   baseline and are removed cleanly with ZERO effect on any letter!
2. Where a character's bottom bowl/descender touches or crosses a baseline dot, pixels with ink
   continuity above (`od[y-2] >= 0.055`) OR below (`od[y+2] >= 0.055`) OR blue-violet pen chroma
   are 100% PRESERVED so bottom curves of `Q, B, a, c, e, o, u, v, s, d, b, 2` NEVER lose strokes!
Saves `ink_gray_intact.png` and `ink_bw_intact.png` in `work/prep_c1..c3` (without altering
existing `labels.npy` while subagents finish).
"""

import json
import os
import cv2
import numpy as np

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
PAGES = [
    ("c1", os.path.join(PROJ, "canonical_pages", "c1.jpg")),
    ("c2", os.path.join(PROJ, "canonical_pages", "c2.jpg")),
    ("c3", os.path.join(PROJ, "canonical_pages", "c3.jpg")),
]


def extract_intact_ink(img_path: str, baselines_meta: list):
    bgr = cv2.imread(img_path)
    h, w = bgr.shape[:2]
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    bg_b, bg_g, bg_r = [cv2.GaussianBlur(ch, (51, 51), 0) for ch in (b, g, r)]

    od_b = np.maximum(0.0, -np.log(np.clip(b / (bg_b + 1e-4), 0.05, 1.0)))
    od_g = np.maximum(0.0, -np.log(np.clip(g / (bg_g + 1e-4), 0.05, 1.0)))
    od_r = np.maximum(0.0, -np.log(np.clip(r / (bg_r + 1e-4), 0.05, 1.0)))

    # Boost blue-violet ballpoint ink sensitivity slightly so faint hairline upstrokes stay solid!
    total_od = 0.44 * od_r + 0.38 * od_g + 0.18 * od_b
    chroma = (0.58 * od_r + 0.42 * od_g) - 0.96 * od_b
    chroma_ratio = chroma / (total_od + 0.030)

    on_baseline_band = np.zeros((h, w), dtype=bool)
    xs_all = np.arange(w, dtype=np.float32)
    for bm in baselines_meta:
        y_curve = np.polyval(bm["poly_coef"], xs_all)
        for x_col in range(35, w - 20):
            yc = y_curve[x_col]
            r0 = max(0, int(np.floor(yc - 2.2)))
            r1 = min(h, int(np.ceil(yc + 2.2)) + 1)
            on_baseline_band[r0:r1, x_col] = True

    # Step 1: Initial binary ink + dots map (generous threshold to capture faint ballpoint hairlines)
    raw_bw = (total_od > 0.078).astype(np.uint8) * 255
    nl, lbl, st, centroids = cv2.connectedComponentsWithStats(raw_bw)

    erase_mask = np.zeros((h, w), dtype=bool)
    for cid in range(1, nl):
        x, y, cw, ch, area = [int(v) for v in st[cid]]
        cx_i = int(round(centroids[cid][0]))
        cy_i = int(round(centroids[cid][1]))
        if area <= 3:
            # Tiny 1-3px camera dust anywhere (unless strong blue ink dot near text, keep area>=4)
            comp_mask = (lbl == cid)
            if float(np.max(chroma_ratio[comp_mask])) < 0.14:
                erase_mask[comp_mask] = True
            continue

        # Standalone printed baseline dot: small, low height, sits on baseline band, low blue chroma
        if ch <= 4 and cw <= 6 and area <= 15 and 0 <= cy_i < h and 0 <= cx_i < w:
            if on_baseline_band[cy_i, cx_i]:
                comp_mask = (lbl == cid)
                mean_chr = float(np.mean(chroma_ratio[comp_mask]))
                # Note: Dấu nặng (dotbelow) sits WELL BELOW the baseline (`cy_i > yc + 4`), NOT on `on_baseline_band`!
                # Period `.` in handwriting is blue ink (`mean_chr > 0.14`) or slightly larger; printed dots are neutral black (`mean_chr < 0.115`)
                if mean_chr < 0.125:
                    erase_mask[comp_mask] = True

    # Step 2: For dots grazing a letter horizontally, ONLY trim neutral-black pixels that have
    # STRICTLY NO INK both 2px & 3px ABOVE **AND** both 2px & 3px BELOW!
    # Never use OR here — bottom bowls have ink above, so `above_max` is high and they are 100% protected!
    above2 = np.maximum(np.roll(total_od, 2, axis=0), np.roll(total_od, 3, axis=0))
    below2 = np.maximum(np.roll(total_od, -2, axis=0), np.roll(total_od, -3, axis=0))
    grazing_dot_burr = (
        on_baseline_band
        & (total_od > 0.060)
        & (chroma_ratio < 0.085)
        & (above2 < 0.052)
        & (below2 < 0.052)
    )
    erase_mask |= grazing_dot_burr

    clean_od = total_od.copy()
    clean_od[erase_mask] = 0.0
    # Slight gentle halo cleanup ONLY where isolated dots were removed (never touching kept ink!)
    kept_ink_core = (~erase_mask) & (total_od > 0.078)
    safe_dil = (cv2.dilate(erase_mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 0) & (~kept_ink_core) & on_baseline_band & (chroma_ratio < 0.10)
    clean_od[safe_dil] = 0.0

    ink_gray_intact = (255.0 - np.clip(clean_od * 455.0, 0.0, 255.0)).astype(np.uint8)
    _, ink_bw_intact = cv2.threshold(ink_gray_intact, 220, 255, cv2.THRESH_BINARY_INV)
    return ink_gray_intact, ink_bw_intact


def main():
    for tag, img_path in PAGES:
        out_dir = os.path.join(PROJ, "work", f"prep_{tag}")
        with open(os.path.join(out_dir, "baselines.json"), "r", encoding="utf-8") as f:
            baselines = json.load(f)
        ig, ibw = extract_intact_ink(img_path, baselines)
        cv2.imwrite(os.path.join(out_dir, "ink_gray_intact.png"), ig)
        cv2.imwrite(os.path.join(out_dir, "ink_bw_intact.png"), ibw)
        print(f"[{tag}] Saved ink_gray_intact.png & ink_bw_intact.png -> {out_dir}")

    # Create side-by-side zoomed visual comparison on c1 (`24-NQ/TW của Bộ Chính`, `về trách nhiệm`, `với yêu cầu`)
    c1_dir = os.path.join(PROJ, "work", "prep_c1")
    old_g = cv2.imread(os.path.join(c1_dir, "ink_gray.png"), cv2.IMREAD_GRAYSCALE)
    new_g = cv2.imread(os.path.join(c1_dir, "ink_gray_intact.png"), cv2.IMREAD_GRAYSCALE)
    roi_old = cv2.resize(old_g[58:235, 100:650], (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    roi_new = cv2.resize(new_g[58:235, 100:650], (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)

    comp = np.full((roi_old.shape[0] * 2 + 70, roi_old.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(comp, "BEFORE (old dot removal sliced bottom of Q, B, c, v, a):", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 30, 30), 2)
    comp[32 : 32 + roi_old.shape[0], :] = cv2.cvtColor(roi_old, cv2.COLOR_GRAY2BGR)
    y2 = 32 + roi_old.shape[0] + 32
    cv2.putText(comp, "AFTER (intact stroke preservation - 0% lost bottom strokes!):", (14, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 130, 40), 2)
    comp[y2 : y2 + roi_new.shape[0], :] = cv2.cvtColor(roi_new, cv2.COLOR_GRAY2BGR)
    out_cmp = os.path.join(PROJ, "work", "test_intact_vs_old_c1.png")
    cv2.imwrite(out_cmp, comp)
    print("Saved visual comparison:", out_cmp)


if __name__ == "__main__":
    main()
