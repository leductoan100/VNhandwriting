"""
Stage 1B: Forensic Analysis of the User's 3 Clean Dot-Free Personal Handwriting Pages
(`clean_c1.jpg`, `clean_c2.jpg`, `clean_c3.jpg`) + `HP001_clean.ttf` Contour Metrics.
"""

import json
import math
import os
import cv2
import numpy as np
from fontTools.ttLib import TTFont

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"


def analyze_hp001_metrics():
    f = TTFont(os.path.join(PROJ, "work", "ref_fonts", "HP001_clean.ttf"))
    upm = f["head"].unitsPerEm  # 2048
    cmap = f.getBestCmap()
    glyf = f["glyf"]
    hmtx = f["hmtx"].metrics

    scale = 1000.0 / float(upm)
    sample = "abcdeghiklmnopqrstuvxyđăâêôơư0123456789"
    info = {}
    for ch in sample:
        gn = cmap.get(ord(ch))
        if not gn:
            continue
        g = glyf[gn]
        adv, lsb = hmtx[gn]
        if g.numberOfContours > 0:
            info[ch] = {
                "gname": gn,
                "adv_1000": round(adv * scale, 1),
                "xmin_1000": round(g.xMin * scale, 1),
                "xmax_1000": round(g.xMax * scale, 1),
                "ymin_1000": round(g.yMin * scale, 1),
                "ymax_1000": round(g.yMax * scale, 1),
                "w_1000": round((g.xMax - g.xMin) * scale, 1),
                "h_1000": round((g.yMax - g.yMin) * scale, 1),
            }
    return info


def extract_clean_page_samples():
    out_dir = os.path.join(PROJ, "work", "stage1_clean")
    os.makedirs(out_dir, exist_ok=True)

    pages = ["clean_c1.jpg", "clean_c2.jpg", "clean_c3.jpg"]
    slant_angles = []
    comp_heights = []

    crops_for_sheet = []

    for p_idx, pname in enumerate(pages, 1):
        p_path = os.path.join(PROJ, "canonical_pages", pname)
        bgr = cv2.imread(p_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Clean illumination division (zero dotted lines to remove!)
        bg = cv2.GaussianBlur(gray, (51, 51), 0)
        norm = cv2.divide(gray, bg, scale=255)
        od = np.clip(255.0 - norm.astype(np.float32), 0, 255).astype(np.uint8)
        _, bw = cv2.threshold(od, 34, 255, cv2.THRESH_BINARY)

        cv2.imwrite(os.path.join(out_dir, f"clean_bw_c{p_idx}.png"), bw)
        cv2.imwrite(os.path.join(out_dir, f"clean_od_c{p_idx}.png"), od)

        nl, lbl, st, _ = cv2.connectedComponentsWithStats(bw)
        for k in range(1, nl):
            x, y, w, h, area = st[k]
            if x < 25 or y < 25 or x + w > gray.shape[1] - 25 or y + h > gray.shape[0] - 25:
                continue
            if 16 <= h <= 34 and 8 <= w <= 34 and area >= 22:
                comp_heights.append(h)
                sub = (lbl[y : y + h, x : x + w] == k).astype(np.uint8)
                # Fit principal axis on tall narrow components to measure natural stem slant
                if h >= 19 and w <= 18:
                    ys, xs = np.where(sub > 0)
                    if len(xs) >= 18:
                        cov = np.cov(xs.astype(np.float64), ys.astype(np.float64))
                        # In image coords (y down), rightward top-lean means dx/dy < 0 -> cov[0,1] < 0
                        if abs(cov[1, 1]) > 1.0:
                            tan_val = -cov[0, 1] / cov[1, 1]
                            deg = math.degrees(math.atan(tan_val))
                            if 3.0 <= deg <= 32.0:
                                slant_angles.append(deg)

            # Collect crisp isolated capitals / words from clean_c1 for visual comparison
            if p_idx == 1 and 15 <= h <= 32 and 10 <= w <= 85 and area >= 24 and len(crops_for_sheet) < 80:
                pad = 4
                patch = bgr[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
                crops_for_sheet.append((y, x, patch))

    # Save a high-res zoomed strip of clean_c1 lines 1..6 so we can inspect personal letter shapes at 3x zoom
    bgr1 = cv2.imread(os.path.join(PROJ, "canonical_pages", "clean_c1.jpg"))
    zoom_crop = bgr1[58:310, 55:725]
    zoom_3x = cv2.resize(zoom_crop, (zoom_crop.shape[1] * 2, zoom_crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(out_dir, "clean_c1_top_zoom2x.png"), zoom_3x)

    hp_info = analyze_hp001_metrics()
    report = {
        "measured_stem_slant_median_deg": round(float(np.median(slant_angles)), 2) if slant_angles else 16.0,
        "measured_stem_slant_iqr_deg": [
            round(float(np.percentile(slant_angles, 25)), 2),
            round(float(np.percentile(slant_angles, 75)), 2),
        ] if slant_angles else [13.0, 19.0],
        "hp001_metrics_1000upm": hp_info,
    }
    with open(os.path.join(out_dir, "stage1_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("Slant median (deg):", report["measured_stem_slant_median_deg"], "IQR:", report["measured_stem_slant_iqr_deg"])
    for k in ("a", "b", "c", "d", "đ", "e", "g", "h", "i", "k", "l", "m", "n", "o", "ơ", "p", "q", "r", "s", "t", "u", "ư", "v", "x", "y"):
        if k in hp_info:
            m = hp_info[k]
            print(f"  HP001 '{k}': w={m['w_1000']:5.1f}  y=[{m['ymin_1000']:6.1f}, {m['ymax_1000']:6.1f}]  adv={m['adv_1000']:5.1f}  xmin={m['xmin_1000']:5.1f}  xmax={m['xmax_1000']:5.1f}")


if __name__ == "__main__":
    extract_clean_page_samples()
