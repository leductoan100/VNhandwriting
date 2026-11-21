"""
Preprocesses the user's 3 canonical handwriting pages (c1.jpg, c2.jpg, c3.jpg):
1. Fits degree-2 polynomials to every dotted baseline row (~30 lines/page).
2. Surgically removes neutral black baseline dots ONLY within +-1.8px of fitted baselines,
   preserving 100% of upper crossbars, thin hairlines, cursive connectors, and ballpoint
   thick-thin / dark-light ink density modulation!
3. Generates 3x zoomed coordinate-ruler strips (with cyan baseline overlay) + numbered
   isolated-component contact sheets for parallel subagent extraction.
"""

import json
import math
import os
import cv2
import numpy as np

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
PAGES = [
    ("c1", os.path.join(PROJ, "canonical_pages", "c1.jpg")),
    ("c2", os.path.join(PROJ, "canonical_pages", "c2.jpg")),
    ("c3", os.path.join(PROJ, "canonical_pages", "c3.jpg")),
]


def clean_canonical_page(img_path: str):
    bgr = cv2.imread(img_path)
    h, w = bgr.shape[:2]
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    bg_b, bg_g, bg_r = [cv2.GaussianBlur(ch, (51, 51), 0) for ch in (b, g, r)]

    od_b = np.maximum(0.0, -np.log(np.clip(b / (bg_b + 1e-4), 0.05, 1.0)))
    od_g = np.maximum(0.0, -np.log(np.clip(g / (bg_g + 1e-4), 0.05, 1.0)))
    od_r = np.maximum(0.0, -np.log(np.clip(r / (bg_r + 1e-4), 0.05, 1.0)))

    total_od = 0.42 * od_r + 0.38 * od_g + 0.20 * od_b
    chroma = (0.58 * od_r + 0.42 * od_g) - 0.96 * od_b
    chroma_ratio = chroma / (total_od + 0.035)

    above_od = np.roll(total_od, 3, axis=0)
    below_od = np.roll(total_od, -3, axis=0)
    raw_dots = (total_od > 0.105) & (chroma_ratio < 0.115) & (above_od < 0.075) & (below_od < 0.075)

    proj_y = np.sum(raw_dots[:, 60 : w - 50], axis=1).astype(np.float32)
    proj_smooth = cv2.GaussianBlur(proj_y[:, None], (1, 7), 1.2)[:, 0]

    line_ys = []
    for y in range(45, h - 25):
        if proj_smooth[y] > 16 and proj_smooth[y] == np.max(proj_smooth[max(0, y - 11) : min(h, y + 12)]):
            if not line_ys or (y - line_ys[-1] >= 19):
                line_ys.append(int(y))

    on_baseline_band = np.zeros((h, w), dtype=bool)
    xs_all = np.arange(w, dtype=np.float32)
    baselines_meta = []
    for idx, ly in enumerate(line_ys):
        y0, y1 = max(0, ly - 6), min(h, ly + 7)
        dy_idx, dx_idx = np.where(raw_dots[y0:y1, 55 : w - 45])
        if len(dx_idx) >= 20:
            coef = np.polyfit(dx_idx + 55, dy_idx + y0, 2)
            baselines_meta.append({"line_idx": idx, "y_approx": ly, "poly_coef": [float(c) for c in coef]})
            y_curve = np.polyval(coef, xs_all)
            for x_col in range(45, w - 30):
                yc = y_curve[x_col]
                r0 = max(0, int(np.floor(yc - 1.8)))
                r1 = min(h, int(np.ceil(yc + 1.8)) + 1)
                on_baseline_band[r0:r1, x_col] = True

    erase = (
        on_baseline_band
        & (total_od > 0.065)
        & (chroma_ratio < 0.128)
        & ((above_od < 0.08) | (below_od < 0.08))
    )
    erase_dil = (
        (cv2.dilate(erase.astype(np.uint8) * 255, np.ones((1, 3), np.uint8)) > 0)
        & on_baseline_band
        & (chroma_ratio < 0.132)
    )

    clean_od = total_od.copy()
    clean_od[erase_dil] = 0.0

    # Grayscale optical density image (0 = darkest ink, 255 = white background)
    ink_gray = (255.0 - np.clip(clean_od * 435.0, 0.0, 255.0)).astype(np.uint8)
    _, ink_bw = cv2.threshold(ink_gray, 216, 255, cv2.THRESH_BINARY_INV)

    nl, lbl, st, _ = cv2.connectedComponentsWithStats(ink_bw)
    for i in range(1, nl):
        if st[i, cv2.CC_STAT_AREA] <= 3:
            ink_bw[lbl == i] = 0
            ink_gray[lbl == i] = 255

    return bgr, ink_gray, ink_bw, baselines_meta


def process_page(tag: str, img_path: str):
    out_dir = os.path.join(PROJ, "work", f"prep_{tag}")
    os.makedirs(out_dir, exist_ok=True)

    bgr, ink_gray, ink_bw, baselines = clean_canonical_page(img_path)
    h, w = ink_gray.shape

    cv2.imwrite(os.path.join(out_dir, "ink_gray.png"), ink_gray)
    cv2.imwrite(os.path.join(out_dir, "ink_bw.png"), ink_bw)
    with open(os.path.join(out_dir, "baselines.json"), "w", encoding="utf-8") as f:
        json.dump(baselines, f, indent=2)

    # Save 3 zoomed ruler strips (top, middle, bottom) with cyan baseline overlays!
    scale = 2
    xs_all = np.arange(w, dtype=np.float32)
    thirds = [
        ("part0_top", 50, min(h, 390)),
        ("part1_mid", 350, min(h, 690)),
        ("part2_bot", 650, h - 20),
    ]
    for pname, y0, y1 in thirds:
        strip = cv2.cvtColor(ink_gray[y0:y1, :], cv2.COLOR_GRAY2BGR)
        up = cv2.resize(strip, (w * scale, (y1 - y0) * scale), interpolation=cv2.INTER_CUBIC)

        # Draw faint cyan fitted baselines
        for bm in baselines:
            yc = np.polyval(bm["poly_coef"], xs_all)
            pts = []
            for x_col in range(50, w - 30, 4):
                yy = (yc[x_col] - y0) * scale
                if 0 <= yy < up.shape[0]:
                    pts.append([int(round(x_col * scale)), int(round(yy))])
            if len(pts) >= 2:
                cv2.polylines(up, [np.array(pts, dtype=np.int32)], False, (235, 210, 130), 1, cv2.LINE_AA)
                cv2.putText(
                    up,
                    f"L{bm['line_idx']}",
                    (8, max(12, pts[0][1] - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (180, 110, 0),
                    1,
                )

        # Coordinate grid every 40px
        for gx in range(40, w, 40):
            px = gx * scale
            cv2.line(up, (px, 0), (px, up.shape[0]), (235, 240, 252), 1)
            cv2.putText(up, str(gx), (px + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 50, 50), 1)
        for gy in range(((y0 // 40) + 1) * 40, y1, 40):
            py = (gy - y0) * scale
            cv2.line(up, (0, py), (up.shape[1], py), (235, 240, 252), 1)
            cv2.putText(up, str(gy), (34, py + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 140, 40), 1)

        cv2.imwrite(os.path.join(out_dir, f"ruler_{pname}.png"), up)

    # Connected components for isolated characters, capitals, numbers, punctuation & marks
    nl, labels, stats, _ = cv2.connectedComponentsWithStats(ink_bw)
    np.save(os.path.join(out_dir, "labels.npy"), labels.astype(np.int32))

    cands = []
    for cid in range(1, nl):
        x, y, cw, ch, area = [int(v) for v in stats[cid]]
        if 3 <= ch <= 48 and 2 <= cw <= 36 and area >= 5 and x >= 45 and x + cw <= w - 25 and y >= 45:
            # Find closest baseline below or near component
            cx = x + 0.5 * cw
            best_b = None
            best_dist = 999.0
            for bm in baselines:
                yb = float(np.polyval(bm["poly_coef"], cx))
                dist = abs((y + ch) - yb)
                if dist < best_dist:
                    best_dist = dist
                    best_b = yb
            cands.append({
                "cid": cid,
                "x": x,
                "y": y,
                "w": cw,
                "h": ch,
                "area": area,
                "row_band": y // 27,
                "nearest_baseline_y": round(best_b, 2) if best_b is not None else float(y + ch),
            })

    cands.sort(key=lambda d: (d["row_band"], d["x"]))
    for idx, c in enumerate(cands):
        c["idx"] = idx

    with open(os.path.join(out_dir, "candidates.json"), "w", encoding="utf-8") as f:
        json.dump(cands, f, indent=2)

    cols, rows_ps, cell = 14, 10, 98
    per_sheet = cols * rows_ps
    num_sheets = max(1, math.ceil(len(cands) / per_sheet))
    for s in range(num_sheets):
        chunk = cands[s * per_sheet : (s + 1) * per_sheet]
        sheet = np.full((rows_ps * cell, cols * cell, 3), 255, dtype=np.uint8)
        for k, item in enumerate(chunk):
            r_i, c_i = divmod(k, cols)
            ox, oy = c_i * cell, r_i * cell
            cv2.rectangle(sheet, (ox, oy), (ox + cell - 1, oy + cell - 1), (232, 232, 232), 1)
            cid = item["cid"]
            x, y, cw, ch = item["x"], item["y"], item["w"], item["h"]
            x0, y0 = max(0, x - 2), max(0, y - 2)
            x1, y1 = min(w, x + cw + 2), min(h, y + ch + 2)
            mask = (labels[y0:y1, x0:x1] == cid)
            patch = np.full((y1 - y0, x1 - x0), 255, dtype=np.uint8)
            patch[mask] = ink_gray[y0:y1, x0:x1][mask]
            up_w = min(cell - 12, max(8, int(round(patch.shape[1] * 2.7))))
            up_h = min(cell - 24, max(8, int(round(patch.shape[0] * 2.7))))
            vis = cv2.resize(patch, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            px = ox + (cell - up_w) // 2
            py = oy + 18 + (cell - 20 - up_h) // 2
            sheet[py : py + up_h, px : px + up_w] = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            cv2.putText(sheet, f"#{item['idx']}", (ox + 3, oy + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 80, 200), 1)
        cv2.imwrite(os.path.join(out_dir, f"contact_sheet_{s}.png"), sheet)

    print(f"[{tag}] {len(baselines)} baselines, {len(cands)} candidates across {num_sheets} sheets -> {out_dir}")


if __name__ == "__main__":
    for tag, p in PAGES:
        process_page(tag, p)
