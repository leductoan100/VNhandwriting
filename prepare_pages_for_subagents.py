"""
Pre-processes all 3 unique uploaded pages (representing all 5 uploaded photos) into:
1. Illumination-normalized & dotted-line-cleaned images
2. Numbered connected-component candidate sheets (PNG) + bbox JSON metadata
3. Ruler-annotated horizontal half-page strips so subagents can also crop clean letters
   out of cursive words with pixel-exact coordinates.
"""

import json
import math
import os
import cv2
import numpy as np

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
PAGES = [
    ("p1", os.path.join(PROJ, "sample_pages", "page1_camket.jpg"), False),
    ("p2", os.path.join(PROJ, "sample_pages", "page2_so63.jpg"), True),
    ("p3", os.path.join(PROJ, "sample_pages", "page3_so60.jpg"), True),
]


def clean_page(img_path: str, is_notebook: bool):
    bgr = cv2.imread(img_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Crop notebook page interior slightly on p2/p3 to exclude laptop keyboard / desk edges
    if is_notebook:
        x0, x1 = int(w * 0.14), int(w * 0.95)
        y0, y1 = int(h * 0.14), int(h * 0.86)
        bgr = bgr[y0:y1, x0:x1]
        gray = gray[y0:y1, x0:x1]

    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    norm = cv2.divide(gray, bg, scale=255)

    # Adaptive binary ink mask
    thresh_c = 13 if not is_notebook else 15
    bw = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, thresh_c
    )

    if is_notebook:
        # Remove tiny isolated notebook ruler dots (area <= 5px along horizontal rows)
        num_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw)
        cleaned = np.zeros_like(bw)
        for i in range(1, num_l):
            area = st[i, cv2.CC_STAT_AREA]
            cw = st[i, cv2.CC_STAT_WIDTH]
            ch = st[i, cv2.CC_STAT_HEIGHT]
            # Dotted lines are tiny 1-3px dots or very thin horizontal rule at header
            if area <= 6 and cw <= 4 and ch <= 3:
                continue
            if cw > 140 and ch <= 4:
                continue
            cleaned[lbl == i] = 255
        bw = cleaned

    return bgr, norm, bw


def process_one_page(tag: str, img_path: str, is_notebook: bool):
    out_dir = os.path.join(PROJ, "work", f"prep_{tag}")
    os.makedirs(out_dir, exist_ok=True)

    bgr, norm, bw = clean_page(img_path, is_notebook)
    cv2.imwrite(os.path.join(out_dir, "clean_norm.png"), norm)
    cv2.imwrite(os.path.join(out_dir, "clean_ink_bw.png"), bw)

    # Save 2 zoomed ruler-annotated horizontal halves (top & bottom) so subagents can read exact (x,y)
    h, w = norm.shape
    mid_y = h // 2
    for part_name, y_start, y_end in [("top", 0, mid_y + 30), ("bottom", max(0, mid_y - 30), h)]:
        strip = cv2.cvtColor(norm[y_start:y_end, :], cv2.COLOR_GRAY2BGR)
        scale = 2
        up = cv2.resize(strip, (w * scale, (y_end - y_start) * scale), interpolation=cv2.INTER_CUBIC)
        # Draw light coordinate grid every 50px in clean_norm coordinates
        for gx in range(0, w, 50):
            px = gx * scale
            cv2.line(up, (px, 0), (px, up.shape[0]), (225, 235, 255), 1)
            cv2.putText(up, str(gx), (px + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 60, 60), 1)
        for gy in range((y_start // 50) * 50, y_end, 50):
            if gy < y_start:
                continue
            py = (gy - y_start) * scale
            cv2.line(up, (0, py), (up.shape[1], py), (225, 235, 255), 1)
            cv2.putText(up, str(gy), (3, py + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 130, 60), 1)
        cv2.imwrite(os.path.join(out_dir, f"ruler_{part_name}.png"), up)

    # Extract connected components as numbered candidates
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    np.save(os.path.join(out_dir, "labels.npy"), labels.astype(np.int32))

    cands = []
    for cid in range(1, num_l):
        x, y, cw, ch, area = [int(v) for v in stats[cid]]
        # Include diacritics/punctuation (area >= 7) up to single/double letters (cw <= 34, ch <= 54)
        if 4 <= ch <= 54 and 2 <= cw <= 34 and area >= 7:
            cands.append({
                "cid": cid,
                "x": x,
                "y": y,
                "w": cw,
                "h": ch,
                "area": area,
                "row_band": y // 36,
            })

    cands.sort(key=lambda d: (d["row_band"], d["x"]))
    for idx, c in enumerate(cands):
        c["idx"] = idx

    with open(os.path.join(out_dir, "candidates.json"), "w", encoding="utf-8") as f:
        json.dump(cands, f, indent=2)

    # Render numbered contact sheets (max 120 items per sheet, 12 cols x 10 rows, 110x110 cell)
    cols, rows_per_sheet, cell = 12, 10, 112
    per_sheet = cols * rows_per_sheet
    num_sheets = max(1, math.ceil(len(cands) / per_sheet))

    for s in range(num_sheets):
        chunk = cands[s * per_sheet : (s + 1) * per_sheet]
        sheet = np.full((rows_per_sheet * cell, cols * cell, 3), 255, dtype=np.uint8)
        for k, item in enumerate(chunk):
            r, c = divmod(k, cols)
            ox, oy = c * cell, r * cell
            cv2.rectangle(sheet, (ox, oy), (ox + cell - 1, oy + cell - 1), (230, 230, 230), 1)

            cid = item["cid"]
            x, y, cw, ch = item["x"], item["y"], item["w"], item["h"]
            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + cw + pad), min(h, y + ch + pad)

            # Show ONLY the masked component so neighbor strokes never confuse inspection
            comp_mask = (labels[y0:y1, x0:x1] == cid).astype(np.uint8) * 255
            # Upscale 2.5x for crisp visual reading
            up_w = min(cell - 16, max(8, int(round(comp_mask.shape[1] * 2.6))))
            up_h = min(cell - 28, max(8, int(round(comp_mask.shape[0] * 2.6))))
            ink_vis = 255 - cv2.resize(comp_mask, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            ink_bgr = cv2.cvtColor(ink_vis, cv2.COLOR_GRAY2BGR)

            px = ox + (cell - up_w) // 2
            py = oy + 20 + (cell - 22 - up_h) // 2
            sheet[py : py + up_h, px : px + up_w] = ink_bgr
            cv2.putText(
                sheet,
                f"#{item['idx']}",
                (ox + 4, oy + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (30, 80, 200),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(os.path.join(out_dir, f"contact_sheet_{s}.png"), sheet)

    print(f"[{tag}] Saved {len(cands)} candidates across {num_sheets} contact sheets in {out_dir}")


if __name__ == "__main__":
    for tag, path, is_nb in PAGES:
        process_one_page(tag, path, is_nb)
