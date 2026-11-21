"""
Extracts all 29 Vietnamese cursive reference characters & modifiers from the user's uploaded
reference alphabet chart (`canonical_pages/ref_alphabet.jpg`: white cursive letters on dark green board):
Row 0: a, ă, â, b, c, d, đ
Row 1: e, ê, g, h, i, k, l, m
Row 2: n, o, ô, ơ, p, q, r
Row 3: s, t, u, ư, v, x, y

Saves clean high-resolution masks & metadata into `work/ref_alphabet/` and builds a visual verification sheet.
"""

import json
import os
import cv2
import numpy as np

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
REF_IMG = os.path.join(PROJ, "canonical_pages", "ref_alphabet.jpg")
OUT_DIR = os.path.join(PROJ, "work", "ref_alphabet")

EXPECTED_ROWS = [
    ["a", "uni0103", "uni00E2", "b", "c", "d", "dcroat"],
    ["e", "uni00EA", "g", "h", "i", "k", "l", "m"],
    ["n", "o", "uni00F4", "uni01A1", "p", "q", "r"],
    ["s", "t", "u", "uni01B0", "v", "x", "y"],
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bgr = cv2.imread(REF_IMG)
    h, w = bgr.shape[:2]

    # White chalk/ink on dark green (#1d3f22): R and B channels have massive contrast!
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    whiteness = 0.55 * r + 0.45 * b - 0.18 * g
    whiteness = np.clip((whiteness - 32.0) * (255.0 / 165.0), 0.0, 255.0).astype(np.uint8)

    # Ignore tiny rounded black artifact at bottom-right corner (x > w-18, y > h-95)
    whiteness[h - 100 :, w - 20 :] = 0

    _, bw = cv2.threshold(whiteness, 88, 255, cv2.THRESH_BINARY)

    # Group connected components into the 4 horizontal rows, merging floating dots/diacritics (ă, â, ê, i, ô)
    # vertically with the letter body directly below them!
    nl, lbl, st, cent = cv2.connectedComponentsWithStats(bw)
    comps = []
    for cid in range(1, nl):
        x, y, cw, ch, area = [int(v) for v in st[cid]]
        if area < 12 or x > w - 18:
            continue
        comps.append({
            "cids": [cid],
            "x0": x,
            "y0": y,
            "x1": x + cw,
            "y1": y + ch,
            "cx": float(cent[cid][0]),
            "cy": float(cent[cid][1]),
            "area": area,
        })

    # Separate main letter bodies (height >= 36px) vs small upper marks/dots (height < 36px)
    bodies = [c for c in comps if (c["y1"] - c["y0"]) >= 36]
    marks = [c for c in comps if (c["y1"] - c["y0"]) < 36]

    # Attach each floating mark/dot (ă, â, ê, i, ô) to the body directly beneath it!
    for mk in marks:
        best_b = None
        best_d = 1e9
        for bd in bodies:
            dx = abs(mk["cx"] - 0.5 * (bd["x0"] + bd["x1"]))
            dy = bd["y0"] - mk["y1"]
            if dx < 45 and -15 <= dy <= 55:
                d = dx + 0.8 * abs(dy)
                if d < best_d:
                    best_d = d
                    best_b = bd
        if best_b is not None:
            best_b["cids"].extend(mk["cids"])
            best_b["mark_cids"] = best_b.get("mark_cids", []) + mk["cids"]
            best_b["body_y0"] = best_b["y0"]
            best_b["x0"] = min(best_b["x0"], mk["x0"])
            best_b["y0"] = min(best_b["y0"], mk["y0"])
            best_b["x1"] = max(best_b["x1"], mk["x1"])
            best_b["y1"] = max(best_b["y1"], mk["y1"])

    # Cluster `bodies` into 4 rows by baseline/vertical band
    # Row y-centers on the 536px-tall image are roughly ~65, ~195, ~335, ~465
    row_bands = [(0, 138), (138, 278), (278, 405), (405, h)]
    extracted_meta = {}
    sheet_cells = []

    for r_idx, (ry0, ry1) in enumerate(row_bands):
        expected = EXPECTED_ROWS[r_idx]
        row_items = [
            b for b in bodies
            if ry0 <= (0.4 * b.get("body_y0", b["y0"]) + 0.6 * min(b["y1"], ry1 + 25)) < ry1 + 15
        ]
        # More robust row assignment using x-height center:
        row_items = []
        for b in bodies:
            if b.get("_assigned"):
                continue
            by_top = b.get("body_y0", b["y0"])
            # Check vertical overlap with [ry0, ry1]
            ov = min(b["y1"], ry1) - max(by_top, ry0)
            if ov > 28:
                row_items.append(b)
                b["_assigned"] = True

        row_items.sort(key=lambda d: d["x0"])
        print(f"Row {r_idx}: found {len(row_items)} glyphs (expected {len(expected)}: {expected})")
        if len(row_items) != len(expected):
            raise RuntimeError(f"Row {r_idx} count mismatch: got {len(row_items)}, expected {len(expected)}")

        # Compute baseline of this row from non-descender letters (e.g. a, c, d, e, m, n, o, r, s, t, u, v, x)
        non_desc_y1s = []
        for gname, item in zip(expected, row_items):
            if gname not in ("g", "p", "q", "y", "b"):
                non_desc_y1s.append(item["y1"])
        row_baseline_y = float(np.median(non_desc_y1s))

        for gname, item in zip(expected, row_items):
            mask_full = np.zeros_like(bw)
            gray_full = np.zeros_like(whiteness)
            for cid in item["cids"]:
                mask_full[lbl == cid] = 255
                gray_full[lbl == cid] = whiteness[lbl == cid]

            x0, y0, x1, y1 = item["x0"], item["y0"], item["x1"], item["y1"]
            crop_bw = mask_full[y0:y1, x0:x1]
            crop_gr = gray_full[y0:y1, x0:x1]
            ch_px = max(1, y1 - y0)
            bratio = float((y1 - row_baseline_y) / ch_px)

            fname_bw = f"ref_{gname}_bw.png"
            fname_gr = f"ref_{gname}_gray.png"
            cv2.imwrite(os.path.join(OUT_DIR, fname_bw), crop_bw)
            cv2.imwrite(os.path.join(OUT_DIR, fname_gr), crop_gr)

            extracted_meta[gname] = {
                "glyph_name": gname,
                "bw_file": fname_bw,
                "gray_file": fname_gr,
                "w": int(x1 - x0),
                "h": int(y1 - y0),
                "baseline_ratio_from_bottom": round(bratio, 4),
            }
            sheet_cells.append((gname, crop_gr, bratio))

            # Also save isolated floating modifiers (`mark_breve` from ă, `mark_circumflex` from â, `dotlessi` from i)
            if gname == "uni0103" and item.get("mark_cids"):
                mk_m = np.zeros_like(bw)
                for mcid in item["mark_cids"]:
                    mk_m[lbl == mcid] = 255
                ys, xs = np.where(mk_m > 0)
                cv2.imwrite(os.path.join(OUT_DIR, "ref_mark_breve_bw.png"), mk_m[ys.min():ys.max()+1, xs.min():xs.max()+1])
                extracted_meta["mark_breve"] = {"glyph_name": "mark_breve", "bw_file": "ref_mark_breve_bw.png", "baseline_ratio_from_bottom": 0.0}
            elif gname == "uni00E2" and item.get("mark_cids"):
                mk_m = np.zeros_like(bw)
                for mcid in item["mark_cids"]:
                    mk_m[lbl == mcid] = 255
                ys, xs = np.where(mk_m > 0)
                cv2.imwrite(os.path.join(OUT_DIR, "ref_mark_circumflex_bw.png"), mk_m[ys.min():ys.max()+1, xs.min():xs.max()+1])
                extracted_meta["mark_circumflex"] = {"glyph_name": "mark_circumflex", "bw_file": "ref_mark_circumflex_bw.png", "baseline_ratio_from_bottom": 0.0}
            elif gname == "i" and item.get("mark_cids"):
                stem_m = mask_full.copy()
                stem_g = gray_full.copy()
                for mcid in item["mark_cids"]:
                    stem_m[lbl == mcid] = 0
                    stem_g[lbl == mcid] = 0
                ys, xs = np.where(stem_m > 0)
                cv2.imwrite(os.path.join(OUT_DIR, "ref_dotlessi_bw.png"), stem_m[ys.min():ys.max()+1, xs.min():xs.max()+1])
                cv2.imwrite(os.path.join(OUT_DIR, "ref_dotlessi_gray.png"), stem_g[ys.min():ys.max()+1, xs.min():xs.max()+1])
                extracted_meta["dotlessi"] = {
                    "glyph_name": "dotlessi",
                    "bw_file": "ref_dotlessi_bw.png",
                    "gray_file": "ref_dotlessi_gray.png",
                    "baseline_ratio_from_bottom": 0.0,
                }

    with open(os.path.join(OUT_DIR, "ref_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(extracted_meta, f, indent=2, ensure_ascii=False)

    # Render verification sheet with baseline indicator line
    cols, rows_s, cell = 8, 4, 140
    sheet = np.full((rows_s * cell, cols * cell, 3), 255, dtype=np.uint8)
    for idx, (gname, cgr, br) in enumerate(sheet_cells):
        r_i, c_i = divmod(idx, cols)
        ox, oy = c_i * cell, r_i * cell
        cv2.rectangle(sheet, (ox, oy), (ox + cell - 1, oy + cell - 1), (225, 230, 238), 1)
        base_y = oy + int(cell * 0.72)
        cv2.line(sheet, (ox + 8, base_y), (ox + cell - 8, base_y), (220, 180, 180), 1)

        ch_g, cw_g = cgr.shape
        sc = min(85.0 / max(1, ch_g), 95.0 / max(1, cw_g), 1.0)
        nw, nh = max(8, int(round(cw_g * sc))), max(8, int(round(ch_g * sc)))
        vis = 255 - cv2.resize(cgr, (nw, nh), interpolation=cv2.INTER_AREA)
        px = ox + (cell - nw) // 2
        py = int(round(base_y - nh * (1.0 - br)))
        py = max(oy + 18, min(oy + cell - nh - 2, py))
        sub = sheet[py : py + nh, px : px + nw]
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        np.minimum(sub, vis_bgr, out=sub)
        cv2.putText(sheet, gname, (ox + 6, oy + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 70, 190), 1)

    sheet_path = os.path.join(OUT_DIR, "ref_verify_sheet.png")
    cv2.imwrite(sheet_path, sheet)
    print(f"Extracted {len(extracted_meta)} reference templates -> {OUT_DIR}")


if __name__ == "__main__":
    main()
