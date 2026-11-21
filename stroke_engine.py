"""
Stroke & Authentic Ballpoint Handwriting Contour Engine (v2) for TrueType (.ttf) & Live Vector Atlas.
Features:
1. Optical-density (`crops_gray`) + topological-skeleton (`crops_bw`) ballpoint stroke reconstruction:
   - Eliminates low-res camera pixel staircasing while preserving authentic uneven thick-thin
     ballpoint pressure (thicker firm downstrokes, delicate thin upward connectors & loops).
2. 10-pass Taubin (lambda=+0.50, mu=-0.524) zero-shrinkage curvature smoothing + C1 quadratic B-splines.
3. Exact ink-outward unit normals (nx, ny) + local stroke half-width (r_local) extraction per control point
   so the Word Processor can smoothly adjust Stroke Weight ("Độ dày nét") and Stroke Uniformity
   ("Độ đồng nhất nét dày/mỏng") in real time with zero topological artifacts.
4. Cursive entry/exit anchor detection & smooth upward hairline exit-connector synthesis.
"""

import hashlib
import math
import cv2
import numpy as np
from fontTools.pens.ttGlyphPen import TTGlyphPen


def _seed_from_tag(tag: str) -> int:
    return int(hashlib.md5(tag.encode("utf-8")).hexdigest()[:8], 16)


def catmull_rom_chain(pts: np.ndarray, samples_per_seg: int = 24) -> np.ndarray:
    """Interpolate (N, D) control points using centripetal Catmull-Rom splines."""
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n == 1:
        return pts.copy()
    if n == 2:
        t = np.linspace(0.0, 1.0, samples_per_seg)[:, None]
        return pts[0] * (1.0 - t) + pts[1] * t

    p0 = 2.0 * pts[0] - pts[1]
    pn = 2.0 * pts[-1] - pts[-2]
    ext = np.vstack([p0, pts, pn])

    out = []
    alpha = 0.5
    for i in range(n - 1):
        P0, P1, P2, P3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]

        def tj(ti, pa, pb):
            d = np.linalg.norm(pb[:2] - pa[:2])
            return ti + max(d, 1e-3) ** alpha

        t0 = 0.0
        t1 = tj(t0, P0, P1)
        t2 = tj(t1, P1, P2)
        t3 = tj(t2, P2, P3)

        t = np.linspace(t1, t2, samples_per_seg, endpoint=(i == n - 2))[:, None]
        A1 = (t1 - t) / (t1 - t0) * P0 + (t - t0) / (t1 - t0) * P1
        A2 = (t2 - t) / (t2 - t1) * P1 + (t - t1) / (t2 - t1) * P2
        A3 = (t3 - t) / (t3 - t2) * P2 + (t - t2) / (t3 - t2) * P3
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        C = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
        out.append(C)
    return np.vstack(out)


def perturb_strokes(strokes, variant_idx: int, glyph_tag: str, wobble_scale: float = 1.0):
    """Create natural stroke-level variation across 5 variants when structural fallback is used."""
    rng = np.random.RandomState(_seed_from_tag(f"{glyph_tag}_v5_{variant_idx}"))
    slant_deltas = [-0.024, 0.012, -0.008, 0.026, 0.004]
    width_scales = [0.95, 1.03, 0.99, 1.05, 0.97]
    height_scales = [1.02, 0.985, 1.01, 0.99, 1.025]

    vi = variant_idx % 5
    d_slant = slant_deltas[vi] + rng.uniform(-0.014, 0.014) * wobble_scale
    sx = width_scales[vi] * (1.0 + rng.uniform(-0.032, 0.032) * wobble_scale)
    sy = height_scales[vi] * (1.0 + rng.uniform(-0.024, 0.024) * wobble_scale)

    out_strokes = []
    for s_idx, st in enumerate(strokes):
        arr = np.asarray(st, dtype=np.float64).copy()
        if arr.shape[1] == 2:
            press = np.ones((len(arr), 1), dtype=np.float64)
            if len(arr) >= 3:
                press[0, 0] = 0.72
                press[-1, 0] = 0.65
            arr = np.hstack([arr, press])

        dx_s = rng.uniform(-5.5, 5.5) * wobble_scale if s_idx > 0 else 0.0
        dy_s = rng.uniform(-5.5, 5.5) * wobble_scale if s_idx > 0 else 0.0

        n = len(arr)
        phase_x = rng.uniform(0, 2 * math.pi)
        phase_y = rng.uniform(0, 2 * math.pi)
        amp = (2.5 + 0.95 * vi) * wobble_scale

        for i in range(n):
            u = i / max(1, n - 1)
            x, y, _ = arr[i]
            wx = amp * math.sin(u * math.pi * 1.7 + phase_x) + rng.uniform(-1.4, 1.4) * wobble_scale
            wy = amp * 0.85 * math.cos(u * math.pi * 1.5 + phase_y) + rng.uniform(-1.4, 1.4) * wobble_scale
            if i == n - 1 and n >= 3:
                wx += rng.uniform(-5.5, 7.5) * wobble_scale
                wy += rng.uniform(-4.5, 6.5) * wobble_scale

            arr[i, 0] = (x * sx) + d_slant * y + dx_s + wx
            arr[i, 1] = (y * sy) + dy_s + wy
        out_strokes.append(arr)
    return out_strokes


def render_strokes_to_bitmap(
    strokes,
    base_stroke_width: float = 36.0,
    base_slant: float = 0.21,
    pad: int = 80,
    thick_thin_contrast: float = 0.34,
):
    """
    Rasterize variable-pressure ballpoint strokes onto a y-UP binary ink mask.
    Downstrokes (dy < 0 in y-UP) naturally receive firmer ballpoint width, while
    upward connectors/loops (dy > 0) become thinner hairlines, matching canonical pages c1..c3.
    """
    if not strokes:
        return None, 0, 0

    dense_list = []
    for st in strokes:
        arr = np.asarray(st, dtype=np.float64)
        if arr.shape[1] == 2:
            p = np.ones((len(arr), 1))
            if len(arr) >= 3:
                p[0, 0] = 0.72
                p[-1, 0] = 0.64
            arr = np.hstack([arr, p])
        dense = catmull_rom_chain(arr, samples_per_seg=28)
        dense[:, 0] = dense[:, 0] + base_slant * dense[:, 1]
        dense_list.append(dense)

    all_pts = np.vstack(dense_list)
    min_x = int(math.floor(all_pts[:, 0].min() - base_stroke_width - pad))
    max_x = int(math.ceil(all_pts[:, 0].max() + base_stroke_width + pad))
    min_y = int(math.floor(all_pts[:, 1].min() - base_stroke_width - pad))
    max_y = int(math.ceil(all_pts[:, 1].max() + base_stroke_width + pad))

    w = max(32, max_x - min_x + 1)
    h = max(32, max_y - min_y + 1)
    canvas = np.zeros((h, w), dtype=np.float32)

    for dense in dense_list:
        n = len(dense)
        if n == 1:
            cx = int(round(dense[0, 0] - min_x))
            cy = int(round(dense[0, 1] - min_y))
            r = max(2, int(round(0.5 * base_stroke_width * dense[0, 2])))
            cv2.circle(canvas, (cx, cy), r, 255.0, -1, lineType=cv2.LINE_AA)
            continue

        tangents = np.gradient(dense[:, :2], axis=0)
        norms = np.linalg.norm(tangents, axis=1) + 1e-6
        dy_unit = tangents[:, 1] / norms
        # In y-UP: dy_unit < 0 is a downstroke -> thicker; dy_unit > 0 is an upstroke -> thinner!
        dir_factor = np.clip(1.0 - thick_thin_contrast * dy_unit, 0.54, 1.38)

        for i in range(n):
            cx = int(round(dense[i, 0] - min_x))
            cy = int(round(dense[i, 1] - min_y))
            rad = max(2, int(round(0.5 * base_stroke_width * dense[i, 2] * dir_factor[i])))
            cv2.circle(canvas, (cx, cy), rad, 255.0, -1, lineType=cv2.LINE_AA)

    canvas = cv2.GaussianBlur(canvas, (7, 7), 1.35)
    _, mask = cv2.threshold(canvas, 116.0, 255, cv2.THRESH_BINARY)
    return mask.astype(np.uint8), min_x, min_y


def _zhang_suen_skeleton(bw_small: np.ndarray) -> np.ndarray:
    """Fast vectorized Zhang-Suen 1-pixel topological skeletonization."""
    img = (bw_small > 0).astype(np.uint8)
    img = np.pad(img, 1, mode="constant", constant_values=0)
    changed = True
    iters = 0
    while changed and iters < 60:
        changed = False
        iters += 1
        for step in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            C = img[1:-1, 1:-1]

            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m1 = P2 * P4 * P6
                m2 = P4 * P6 * P8
            else:
                m1 = P2 * P4 * P8
                m2 = P2 * P6 * P8

            cond = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & (m1 == 0) & (m2 == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
    return img[1:-1, 1:-1] * 255


def reconstruct_authentic_ballpoint_mask(
    raw_bw: np.ndarray,
    raw_gray: np.ndarray = None,
    nw: int = 240,
    nh: int = 330,
    min_thin_halfwidth: float = 9.5,
    preserve_dots: bool = False,
) -> np.ndarray:
    """
    Reconstruct a silky-smooth UPM-resolution ink mask from a real handwriting crop while
    AUTHENTICALLY PRESERVING the user's natural thick-and-thin ballpoint stroke modulation!
    - Uses continuous optical density `raw_gray` (when available) inside the ROI of `raw_bw`
      so firm downstrokes retain fuller optical width while light upward hairlines stay slender.
    - Protects inner counter holes (a, e, o, d, b, g, 0, 6, 8, 9) from clogging.
    - Applies a thin-hairline topological safeguard (`min_thin_halfwidth`) ONLY so delicate
      upward connectors never break into disconnected fragments, WITHOUT flattening thick strokes!
    """
    pad = 64
    scale_factor = nh / max(1.0, float(raw_bw.shape[0]))

    bw_clean = ((raw_bw > 80).astype(np.uint8)) * 255
    if raw_gray is not None and raw_gray.shape == raw_bw.shape and np.any(bw_clean > 0):
        # Auto-detect paper-polarity (0=ink, 255=white bg, like ink_gray.png) vs ink-polarity (255=ink, 0=bg)
        ink_mean = float(np.mean(raw_gray[bw_clean > 0]))
        bg_mean = float(np.mean(raw_gray[bw_clean == 0])) if np.any(bw_clean == 0) else 255.0
        g_pos = (255.0 - raw_gray.astype(np.float32)) if ink_mean < bg_mean else raw_gray.astype(np.float32)
        if float(np.max(g_pos)) > 20.0:
            # Isolate strictly within a 2px halo of raw_bw so neighbor strokes never leak in
            roi = cv2.dilate(bw_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            g_masked = np.where(roi > 0, g_pos, 0.0)
            p92 = float(np.percentile(g_masked[roi > 0], 92)) if np.any(roi > 0) else 200.0
            g_norm = np.clip(g_masked * (245.0 / max(45.0, p92)), 0.0, 255.0)
            src_field = (0.62 * g_norm + 0.38 * bw_clean.astype(np.float32)).astype(np.uint8)
        else:
            src_field = bw_clean
    else:
        src_field = bw_clean

    # 1. Pre-smooth at 3x source resolution & detect inner counter holes before upscaling
    pre_w = max(8, src_field.shape[1] * 3)
    pre_h = max(8, src_field.shape[0] * 3)
    pre_bw_3x = cv2.resize(bw_clean, (pre_w, pre_h), interpolation=cv2.INTER_CUBIC)
    pre_bw_3x = cv2.GaussianBlur(pre_bw_3x, (5, 5), 1.0)
    _, pre_bw_bin = cv2.threshold(pre_bw_3x, 112, 255, cv2.THRESH_BINARY)

    cnts0, hier0 = cv2.findContours(pre_bw_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hole_mask_up = np.zeros((nh + 2 * pad, nw + 2 * pad), dtype=np.uint8)
    if hier0 is not None:
        for idx, cnt in enumerate(cnts0):
            if hier0[0][idx][3] != -1 and cv2.contourArea(cnt) >= 4.0:
                pts_up = cnt.astype(np.float64)
                pts_up[:, 0, 0] = pts_up[:, 0, 0] * (nw / float(pre_w)) + pad
                pts_up[:, 0, 1] = pts_up[:, 0, 1] * (nh / float(pre_h)) + pad
                cv2.drawContours(hole_mask_up, [np.round(pts_up).astype(np.int32)], -1, 255, -1)
        if np.any(hole_mask_up):
            hole_mask_up = cv2.erode(hole_mask_up, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            hole_mask_up = cv2.GaussianBlur(hole_mask_up, (11, 11), 2.5)

    # 2. Upscale continuous density field & smooth pixel staircasing via adaptive SDF
    pre_field = cv2.resize(src_field, (pre_w, pre_h), interpolation=cv2.INTER_CUBIC)
    pre_field = cv2.GaussianBlur(pre_field, (5, 5), 0.95)
    up = cv2.resize(pre_field, (nw, nh), interpolation=cv2.INTER_CUBIC)

    canvas = np.zeros((nh + 2 * pad, nw + 2 * pad), dtype=np.float32)
    canvas[pad : pad + nh, pad : pad + nw] = up.astype(np.float32)

    sigma_sdf = float(np.clip(0.42 * scale_factor, 3.6, 11.5))
    k_sdf = int(math.ceil(sigma_sdf * 4)) | 1
    sdf_smooth = cv2.GaussianBlur(canvas, (k_sdf, k_sdf), sigma_sdf)

    if preserve_dots or max(nw, nh) < 105:
        _, bw_dot = cv2.threshold(sdf_smooth, 108.0, 255, cv2.THRESH_BINARY)
        return bw_dot.astype(np.uint8)

    # 3. Thin-hairline continuity safeguard along the topological skeleton of `bw_clean`
    #    Ensures delicate upward connectors remain at least `2 * min_thin_halfwidth` (~19 UPM)
    #    wide without altering thicker downstrokes (~36-52 UPM)!
    up_bin_ref = cv2.resize(pre_bw_bin, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ref_canvas = np.zeros((nh + 2 * pad, nw + 2 * pad), dtype=np.uint8)
    ref_canvas[pad : pad + nh, pad : pad + nw] = up_bin_ref

    sk_scale = 0.25
    sw_small = max(12, int(round(ref_canvas.shape[1] * sk_scale)))
    sh_small = max(12, int(round(ref_canvas.shape[0] * sk_scale)))
    small_bw = cv2.resize(ref_canvas, (sw_small, sh_small), interpolation=cv2.INTER_AREA)
    _, small_bw = cv2.threshold(small_bw, 90, 255, cv2.THRESH_BINARY)
    skel_small = _zhang_suen_skeleton(small_bw)

    combined = sdf_smooth.copy()
    if np.count_nonzero(skel_small) >= 4:
        sy_idx, sx_idx = np.where(skel_small > 0)
        skel_up_inv = np.full(ref_canvas.shape, 255, dtype=np.uint8)
        up_xs = np.clip(np.round((sx_idx + 0.5) / sk_scale).astype(np.int32), 0, ref_canvas.shape[1] - 1)
        up_ys = np.clip(np.round((sy_idx + 0.5) / sk_scale).astype(np.int32), 0, ref_canvas.shape[0] - 1)
        for px, py in zip(up_xs, up_ys):
            cv2.circle(skel_up_inv, (int(px), int(py)), 1, 0, -1)

        dist_to_skel = cv2.distanceTransform(skel_up_inv, cv2.DIST_L2, 5)
        hairline_floor = np.clip((min_thin_halfwidth + 2.8 - dist_to_skel) / 5.6, 0.0, 1.0) * 235.0
        hairline_floor = cv2.GaussianBlur(hairline_floor, (9, 9), 2.0)
        # Take soft maximum so thick strokes stay thick and ultra-faint hairlines stay unbroken!
        combined = np.maximum(combined, hairline_floor)

    if np.any(hole_mask_up > 35):
        combined = np.minimum(combined, 255.0 - hole_mask_up.astype(np.float32) * 0.88)

    combined = cv2.GaussianBlur(combined, (9, 9), 2.0)
    _, final_bw = cv2.threshold(combined, 110.0, 255, cv2.THRESH_BINARY)
    return final_bw.astype(np.uint8)


def smooth_photo_mask_to_pen_strokes(
    raw_crop: np.ndarray,
    nw: int,
    nh: int,
    target_halfwidth: float = 18.0,
    preserve_dots: bool = False,
    raw_gray: np.ndarray = None,
) -> np.ndarray:
    """Backward-compatible entry point preserving authentic uneven ballpoint stroke thickness."""
    min_hw = min(11.0, max(8.5, target_halfwidth * 0.52))
    return reconstruct_authentic_ballpoint_mask(
        raw_bw=raw_crop,
        raw_gray=raw_gray,
        nw=nw,
        nh=nh,
        min_thin_halfwidth=min_hw,
        preserve_dots=preserve_dots,
    )


def detect_cursive_anchors(mask_yup: np.ndarray, ox: int, oy: int, gname: str) -> dict:
    """
    Detect natural cursive entry `(x_in, y_in)` and exit `(x_out, y_out)` stroke anchors
    (in UPM coordinates, y-UP) on a base glyph mask BEFORE adding upper/lower diacritics.
    """
    ys, xs = np.where(mask_yup > 0)
    if len(xs) == 0:
        return {"x_in": 24, "y_in": 120, "x_out": 200, "y_out": 120, "exit_type": "low"}

    x_upm = xs.astype(np.float64) + ox
    y_upm = ys.astype(np.float64) + oy
    xmin, xmax = float(x_upm.min()), float(x_upm.max())
    span_w = max(20.0, xmax - xmin)

    # 1. Left entry anchor (inside x-height zone 20..255 UPM on left 35% of glyph)
    in_band = (y_upm >= 18.0) & (y_upm <= 255.0) & (x_upm <= xmin + 0.38 * span_w)
    if not np.any(in_band):
        in_band = (y_upm >= -20.0) & (y_upm <= 310.0) & (x_upm <= xmin + 0.45 * span_w)
    if np.any(in_band):
        bx = x_upm[in_band]
        by = y_upm[in_band]
        # Prefer mid-low entry region (75..185 UPM) if ink exists there
        mid_in = (by >= 65.0) & (by <= 195.0) & (bx <= float(np.percentile(bx, 35)) + 14.0)
        if np.any(mid_in):
            x_in = float(np.percentile(bx[mid_in], 25)) + 8.0
            y_in = float(np.median(by[mid_in]))
        else:
            left_edge = bx <= (bx.min() + 18.0)
            x_in = float(bx.min()) + 9.0
            y_in = float(np.median(by[left_edge]))
    else:
        x_in = xmin + 10.0
        y_in = 120.0

    # 2. Right exit anchor
    base_letter = gname.split(".")[0]
    high_exit_letters = {"o", "v", "w"}
    exit_type = "high" if base_letter in high_exit_letters else "low"

    if exit_type == "high":
        out_band = (y_upm >= 105.0) & (y_upm <= 285.0) & (x_upm >= xmax - 0.36 * span_w)
    else:
        out_band = (y_upm >= -15.0) & (y_upm <= 205.0) & (x_upm >= xmax - 0.36 * span_w)

    if not np.any(out_band):
        out_band = (y_upm >= -30.0) & (y_upm <= 290.0) & (x_upm >= xmax - 0.42 * span_w)

    if np.any(out_band):
        ox_pts = x_upm[out_band]
        oy_pts = y_upm[out_band]
        right_tip = ox_pts >= (ox_pts.max() - 18.0)
        x_out = float(ox_pts.max()) - 8.0
        y_out = float(np.median(oy_pts[right_tip]))
    else:
        x_out = xmax - 8.0
        y_out = 120.0

    return {
        "x_in": int(round(x_in)),
        "y_in": int(round(np.clip(y_in, 15.0, 255.0))),
        "x_out": int(round(x_out)),
        "y_out": int(round(np.clip(y_out, 10.0, 265.0))),
        "exit_type": exit_type,
    }


def add_cursive_exit_connector(
    mask_yup: np.ndarray,
    ox: int,
    oy: int,
    anchors: dict,
    target_end_x: int,
    y_join: float = 128.0,
    connector_halfwidth: float = 9.8,
):
    """
    Append a smooth, delicate upward-sweeping cursive exit hairline onto a medial lowercase
    glyph mask so consecutive lowercase letters connect seamlessly in standard `.ttf` shapers.
    """
    x0 = float(anchors["x_out"])
    y0 = float(anchors["y_out"])
    x3 = float(max(x0 + 18.0, target_end_x))
    y3 = float(y_join)

    dx = x3 - x0
    if anchors.get("exit_type") == "high":
        ctrl = np.array([
            [x0, y0],
            [x0 + 0.36 * dx, y0 - 0.22 * (y0 - y3) - 8.0],
            [x0 + 0.72 * dx, y3 - 6.0],
            [x3, y3],
        ], dtype=np.float64)
    else:
        dip_y = max(8.0, min(y0, y3) - 6.0) if y0 < 90.0 else 0.5 * (y0 + y3) - 8.0
        ctrl = np.array([
            [x0, y0],
            [x0 + 0.34 * dx, dip_y],
            [x0 + 0.70 * dx, y0 + 0.68 * (y3 - y0)],
            [x3, y3],
        ], dtype=np.float64)

    dense = catmull_rom_chain(ctrl, samples_per_seg=18)
    pad_r = int(math.ceil(max(0.0, x3 + connector_halfwidth + 16.0 - (ox + mask_yup.shape[1]))))
    pad_t = int(math.ceil(max(0.0, max(y0, y3) + connector_halfwidth + 16.0 - (oy + mask_yup.shape[0]))))
    pad_b = int(math.ceil(max(0.0, oy - (min(y0, y3) - connector_halfwidth - 16.0))))

    h, w = mask_yup.shape
    new_h = h + pad_t + pad_b
    new_w = w + pad_r
    new_ox = ox
    new_oy = oy - pad_b

    canvas = np.zeros((new_h, new_w), dtype=np.float32)
    canvas[pad_b : pad_b + h, :w] = mask_yup.astype(np.float32)

    n = len(dense)
    for i in range(n):
        u = i / max(1, n - 1)
        # Taper gently from body stroke into thin upward connector hairline
        rad_f = connector_halfwidth * (1.12 - 0.18 * math.sin(u * math.pi))
        cx = int(round(dense[i, 0] - new_ox))
        cy = int(round(dense[i, 1] - new_oy))
        if 0 <= cx < new_w and 0 <= cy < new_h:
            cv2.circle(canvas, (cx, cy), max(2, int(round(rad_f))), 255.0, -1, lineType=cv2.LINE_AA)

    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.0)
    _, out = cv2.threshold(canvas, 114.0, 255, cv2.THRESH_BINARY)
    return out.astype(np.uint8), new_ox, new_oy


def _signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _taubin_smooth_closed_contour(pts: np.ndarray, step: float = 12.0, passes: int = 10) -> np.ndarray:
    """
    Uniform arc-length resampling + 10-pass Taubin (lambda=+0.50, mu=-0.524) zero-shrinkage
    curvature smoothing: removes bumpy pixel waviness without shrinking thin strokes.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 4:
        return pts
    closed = np.vstack([pts, pts[0]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    perim = float(np.sum(seg_lens))
    if perim < 16.0:
        return pts

    num_samples = max(8, int(round(perim / step)))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, perim, num_samples, endpoint=False)
    rx = np.interp(targets, cum, closed[:, 0])
    ry = np.interp(targets, cum, closed[:, 1])
    res = np.column_stack([rx, ry])

    lam = 0.50
    mu = -0.524
    for _ in range(passes):
        lap1 = 0.5 * (np.roll(res, 1, axis=0) + np.roll(res, -1, axis=0)) - res
        res = res + lam * lap1
        lap2 = 0.5 * (np.roll(res, 1, axis=0) + np.roll(res, -1, axis=0)) - res
        res = res + mu * lap2
    return res


def bitmap_to_ttglyph_and_atlas(mask_yup: np.ndarray, origin_x: int, origin_y: int, step: float = 12.0):
    """
    Convert a y-UP binary ink mask into:
    1. Silky-smooth TrueType TTGlyph (CW outer / CCW inner quadratic B-splines),
    2. Bounding box `(xmin, ymin, xmax, ymax)`, AND
    3. Compact vector atlas contours with per-control-point ink-outward unit normal `(nx, ny)`
       and local stroke half-width `r_local` for real-time Stroke Thickness & Uniformity sliders!
    """
    pen = TTGlyphPen(None)
    if mask_yup is None or np.count_nonzero(mask_yup) == 0:
        return pen.glyph(), None, {"c": [], "mr": 170}

    contours, hierarchy = cv2.findContours(mask_yup, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return pen.glyph(), None, {"c": [], "mr": 170}

    edt = cv2.distanceTransform((mask_yup > 0).astype(np.uint8), cv2.DIST_L2, 5)
    mh, mw = mask_yup.shape

    hier = hierarchy[0]
    added = 0
    all_x, all_y = [], []
    atlas_contours = []
    all_radii = []

    for idx, cnt in enumerate(contours):
        area_px = cv2.contourArea(cnt)
        if area_px < 18.0:
            continue

        is_hole = bool(hier[idx][3] != -1)
        pts = cnt[:, 0, :].astype(np.float64)
        pts[:, 0] += origin_x
        pts[:, 1] += origin_y

        sm = _taubin_smooth_closed_contour(pts, step=step, passes=10)
        if len(sm) < 5:
            continue

        sa = _signed_area(sm)
        if not is_hole and sa > 0:
            sm = sm[::-1]
        elif is_hole and sa < 0:
            sm = sm[::-1]

        # Compute ink-outward unit normals: for both CW outer (sa<0) and CCW hole (sa>0) in y-UP,
        # (-ty, +tx) points strictly outward from ink into empty space!
        tangents = np.roll(sm, -1, axis=0) - np.roll(sm, 1, axis=0)
        tnorms = np.hypot(tangents[:, 0], tangents[:, 1]) + 1e-6
        nx_arr = -tangents[:, 1] / tnorms
        ny_arr = tangents[:, 0] / tnorms

        # Measure local stroke half-width at each vertex by marching inward (-n) across the ink
        n_pts = len(sm)
        r_arr = np.zeros(n_pts, dtype=np.float64)
        for k in range(n_pts):
            px0 = sm[k, 0] - origin_x
            py0 = sm[k, 1] - origin_y
            inx = -nx_arr[k]
            iny = -ny_arr[k]
            chord_w = 56.0
            max_edt = 8.0
            for d in range(2, 58, 2):
                sx = int(round(px0 + d * inx))
                sy = int(round(py0 + d * iny))
                if sx < 0 or sx >= mw or sy < 0 or sy >= mh or mask_yup[sy, sx] == 0:
                    chord_w = float(d)
                    break
                ev = float(edt[sy, sx])
                if ev > max_edt:
                    max_edt = ev
            r_est = min(0.5 * chord_w, max_edt + 1.2)
            r_arr[k] = float(np.clip(r_est, 7.5, 32.0))

        # Smooth local radii circularly along contour
        for _ in range(3):
            r_arr = 0.25 * np.roll(r_arr, 1) + 0.50 * r_arr + 0.25 * np.roll(r_arr, -1)

        all_radii.extend(r_arr.tolist())

        hole_rad_cap = 999
        if is_hole:
            hole_rad_cap = max(4, int(round(math.sqrt(max(16.0, abs(sa)) / math.pi) * 0.45)))

        sm_int = [(int(round(p[0])), int(round(p[1]))) for p in sm]
        all_x.extend(p[0] for p in sm_int)
        all_y.extend(p[1] for p in sm_int)

        p_last = sm_int[-1]
        p_first = sm_int[0]
        m0 = (int(round(0.5 * (p_last[0] + p_first[0]))), int(round(0.5 * (p_last[1] + p_first[1]))))
        pen.moveTo(m0)
        pen.qCurveTo(*sm_int, m0)
        pen.closePath()
        added += 1

        # Compact integer encoding for glyph_atlas.json:
        # pts_packed: flat list [x0, y0, nx0_x100, ny0_x100, r0_x10, ...]
        flat_pts = []
        for k in range(n_pts):
            flat_pts.extend([
                sm_int[k][0],
                sm_int[k][1],
                int(round(nx_arr[k] * 100.0)),
                int(round(ny_arr[k] * 100.0)),
                int(round(r_arr[k] * 10.0)),
            ])
        atlas_contours.append({
            "h": 1 if is_hole else 0,
            "hc": hole_rad_cap,
            "p": flat_pts,
        })

    if added == 0:
        return TTGlyphPen(None).glyph(), None, {"c": [], "mr": 170}

    glyph = pen.glyph()
    bbox = (min(all_x), min(all_y), max(all_x), max(all_y))
    median_r_x10 = int(round(float(np.median(all_radii)) * 10.0)) if all_radii else 170
    return glyph, bbox, {"c": atlas_contours, "mr": median_r_x10}


def bitmap_to_ttglyph(mask_yup: np.ndarray, origin_x: int, origin_y: int, step: float = 12.0):
    """Backward-compatible wrapper returning `(ttglyph, bbox)`."""
    glyph, bbox, _ = bitmap_to_ttglyph_and_atlas(mask_yup, origin_x, origin_y, step=step)
    return glyph, bbox


def clean_photo_crop_to_yup_mask(
    bgr_crop: np.ndarray,
    target_height_upm: int = 330,
    baseline_ratio_from_bottom: float = 0.0,
    remove_ruled_lines: bool = True,
):
    """
    Threshold & extract optical density at native photo resolution FIRST, then reconstruct
    smooth uneven-pressure ballpoint strokes via reconstruct_authentic_ballpoint_mask().
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return None, 0, 0

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY) if len(bgr_crop.shape) == 3 else bgr_crop.copy()

    ksize = max(15, (max(gray.shape[:2]) // 2) | 1)
    bg = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    norm = cv2.divide(gray, bg, scale=255)
    ink_opt = np.clip((255.0 - norm.astype(np.float32)) * 1.45, 0.0, 255.0).astype(np.uint8)

    win = max(15, (min(gray.shape[:2]) // 2) | 1)
    if win < 21:
        _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, win, 12)

    if remove_ruled_lines and bw.shape[1] >= 16:
        horiz_len = max(12, int(bw.shape[1] * 0.72))
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
        ruled = cv2.morphologyEx(bw, cv2.MORPH_OPEN, horiz_kernel)
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        strong = cv2.dilate(cv2.erode(bw, vert_kernel), vert_kernel)
        erased = cv2.subtract(ruled, strong)
        bw = cv2.subtract(bw, erased)
        ink_opt[erased > 0] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    clean = np.zeros_like(bw)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 5:
            clean[labels == i] = 255

    ys, xs = np.where(clean > 0)
    if len(xs) == 0:
        return None, 0, 0

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop_bw = clean[y0:y1, x0:x1]
    crop_gray = ink_opt[y0:y1, x0:x1]

    ih, iw = crop_bw.shape
    scale = target_height_upm / max(1.0, float(ih))
    nw = max(20, int(round(iw * scale)))
    nh = max(20, int(round(ih * scale)))

    smooth_mask = reconstruct_authentic_ballpoint_mask(crop_bw, crop_gray, nw, nh)
    ys2, xs2 = np.where(smooth_mask > 0)
    if len(xs2) == 0:
        return None, 0, 0
    tight = smooth_mask[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1]
    th, tw = tight.shape
    pad2 = 24
    final = np.zeros((th + 2 * pad2, tw + 2 * pad2), dtype=np.uint8)
    final[pad2 : pad2 + th, pad2 : pad2 + tw] = tight

    mask_yup = cv2.flip(final, 0)
    origin_x = 26 - pad2
    origin_y = -int(round(th * baseline_ratio_from_bottom)) - pad2
    return mask_yup, origin_x, origin_y
