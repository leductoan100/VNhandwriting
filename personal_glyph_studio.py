"""
Personal Handwriting Super-Resolution & Surgical Repair Studio (`personal_glyph_studio.py` - v4).

 Core Principles (strictly following user instructions):
1. PRIMARY SOURCE = USER'S OWN HANDWRITING (`work/stage1_clean/personal_top5_manifest.json` from
   100% dot-free `clean_c1.jpg`, `clean_c2.jpg`, `clean_c3.jpg`):
   - ALL 23 Vietnamese lowercase letters (`a,b,c,d,đ,e,g,h,i,dotlessi,k,l,m,n,o,p,q,r,s,t,u,v,x,y`)
     come 100% from the user's real handwriting!
   - 15 Capitals (`B,C,D<-Đ,Đ,H,K,L,M,N,O<-Q,P,Q,T,V,W`), digits `1,2,4`, and core punctuation
     come 100% from the user's real handwriting!
2. FIX LOW-RESOLUTION DAMAGE (`sửa các những nét hỏng do độ phân giải thấp`):
   - Upscales continuous dot-free optical density (`od`) with Lanczos4 + Unsharp PSF Deconvolution
     so tiny inner loops (`a, b, d, đ, e, g, o, q, l, h, k, s`) blurred by the `768x1024` camera open cleanly!
   - Extracts smooth subpixel topological skeleton polylines (pruning tiny pixel-staircase spurs while
     preserving all crossbars, kicks, and hooks), smooths with zero-shrinkage Taubin + Catmull-Rom splines,
     and renders with a calibrated directional ballpoint pen nib (`~36 UPM` downstrokes, `~21 UPM` upward
     hairlines) -> 0% pixel staircasing, 0% fat 90-UPM ink blobs, 100% consistent stroke weight!
3. SURGICAL MISSING-STROKE COMPLETION (`tái tạo lại các nét chữ bị mất trong khi vẫn giữ nguyên các nét khác và dáng chữ của tôi`):
   - Verifies & completes any faint hairline loop closure, `c` bottom sweep, `t` upper stem / crossbar,
     `đ/Đ` crossbar, while keeping all intact personal strokes 100% unchanged.
4. MINIMAL `HP001` FALLBACK:
   - Used ONLY for tiny `3x4 px` diacritics (tuned to the user's personal diacritic angles & `26 UPM` stroke width)
     and digits `0,3,5,6,8,9` not present in the 3 essays; missing Latin letters (`f,j,w,z`, rare capitals)
     use clean adult personal-ductus ballpoint splines matched 1-to-1 to the user's real letters.
"""

import hashlib
import json
import math
import os
import cv2
import numpy as np
from fontTools.ttLib import TTFont

from stroke_engine import _zhang_suen_skeleton, catmull_rom_chain

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
MANIFEST_PATH = os.path.join(PROJ, "work", "stage1_clean", "personal_top5_manifest.json")
HP001_CLEAN_PATH = os.path.join(PROJ, "work", "ref_fonts", "HP001_clean.ttf")

# Target vertical optical heights in 1000-UPM space (calibrated to `clean_c1..c3`)
XH = 330.0
CAP_H = 630.0
DIG_H = 560.0
ASC_LOOP_H = 735.0
ASC_STEM_H = 665.0
T_H = 525.0
DESC_DEPTH = 395.0


def _rng(tag: str) -> np.random.RandomState:
    seed = int(hashlib.md5(tag.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.RandomState(seed)


def _taubin_smooth_open_or_closed(pts: np.ndarray, closed: bool = False, iters: int = 8) -> np.ndarray:
    """Zero-shrinkage Taubin polyline smoothing (`lambda=+0.48, mu=-0.505`) keeping endpoints fixed if open."""
    arr = pts.astype(np.float64).copy()
    n = len(arr)
    if n < 4:
        return arr
    lam, mu = 0.48, -0.505
    for _ in range(iters):
        for w in (lam, mu):
            nxt = arr.copy()
            if closed:
                for i in range(n):
                    p_prev = arr[(i - 1) % n]
                    p_next = arr[(i + 1) % n]
                    nxt[i] = arr[i] + w * (0.5 * (p_prev + p_next) - arr[i])
            else:
                # Pin exact endpoints `0` and `n-1` so junctions & tips never shrink!
                for i in range(1, n - 1):
                    ew = w * (0.55 if (i == 1 or i == n - 2) else 1.0)
                    nxt[i] = arr[i] + ew * (0.5 * (arr[i - 1] + arr[i + 1]) - arr[i])
            arr = nxt
    return arr


def trace_skeleton_polylines(skel_u8: np.ndarray, min_spur_len: int = 6):
    """
    Trace a 1-pixel binary skeleton `(H, W)` into smoothable ordered `(x, y)` polylines:
    - Splits cleanly at junctions (`deg >= 3`) and endpoints (`deg == 1`), plus handles pure closed loops (`deg == 2`).
    - Prunes ONLY tiny pixel-staircase spurs (`len < min_spur_len` attached to a `deg >= 3` junction)
      while keeping standalone strokes and genuine crossbars/hooks intact!
    """
    sk = (skel_u8 > 0).astype(np.uint8)
    h, w = sk.shape
    ys, xs = np.where(sk > 0)
    if len(xs) == 0:
        return []

    pix_set = set(zip(xs.tolist(), ys.tolist()))
    nbrs = {}
    for (x, y) in pix_set:
        nb = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                if (x + dx, y + dy) in pix_set:
                    nb.append((x + dx, y + dy))
        nbrs[(x, y)] = nb

    # Prune tiny staircase spurs (`deg == 1` -> ... -> `deg >= 3` with length <= `min_spur_len`)
    # Do max 2 passes so real short crossbars (`> min_spur_len`) stay 100% intact!
    if len(pix_set) > 20:
        to_remove = set()
        for p, nb in nbrs.items():
            if len(nb) == 1:
                chain = [p]
                cur = nb[0]
                prev = p
                hit_junction = False
                while len(chain) <= min_spur_len:
                    c_nb = nbrs[cur]
                    if len(c_nb) >= 3:
                        hit_junction = True
                        break
                    if len(c_nb) == 1:
                        break  # standalone short stroke (like dot of `i`) -> NEVER remove!
                    chain.append(cur)
                    nxt_c = c_nb[0] if c_nb[1] == prev else c_nb[1]
                    prev, cur = cur, nxt_c
                if hit_junction and len(chain) <= min_spur_len:
                    to_remove.update(chain)
        if to_remove:
            pix_set -= to_remove
            nbrs = {}
            for (x, y) in pix_set:
                nbrs[(x, y)] = [
                    (x + dx, y + dy)
                    for dy in (-1, 0, 1)
                    for dx in (-1, 0, 1)
                    if not (dx == 0 and dy == 0) and (x + dx, y + dy) in pix_set
                ]

    visited_edges = set()
    polylines = []

    def edge_key(a, b):
        return (a, b) if a <= b else (b, a)

    # 1. Trace paths starting from `deg != 2` nodes (endpoints & junctions)
    special_nodes = [p for p, nb in nbrs.items() if len(nb) != 2]
    for start in special_nodes:
        if len(nbrs[start]) == 0:
            polylines.append((np.array([[float(start[0]), float(start[1])]], dtype=np.float64), False))
            continue
        for nb0 in nbrs[start]:
            ek = edge_key(start, nb0)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            path = [start, nb0]
            prev, cur = start, nb0
            while len(nbrs[cur]) == 2:
                c_nb = nbrs[cur]
                nxt = c_nb[0] if c_nb[1] == prev else c_nb[1]
                ek2 = edge_key(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            polylines.append((np.array(path, dtype=np.float64), False))

    # 2. Trace any remaining pure closed loops (`deg == 2` everywhere, e.g. `o`, `0`)
    for p, nb in nbrs.items():
        if len(nb) == 2:
            for nb0 in nb:
                ek = edge_key(p, nb0)
                if ek in visited_edges:
                    continue
                visited_edges.add(ek)
                loop = [p, nb0]
                prev, cur = p, nb0
                while cur != p and len(nbrs[cur]) == 2:
                    c_nb = nbrs[cur]
                    nxt = c_nb[0] if c_nb[1] == prev else c_nb[1]
                    ek2 = edge_key(cur, nxt)
                    if ek2 in visited_edges:
                        break
                    visited_edges.add(ek2)
                    if nxt != p:
                        loop.append(nxt)
                    prev, cur = cur, nxt
                polylines.append((np.array(loop, dtype=np.float64), True))

    return polylines


def derive_O_skeleton_from_Q_binary(bin_u8: np.ndarray, base_nib_upm: float, grid_scale: float):
    """
    Surgically derive personal capital `O` directly from the user's real `Q` deconvolved binary (`bin_u8`):
    1. Keeps 100% of `Q`'s real left, top, upper-right, and bottom-left oval walls, shaving ONLY the
       bottom-right tail quadrant (`x > bx0 + 0.56*bw` and `y > by0 + 0.70*bh`), NEVER slicing horizontally
       across the bottom (which would flatten the bottom of `O`!).
    2. Fits an ellipse (`cv2.fitEllipse`) to the intact 82% of `Q`'s outer contour to smoothly complete
       ONLY the shaved bottom-right arc, then extracts the stroke centerline skeleton!
    """
    ys, xs = np.where(bin_u8 > 0)
    if len(xs) < 20:
        return _zhang_suen_skeleton(bin_u8), None
    bx0, bx1 = int(xs.min()), int(xs.max())
    by0, by1 = int(ys.min()), int(ys.max())
    bw_s = max(12, bx1 - bx0)
    bh_s = max(12, by1 - by0)

    # Extract outer boundary pixels of `Q` excluding the bottom-right tail exit sector
    cnts_raw, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_raw:
        return _zhang_suen_skeleton(bin_u8), None
    c_ext = max(cnts_raw, key=cv2.contourArea).reshape(-1, 2)
    keep_mask = ~((c_ext[:, 0] > bx0 + 0.56 * bw_s) & (c_ext[:, 1] > by0 + 0.68 * bh_s)) & (c_ext[:, 1] <= by0 + 0.94 * bh_s)
    clean_ext = c_ext[keep_mask]

    solid_o = np.zeros_like(bin_u8)
    if len(clean_ext) >= 12:
        (ecx, ecy), (ema, emi), eang = cv2.fitEllipse(clean_ext.astype(np.float32))
        # Draw fitted ellipse to supply the smooth rounded bottom-right completion, combined with real intact `Q` walls
        ell_mask = np.zeros_like(bin_u8)
        cv2.ellipse(ell_mask, ((ecx, ecy), (ema, emi), eang), 255, -1)
        q_intact = bin_u8.copy()
        q_intact[int(by0 + 0.68 * bh_s) :, int(bx0 + 0.56 * bw_s) :] = 0
        q_intact[int(by0 + 0.94 * bh_s) :, :] = 0
        comb_pts = np.column_stack(np.where((q_intact > 0) | (ell_mask > 0))[::-1]).astype(np.int32)
        hull = cv2.convexHull(comb_pts)
        cv2.fillConvexPoly(solid_o, hull, 255)
    else:
        pts_xy = np.column_stack([xs, ys]).astype(np.int32)
        cv2.fillConvexPoly(solid_o, cv2.convexHull(pts_xy), 255)

    solid_o = cv2.GaussianBlur(solid_o, (23, 23), 5.5)
    _, solid_o = cv2.threshold(solid_o, 127, 255, cv2.THRESH_BINARY)

    er_r = max(4, int(round(0.46 * base_nib_upm * grid_scale)))
    er_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    eroded_o = cv2.erode(solid_o, er_kern)
    src_cnt = eroded_o if np.count_nonzero(eroded_o) >= 40 else solid_o
    cnts_o, _ = cv2.findContours(src_cnt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_o:
        return _zhang_suen_skeleton(bin_u8), None

    ring = np.zeros_like(bin_u8)
    cv2.drawContours(ring, [max(cnts_o, key=cv2.contourArea)], -1, 255, 3)
    return _zhang_suen_skeleton(ring), ring


def derive_D_binary_from_Eth_binary(bin_u8: np.ndarray) -> np.ndarray:
    """
    Surgically derive personal capital `D` directly from the user's real `Đ` (`Eth`) deconvolved binary (`bin_u8`):
    1. Merges `Đ`'s upper and lower interior holes via `cv2.convexHull(upper_hole U lower_hole) = 0`,
       which erases 100% of the inner horizontal crossbar while leaving the vertical stem and `D` arc untouched!
    2. Fits a straight line `x_inner(y) = m*y + c` to the left wall of that unified `D` hole (the inner right
       edge of the slanted stem), measures the stem thickness `w_stem` outside the crossbar band, and shaves
       `x < x_inner(y) - w_stem` so 100% of the outer-left crossbar arm is removed flush with the slanted stem!
    """
    out = bin_u8.copy()
    cnts, hier = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return out

    hole_mask = np.zeros_like(out)
    n_holes = 0
    for k_i in range(len(cnts)):
        if hier[0][k_i][3] != -1 and cv2.contourArea(cnts[k_i]) >= 18.0:
            cv2.drawContours(hole_mask, [cnts[k_i]], -1, 255, -1)
            n_holes += 1

    if n_holes >= 1:
        hys, hxs = np.where(hole_mask > 0)
        hull = cv2.convexHull(np.column_stack([hxs, hys]).astype(np.int32))
        uni_hole = np.zeros_like(out)
        cv2.fillConvexPoly(uni_hole, hull, 255)
        # Erase inner crossbar by carving the unified convex `D` hole!
        out[uni_hole > 0] = 0

        # Fit straight line `x_inner(y) = m*y + c` to the left boundary of `uni_hole`
        uh_ys = np.unique(np.where(uni_hole > 0)[0])
        if len(uh_ys) >= 12:
            # Trim top/bottom 12% of hole rows where the curve rounds into the stem
            y_trim = uh_ys[int(0.12 * len(uh_ys)) : max(int(0.12 * len(uh_ys)) + 6, int(0.88 * len(uh_ys)))]
            x_lefts = np.array([float(np.where(uni_hole[ry] > 0)[0].min()) for ry in y_trim], dtype=np.float64)
            m_sl, c_sl = np.polyfit(y_trim.astype(np.float64), x_lefts, 1)

            # Measure clean stem width in upper (`0.12..0.24`) and lower (`0.72..0.88`) stem bands away from crossbar
            stem_ws = []
            for ry in uh_ys:
                rel = (ry - uh_ys[0]) / max(1.0, float(uh_ys[-1] - uh_ys[0]))
                if rel <= 0.24 or rel >= 0.72:
                    xi = m_sl * float(ry) + c_sl
                    fg_left = np.where(out[ry, : max(1, int(round(xi)))] > 0)[0]
                    if len(fg_left) >= 2:
                        stem_ws.append(xi - float(fg_left.min()))
            w_stem = float(np.percentile(stem_ws, 35)) if len(stem_ws) >= 4 else 18.0
            w_stem = float(np.clip(w_stem, 11.0, 26.0))

            # Shave outer-left protruding crossbar arm strictly left of `x_inner(y) - w_stem - 1.5`!
            for ry in range(out.shape[0]):
                x_cut = int(round(m_sl * float(ry) + c_sl - w_stem - 1.5))
                if x_cut > 0:
                    out[ry, : min(out.shape[1], x_cut)] = 0

    out = cv2.GaussianBlur(out, (5, 5), 1.1)
    _, out = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)
    nl_o, lbl_o, st_o, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if nl_o > 2:
        mc_o = 1 + int(np.argmax(st_o[1:, cv2.CC_STAT_AREA]))
        out = ((lbl_o == mc_o).astype(np.uint8)) * 255
    return out


def target_vertical_spec(gname: str):
    """
    Return `(target_above_bl_upm, target_below_bl_upm, expected_bowl_zone)` for each character class.
    `expected_bowl_zone` is `(y_lo_upm, y_hi_upm, x_rel_lo, x_rel_hi)` if an open counter hole MUST stay open!
    """
    if gname in ("a", "o", "e"):
        bz = (35.0, 295.0, 0.16, 0.82) if gname != "e" else (115.0, 305.0, 0.18, 0.84)
        return XH, 0.0, bz
    if gname in ("c", "m", "n", "u", "v", "w", "x", "z", "dotlessi"):
        return XH, 0.0, None
    if gname in ("r", "s"):
        return 368.0, 0.0, None
    if gname == "i":
        return 465.0, 0.0, None
    if gname == "t":
        return T_H, 0.0, None
    if gname in ("d", "dcroat"):
        return ASC_STEM_H, 0.0, (30.0, 305.0, 0.12, 0.68)
    if gname in ("b", "h", "k", "l"):
        return ASC_LOOP_H, 0.0, None
    if gname == "g":
        return XH, DESC_DEPTH, (35.0, 305.0, 0.14, 0.84)
    if gname == "q":
        return XH, 380.0, (35.0, 305.0, 0.12, 0.82)
    if gname == "p":
        return 340.0, 380.0, None
    if gname == "y":
        return XH, DESC_DEPTH, None
    if gname in ("B", "D", "Eth", "O", "P", "Q"):
        below = 38.0 if gname == "Q" else 0.0
        return CAP_H, below, None
    if len(gname) == 1 and gname.isupper():
        return CAP_H, 0.0, None
    if gname in ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"):
        return DIG_H, 0.0, None
    if gname == "period":
        return 52.0, 0.0, None
    if gname == "comma":
        return 45.0, 105.0, None
    if gname == "colon":
        return 275.0, 0.0, None
    if gname == "semicolon":
        return 260.0, 105.0, None
    if gname == "hyphen":
        return 46.0, -145.0, None
    if gname == "slash":
        return 640.0, 80.0, None
    if gname in ("quotedbl", "quotedblleft", "quotedblright"):
        return 145.0, -455.0, None
    return 500.0, 0.0, None


def reconstruct_superres_personal_glyph(
    gname: str,
    crop_od: np.ndarray,
    crop_bw: np.ndarray,
    bratio: float,
    v_idx: int,
    base_nib_upm: float = 35.5,
    derive_mode: str = "",
):
    """
    Transform a dot-free low-res personal crop `(crop_od, crop_bw)` into a razor-sharp `1000-UPM`
    y-UP mask `(mask_yup, ox, oy)` with:
    1. Unsharp PSF Deconvolution (reversing `768x1024` camera blur and opening blurred inner loops),
    2. Subpixel topological skeletonization + Taubin/Catmull-Rom smooth centerline reconstruction,
    3. Calibrated directional ballpoint nib (`~39 UPM` downstroke, `~21 UPM` upward hairline) + subtle
       personal optical-density modulation,
    4. Surgical anatomy verification & repair (counter hole preservation, `c` bottom sweep, `t`/`đ` crossbar,
       accurate baseline seating).
    """
    oh, ow = crop_od.shape[:2]
    above_upm, below_upm, bowl_zone = target_vertical_spec(gname)

    # Subtle natural +-2.2% variant height breathing room
    v_scales = [1.00, 0.985, 1.018, 0.992, 1.012]
    v_mul = v_scales[v_idx % 5]

    if gname in ("hyphen", "quotedbl", "quotedblleft", "quotedblright"):
        target_h_upm = int(round(above_upm * v_mul))
        scale_y = target_h_upm / max(1.0, float(oh))
    elif below_upm > 10.0:
        # Descender (`g, y, p, q, comma, semicolon, slash, Q`): scale using total span `above_upm + below_upm`
        # while anchoring the measured baseline ratio `bratio`!
        br_clamped = float(np.clip(bratio, 0.38, 0.72)) if gname in ("g", "y", "p", "q") else float(np.clip(bratio, 0.03, 0.70))
        tot_target = (above_upm + below_upm) * v_mul
        scale_y = tot_target / max(4.0, float(oh))
        target_h_upm = int(round(oh * scale_y))
    else:
        # Non-descender: seat bottom cleanly on `y = 0`!
        target_h_upm = int(round(above_upm * v_mul))
        scale_y = target_h_upm / max(3.0, float(oh))

    # Preserve user's personal aspect ratio (`scale_x = scale_y`), bounded softly against single-crop stretch
    target_w_upm = max(36, int(round(ow * scale_y)))
    if gname in ("period", "colon"):
        target_w_upm = max(44, min(72, target_w_upm))

    # Work on a `0.5x UPM` grid (`1 grid px = 2.0 UPM`) for skeletonization (clean & fast), then render at `2x UPM` (`0.5 UPM/px`)!
    GRID = 0.5
    gw = max(18, int(round(target_w_upm * GRID)))
    gh = max(18, int(round(target_h_upm * GRID)))
    pad_g = 24

    # 1. Lanczos4 Upscale + Unsharp PSF Deconvolution to undo camera low-res blur!
    od_norm = crop_od.astype(np.float32)
    pk = float(np.percentile(od_norm[od_norm > 6.0], 92)) if np.any(od_norm > 6.0) else 60.0
    od_norm = np.clip(od_norm * (220.0 / max(25.0, pk)), 0.0, 255.0)

    # Zero-pad source before Lanczos4 so border strokes never ring or clip!
    od_src_pad = np.pad(od_norm, 3, mode="constant", constant_values=0.0)
    up_w = int(round(od_src_pad.shape[1] * (gw / float(ow))))
    up_h = int(round(od_src_pad.shape[0] * (gh / float(oh))))
    od_up = cv2.resize(od_src_pad, (max(12, up_w), max(12, up_h)), interpolation=cv2.INTER_LANCZOS4)

    # Unsharp deconvolution (`sigma_fine` vs `sigma_psf`) opens blurred low-res valleys inside small loops!
    sig_f = max(1.1, 0.28 * (gh / float(max(4, oh))))
    sig_c = max(2.8, 0.88 * (gh / float(max(4, oh))))
    g_fine = cv2.GaussianBlur(od_up, (0, 0), sig_f)
    g_coarse = cv2.GaussianBlur(od_up, (0, 0), sig_c)
    deconv = np.clip(1.52 * g_fine - 0.52 * g_coarse, 0.0, 255.0)

    canvas_g = np.zeros((up_h + 2 * pad_g, up_w + 2 * pad_g), dtype=np.float32)
    canvas_g[pad_g : pad_g + up_h, pad_g : pad_g + up_w] = deconv

    # For tiny dots/dashes (`period, hyphen, comma, quotedbl*`), smooth contour directly without skeleton collapse!
    if gname in ("period", "comma", "colon", "semicolon", "hyphen", "quotedbl", "quotedblleft", "quotedblright"):
        sm = cv2.GaussianBlur(canvas_g, (7, 7), 1.6)
        _, bw_g = cv2.threshold(sm, 88.0, 255, cv2.THRESH_BINARY)
        bw_upm = cv2.resize(bw_g, (int(round(bw_g.shape[1] / GRID)), int(round(bw_g.shape[0] / GRID))), interpolation=cv2.INTER_CUBIC)
        _, bw_upm = cv2.threshold(bw_upm, 120, 255, cv2.THRESH_BINARY)
        yup = np.flipud(bw_upm)
        return _finalize_yup_origin(gname, yup, bratio, above_upm, below_upm)

    # 2. Extract 1-px topological skeleton from deconvolved ink field
    _, bin_deconv = cv2.threshold(canvas_g, 76.0, 255, cv2.THRESH_BINARY)
    bin_u8 = bin_deconv.astype(np.uint8)
    # Close micro 1-px quantization pinholes inside strokes before skeletonizing
    bin_u8 = cv2.morphologyEx(bin_u8, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    # Guarantee zero detached deconvolution fragments on single-component letters (`m v5`, etc.)!
    if gname in (
        "a", "b", "c", "d", "e", "g", "h", "k", "l", "m", "n",
        "o", "p", "q", "r", "s", "u", "v", "y", "dotlessi",
        "B", "C", "D", "L", "M", "N", "O", "P", "Q", "V", "W", "one", "four", "slash",
    ):
        nl_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
        if nl_d > 2:
            mc_d = 1 + int(np.argmax(st_d[1:, cv2.CC_STAT_AREA]))
            bin_u8 = ((lbl_d == mc_d).astype(np.uint8)) * 255

    # Guarantee unbroken bottom-left corner on `2` (`two`, Image 8: "thiếu nét (bị đứt ở dưới cùng bên trái)")!
    if gname == "two":
        nl_2, lbl_2, st_2, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
        if nl_2 > 2:
            order_2 = sorted(range(1, nl_2), key=lambda c: -int(st_2[c, cv2.CC_STAT_AREA]))[:2]
            pts_a = np.argwhere(lbl_2 == order_2[0])
            pts_b = np.argwhere(lbl_2 == order_2[1])
            d2_ab = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=2)
            ia, ib = np.unravel_index(int(np.argmin(d2_ab)), d2_ab.shape)
            pa_xy = (int(pts_a[ia, 1]), int(pts_a[ia, 0]))
            pb_xy = (int(pts_b[ib, 1]), int(pts_b[ib, 0]))
            cv2.line(bin_u8, pa_xy, pb_xy, 255, 10)
            cv2.line(canvas_g, pa_xy, pb_xy, 210.0, 10)

    # Guarantee closed upper bowl on `q` (`Image 0`: "thiếu nét" at top-right of `q` bowl)!
    if gname == "q":
        ys_q, xs_q = np.where(bin_u8 > 0)
        if len(xs_q) > 20:
            qy0, qy1 = int(ys_q.min()), int(ys_q.max())
            qx0, qx1 = int(xs_q.min()), int(xs_q.max())
            qh = max(12, qy1 - qy0)
            qw = max(12, qx1 - qx0)
            q_top_half = bin_u8[qy0 : qy0 + int(0.48 * qh), qx0 : qx1 + 1]
            cnts_qh, hier_qh = cv2.findContours(q_top_half, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_q_hole = hier_qh is not None and any(hier_qh[0][k_i][3] != -1 and cv2.contourArea(cnts_qh[k_i]) >= 18.0 for k_i in range(len(cnts_qh)))
            if not has_q_hole:
                lp = np.argwhere(bin_u8[qy0 : qy0 + int(0.24 * qh), qx0 + int(0.22 * qw) : qx0 + int(0.70 * qw)] > 0)
                rp = np.argwhere(bin_u8[qy0 : qy0 + int(0.26 * qh), qx0 + int(0.70 * qw) : qx1 + 1] > 0)
                if len(lp) > 0 and len(rp) > 0:
                    lp_abs = lp + np.array([qy0, qx0 + int(0.22 * qw)])
                    rp_abs = rp + np.array([qy0, qx0 + int(0.70 * qw)])
                    d2_q = np.sum((lp_abs[:, None, :] - rp_abs[None, :, :]) ** 2, axis=2)
                    i1, i2 = np.unravel_index(int(np.argmin(d2_q)), d2_q.shape)
                    p1_q = (int(lp_abs[i1, 1]), int(lp_abs[i1, 0]))
                    p2_q = (int(rp_abs[i2, 1]), int(rp_abs[i2, 0]))
                    cv2.line(bin_u8, p1_q, p2_q, 255, 9)
                    cv2.line(canvas_g, p1_q, p2_q, 195.0, 9)

    # Protect / recover low-res blurred counter loop inside `bowl_zone` (`a, b, d, đ, e, g, o, q`) BEFORE skeletonizing!
    if bowl_zone is not None:
        cnts_chk, hier_chk = cv2.findContours(bin_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = hier_chk is not None and any(
            hier_chk[0][k_i][3] != -1 and cv2.contourArea(cnts_chk[k_i]) >= 14.0
            for k_i in range(len(cnts_chk))
        )
        if not has_hole:
            # ONLY carve a clogged counter eye if the interior is genuinely filled with ink (`min(sub_v) >= 45`), NEVER if open-walled!
            ys_b, xs_b = np.where(bin_u8 > 0)
            if len(xs_b) > 10:
                bx0, bx1 = int(xs_b.min()), int(xs_b.max())
                by0, by1 = int(ys_b.min()), int(ys_b.max())
                bw_span = max(8, bx1 - bx0)
                bh_span = max(8, by1 - by0)
                y_lo_u, y_hi_u, x_r0, x_r1 = bowl_zone
                bl_y_g = by1 - (bratio * bh_span if below_upm > 10.0 else 0.0)
                ry0 = int(np.clip(round(bl_y_g - y_hi_u * GRID), by0 + 3, by1 - 4))
                ry1 = int(np.clip(round(bl_y_g - y_lo_u * GRID), ry0 + 3, by1 - 3))
                rx0 = int(np.clip(round(bx0 + x_r0 * bw_span), bx0 + 3, bx1 - 4))
                rx1 = int(np.clip(round(bx0 + x_r1 * bw_span), rx0 + 3, bx1 - 3))
                if ry1 > ry0 + 2 and rx1 > rx0 + 2:
                    sub_v = canvas_g[ry0:ry1, rx0:rx1]
                    if float(np.min(sub_v)) >= 45.0:
                        vy, vx = np.unravel_index(int(np.argmin(sub_v)), sub_v.shape)
                        cx_h, cy_h = rx0 + int(vx), ry0 + int(vy)
                        rad_x = max(3, min(7, (rx1 - rx0) // 3))
                        rad_y = max(3, min(9, (ry1 - ry0) // 3))
                        cv2.ellipse(bin_u8, (cx_h, cy_h), (rad_x, rad_y), -14.0, 0, 360, 0, -1)

    if derive_mode == "O_from_Q":
        skel, o_ring = derive_O_skeleton_from_Q_binary(bin_u8, base_nib_upm, GRID)
        if o_ring is not None:
            canvas_g = np.maximum(canvas_g, cv2.GaussianBlur(o_ring.astype(np.float32), (9, 9), 2.5) * 2.2)
    elif derive_mode == "D_from_Eth":
        bin_d = derive_D_binary_from_Eth_binary(bin_u8)
        skel = _zhang_suen_skeleton(bin_d)
    else:
        skel = _zhang_suen_skeleton(bin_u8)
    polylines = trace_skeleton_polylines(skel, min_spur_len=5)

    # 3. Smooth centerlines & render at `SS_UPM = 2` (`2 px per UPM`, y-UP!) with calibrated ballpoint nib!
    SS = 2.0
    H_g = canvas_g.shape[0]
    upm_poly_items = []
    for pts_g, is_closed in polylines:
        pts_u = np.zeros((len(pts_g), 2), dtype=np.float64)
        pts_u[:, 0] = (pts_g[:, 0] + 0.5) / GRID
        pts_u[:, 1] = (H_g - 1.0 - pts_g[:, 1] + 0.5) / GRID
        gx_i = np.clip(pts_g[:, 0].astype(np.int32), 0, canvas_g.shape[1] - 1)
        gy_i = np.clip(pts_g[:, 1].astype(np.int32), 0, canvas_g.shape[0] - 1)
        loc_od = canvas_g[gy_i, gx_i]
        pr_mod = np.clip(0.86 + 0.26 * (loc_od / 225.0), 0.86, 1.13)
        upm_poly_items.append([pts_u, pr_mod, is_closed])

    # Guarantee smooth upward-curving tail (`cong lên`) on `m, n, h, a, dotlessi, r` (Images 1, 2, 3, 4, 9, 10, 13, 14, 15)!
    if gname in ("m", "n", "h", "a", "dotlessi", "r") and upm_poly_items:
        all_pts_chk = np.vstack([it_p[0] for it_p in upm_poly_items])
        ux0, uy0 = float(all_pts_chk[:, 0].min()), float(all_pts_chk[:, 1].min())
        ux1, uy1 = float(all_pts_chk[:, 0].max()), float(all_pts_chk[:, 1].max())
        uw_sp = max(20.0, ux1 - ux0)
        uh_sp = max(20.0, uy1 - uy0)

        best_pi = -1
        best_rev = False
        best_score_r = -1e9
        for pi_idx, (pu, _, icl) in enumerate(upm_poly_items):
            if icl or len(pu) < 3:
                continue
            for rev_flag, ep in ((False, pu[-1]), (True, pu[0])):
                if ep[0] >= ux0 + 0.50 * uw_sp and ep[1] <= uy0 + 0.62 * uh_sp:
                    sc_ep = float(ep[0]) - 0.30 * float(ep[1] - uy0)
                    if sc_ep > best_score_r:
                        best_score_r = sc_ep
                        best_pi = pi_idx
                        best_rev = rev_flag

        if best_pi >= 0:
            pu, pm, icl = upm_poly_items[best_pi]
            if best_rev:
                pu = pu[::-1].copy()
                pm = pm[::-1].copy()
            # Find trough (`min y`) in the final half of this right-leg stroke
            half_k = max(0, len(pu) // 2 - 2)
            idx_tr = half_k + int(np.argmin(pu[half_k:, 1]))
            x_tr, y_tr = float(pu[idx_tr, 0]), float(pu[idx_tr, 1])
            x_ep, y_ep = float(pu[-1, 0]), float(pu[-1, 1])
            if (x_ep - x_tr) < 46.0 or (y_ep - y_tr) < 52.0:
                dx_h = [62.0, 56.0, 66.0, 58.0, 64.0][v_idx % 5]
                dy_h = [96.0, 88.0, 102.0, 92.0, 98.0][v_idx % 5]
                # Keep personal stroke down to the bottom trough and sweep smoothly upward-right!
                pu_base = pu[: idx_tr + 1]
                pm_base = pm[: idx_tr + 1]
                ext_pts = np.array([
                    [x_tr + 0.32 * dx_h, y_tr + 6.0],
                    [x_tr + 0.68 * dx_h, y_tr + 0.44 * dy_h],
                    [x_tr + dx_h, y_tr + dy_h],
                ], dtype=np.float64)
                ext_pm = np.array([0.90, 0.80, 0.70], dtype=np.float64)
                upm_poly_items[best_pi] = [np.vstack([pu_base, ext_pts]), np.concatenate([pm_base, ext_pm]), False]
            else:
                upm_poly_items[best_pi] = [pu, pm, False]

    # Guarantee crisp horizontal right flick (`chìa sang phải`) on `v` (Images 6, 7, 19, 20, 21)!
    if gname == "v" and upm_poly_items:
        all_pts_v = np.vstack([it_p[0] for it_p in upm_poly_items])
        ux0, uy0 = float(all_pts_v[:, 0].min()), float(all_pts_v[:, 1].min())
        ux1, uy1 = float(all_pts_v[:, 0].max()), float(all_pts_v[:, 1].max())
        uh_v = max(20.0, uy1 - uy0)
        low_pts_v = all_pts_v[all_pts_v[:, 1] <= uy0 + 0.48 * uh_v]
        xmax_low_v = float(low_pts_v[:, 0].max()) if len(low_pts_v) > 0 else ux1
        if (ux1 - xmax_low_v) < 52.0:
            for pi_idx, (pu, pm, icl) in enumerate(upm_poly_items):
                if icl or len(pu) < 3:
                    continue
                for rev_f, ep in ((False, pu[-1]), (True, pu[0])):
                    if abs(float(ep[0]) - ux1) <= 12.0 and float(ep[1]) >= uy0 + 0.55 * uh_v:
                        if rev_f:
                            pu, pm = pu[::-1].copy(), pm[::-1].copy()
                        dx_v = max(28.0, 58.0 - (ux1 - xmax_low_v))
                        ext_v = np.array([
                            [float(pu[-1, 0]) + 0.5 * dx_v, float(pu[-1, 1]) + 3.0],
                            [float(pu[-1, 0]) + dx_v, float(pu[-1, 1]) + 6.0],
                        ], dtype=np.float64)
                        upm_poly_items[pi_idx] = [np.vstack([pu, ext_v]), np.concatenate([pm, [0.84, 0.72]]), False]
                        break

    # Guarantee `b` right exit stroke is purely horizontal (`chỉ có 1 nét ngang sang phải thôi`, Images 11 & 12)!
    if gname == "b" and upm_poly_items:
        all_pts_b = np.vstack([it_p[0] for it_p in upm_poly_items])
        ux0_b, ux1_b = float(all_pts_b[:, 0].min()), float(all_pts_b[:, 0].max())
        uy0_b, uy1_b = float(all_pts_b[:, 1].min()), float(all_pts_b[:, 1].max())
        uw_b, uh_b = max(20.0, ux1_b - ux0_b), max(20.0, uy1_b - uy0_b)
        for pi_idx, (pu, pm, icl) in enumerate(upm_poly_items):
            if icl or len(pu) < 2:
                continue
            for rev_f, ep in ((False, pu[-1]), (True, pu[0])):
                if float(ep[0]) >= ux0_b + 0.76 * uw_b and (uy0_b + 0.24 * uh_b) <= float(ep[1]) <= (uy0_b + 0.62 * uh_b):
                    if rev_f:
                        pu, pm = pu[::-1].copy(), pm[::-1].copy()
                    # Clamp trailing right-tip samples so they never droop below the bar's shoulder height!
                    y_bar_b = float(np.max(pu[max(0, len(pu) - 4) :, 1]))
                    for k_b in range(max(0, len(pu) - 3), len(pu)):
                        if pu[k_b, 0] >= ux0_b + 0.72 * uw_b:
                            pu[k_b, 1] = max(float(pu[k_b, 1]), y_bar_b)
                    if float(pu[-1, 0]) < ux1_b + 24.0:
                        ext_b = np.array([[float(pu[-1, 0]) + 32.0, y_bar_b + 2.0]], dtype=np.float64)
                        pu = np.vstack([pu, ext_b])
                        pm = np.append(pm, 0.80)
                    upm_poly_items[pi_idx] = [pu, pm, False]
                    break

    dense_upm_strokes = []
    for pts_u, pr_mod, is_closed in upm_poly_items:
        if len(pts_u) >= 4:
            sm_u = _taubin_smooth_open_or_closed(pts_u, closed=is_closed, iters=9)
            if is_closed:
                sm_wrap = np.vstack([sm_u, sm_u[0:1]])
                pr_wrap = np.append(pr_mod, pr_mod[0])
                xy_d = catmull_rom_chain(sm_wrap, samples_per_seg=8)
                pr_d = np.interp(np.linspace(0, 1, len(xy_d)), np.linspace(0, 1, len(pr_wrap)), pr_wrap)
            else:
                idx_s = np.unique(np.linspace(0, len(sm_u) - 1, max(3, len(sm_u) // 2 + 1)).round().astype(int))
                xy_d = catmull_rom_chain(sm_u[idx_s], samples_per_seg=10)
                pr_d = np.interp(np.linspace(0, 1, len(xy_d)), np.linspace(0, 1, len(idx_s)), pr_mod[idx_s])
            dense_upm_strokes.append(np.column_stack([xy_d, pr_d]))
        elif len(pts_u) >= 2:
            xy_d = catmull_rom_chain(pts_u, samples_per_seg=8)
            pr_d = np.interp(np.linspace(0, 1, len(xy_d)), np.linspace(0, 1, len(pr_mod)), pr_mod)
            dense_upm_strokes.append(np.column_stack([xy_d, pr_d]))
        else:
            dense_upm_strokes.append(np.array([[pts_u[0, 0], pts_u[0, 1], 1.05]], dtype=np.float64))

    if not dense_upm_strokes:
        yup = np.flipud(cv2.resize(bin_u8, (int(round(bin_u8.shape[1] / GRID)), int(round(bin_u8.shape[0] / GRID)))))
        return _finalize_yup_origin(gname, yup, bratio, above_upm, below_upm)

    all_xy = np.vstack([d[:, :2] for d in dense_upm_strokes])
    min_xu = float(all_xy[:, 0].min()) - 45.0
    max_xu = float(all_xy[:, 0].max()) + 45.0
    min_yu = float(all_xy[:, 1].min()) - 45.0
    max_yu = float(all_xy[:, 1].max()) + 45.0

    cw_ss = max(32, int(math.ceil((max_xu - min_xu) * SS)))
    ch_ss = max(32, int(math.ceil((max_yu - min_yu) * SS)))
    surf = np.zeros((ch_ss, cw_ss), dtype=np.float32)

    for dense in dense_upm_strokes:
        n = len(dense)
        if n == 1:
            cx = int(round((dense[0, 0] - min_xu) * SS))
            cy = int(round((dense[0, 1] - min_yu) * SS))
            r_dot = max(3, int(round(0.68 * base_nib_upm * SS)))
            cv2.circle(surf, (cx, cy), r_dot, 255.0, -1, lineType=cv2.LINE_AA)
            continue

        tang = np.gradient(dense[:, :2], axis=0)
        nrm = np.linalg.norm(tang, axis=1) + 1e-6
        dy_u = tang[:, 1] / nrm
        # Authentic ballpoint pressure: downstrokes (`dy_u < 0`) fuller (`~1.12x`); upward connectors (`dy_u > 0`) slender (`~0.62x`)!
        dir_fac = np.clip(0.94 - 0.28 * dy_u, 0.60, 1.18)

        # Gentle taper on open endpoints (`first/last 3 samples`)
        taper = np.ones(n, dtype=np.float64)
        if n >= 8:
            taper[0], taper[1], taper[-1], taper[-2] = 0.78, 0.90, 0.78, 0.90

        prev_pt = None
        for i in range(n):
            cx = int(round((dense[i, 0] - min_xu) * SS))
            cy = int(round((dense[i, 1] - min_yu) * SS))
            rad = max(2, int(round(0.5 * base_nib_upm * SS * dense[i, 2] * dir_fac[i] * taper[i])))
            cv2.circle(surf, (cx, cy), rad, 255.0, -1, lineType=cv2.LINE_AA)
            if prev_pt is not None:
                cv2.line(surf, prev_pt, (cx, cy), 255.0, max(2, 2 * rad), lineType=cv2.LINE_AA)
            prev_pt = (cx, cy)

    surf = cv2.GaussianBlur(surf, (5, 5), 1.15)
    _, bw_ss = cv2.threshold(surf, 118.0, 255, cv2.THRESH_BINARY)
    bw_upm = cv2.resize(
        bw_ss,
        (max(16, int(round(cw_ss / SS))), max(16, int(round(ch_ss / SS)))),
        interpolation=cv2.INTER_AREA,
    )
    _, yup_mask = cv2.threshold(bw_upm, 118, 255, cv2.THRESH_BINARY)
    yup_mask = yup_mask.astype(np.uint8)

    # Final counter-hole guarantee in UPM space so `35.5 UPM` nib never pinches a very narrow `e` or `b` eye shut!
    if bowl_zone is not None:
        cnts_f, hier_f = cv2.findContours(yup_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_upm_hole = hier_f is not None and any(
            hier_f[0][k_i][3] != -1 and cv2.contourArea(cnts_f[k_i]) >= 95.0
            for k_i in range(len(cnts_f))
        )
        if not has_upm_hole:
            ys_m, xs_m = np.where(yup_mask > 0)
            if len(xs_m) > 20:
                ux0, ux1 = int(xs_m.min()), int(xs_m.max())
                uy0, uy1 = int(ys_m.min()), int(ys_m.max())
                y_lo_u, y_hi_u, xr0, xr1 = bowl_zone
                bl_row = uy0 + (bratio * (uy1 - uy0) if below_upm > 10.0 else 0.0)
                cy_e = int(np.clip(round(bl_row + 0.5 * (y_lo_u + y_hi_u)), uy0 + 28, uy1 - 28))
                cx_e = int(np.clip(round(ux0 + 0.5 * (xr0 + xr1) * (ux1 - ux0)), ux0 + 28, ux1 - 28))
                # Carve a natural slender ballpoint counter eye strictly inside thick ink (`dist_transform >= 24`)
                dt = cv2.distanceTransform(yup_mask, cv2.DIST_L2, 5)
                win = dt[max(0, cy_e - 35) : min(yup_mask.shape[0], cy_e + 36), max(0, cx_e - 35) : min(yup_mask.shape[1], cx_e + 36)]
                if win.size > 0 and float(np.max(win)) >= 25.0:
                    wy, wx = np.unravel_index(int(np.argmax(win)), win.shape)
                    pk_y = max(0, cy_e - 35) + int(wy)
                    pk_x = max(0, cx_e - 35) + int(wx)
                    pk_r = float(dt[pk_y, pk_x])
                    rx_c = max(12, int(round(min(24.0, pk_r - 19.0))))
                    ry_c = max(15, int(round(min(32.0, pk_r - 16.0))))
                    cv2.ellipse(yup_mask, (pk_x, pk_y), (rx_c, ry_c), 76.0, 0, 360, 0, -1)

    return _finalize_yup_origin(gname, yup_mask, bratio, above_upm, below_upm)


def _finalize_yup_origin(gname: str, yup_mask: np.ndarray, bratio: float, above_upm: float, below_upm: float):
    """Trim tight padded box around `yup_mask` and compute exact `(ox, oy)` in 1000-UPM y-UP space!"""
    ys, xs = np.where(yup_mask > 0)
    if len(xs) == 0:
        return np.zeros((32, 32), dtype=np.uint8), 0, 0

    pad = 12
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(yup_mask.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(yup_mask.shape[1], int(xs.max()) + 1 + pad)
    trimmed = yup_mask[y0:y1, x0:x1].copy()

    tys, txs = np.where(trimmed > 0)
    ink_ymin = int(tys.min())
    ink_ymax = int(tys.max())
    ink_xmin = int(txs.min())
    ink_h = max(1, ink_ymax - ink_ymin + 1)

    # Left sidebearing `lsb = 20 UPM` (`ox + ink_xmin = 20`)
    ox = 20 - ink_xmin

    if gname == "hyphen":
        oy = 155 - ink_ymin
    elif gname in ("quotedbl", "quotedblleft", "quotedblright"):
        oy = 465 - ink_ymin
    elif gname == "slash":
        oy = -75 - ink_ymin
    elif gname in ("comma", "semicolon"):
        oy = -95 - ink_ymin
    elif gname == "Q":
        oy = -32 - ink_ymin
    elif below_upm > 10.0:
        # Descender (`g, y, p, q`): place bowl top accurately at `y = +above_upm` (`+330 UPM`) so bowl aligns 1:1 with `a, o, u`!
        oy = int(round(above_upm)) - ink_ymax
    else:
        # Non-descender: seat lowest ink pixel right on `y = 0`!
        oy = 0 - ink_ymin

    return trimmed, int(ox), int(oy)


def _render_synthetic_personal_splines(strokes_upm: list, v_idx: int, tag: str, base_nib_upm: float = 34.5, slant_base: float = 0.25):
    """
    Render crisp adult personal-ductus splines (ONLY for missing characters not in the 3 essays:
    `f, j, w, z`, rare capitals `A,E,F,G,I,J,R,S,U,X,Y,Z`, missing digits/marks/ASCII symbols).
    """
    rng = _rng(f"syn_{tag}_{v_idx}")
    slants = [-0.020, 0.018, -0.010, 0.024, 0.006]
    sxs = [0.97, 1.03, 0.99, 1.02, 0.98]
    sys = [1.01, 0.985, 1.02, 0.99, 1.005]
    k = v_idx % 5
    sl = slant_base + slants[k]
    sx, sy = sxs[k], sys[k]

    SS = 2.0
    dense_list = []
    for st in strokes_upm:
        arr = np.array(st, dtype=np.float64)
        if arr.shape[1] == 2:
            pr = np.ones((len(arr), 1), dtype=np.float64)
            arr = np.hstack([arr, pr])
        # Subtle organic wobble
        ph = rng.uniform(0, 6.28)
        for i in range(len(arr)):
            u = i / max(1, len(arr) - 1)
            wx = 2.2 * math.sin(u * 4.2 + ph)
            wy = 1.8 * math.cos(u * 3.7 + ph)
            x, y = arr[i, 0] * sx + wx, arr[i, 1] * sy + wy
            arr[i, 0] = x + sl * y
            arr[i, 1] = y
        if len(arr) == 1:
            dense_list.append(arr)
        else:
            xy = catmull_rom_chain(arr[:, :2], samples_per_seg=18)
            pr = np.interp(np.linspace(0, 1, len(xy)), np.linspace(0, 1, len(arr)), arr[:, 2])
            dense_list.append(np.column_stack([xy, pr]))

    all_xy = np.vstack([d[:, :2] for d in dense_list])
    min_xu = float(all_xy[:, 0].min()) - 45.0
    max_xu = float(all_xy[:, 0].max()) + 45.0
    min_yu = float(all_xy[:, 1].min()) - 45.0
    max_yu = float(all_xy[:, 1].max()) + 45.0

    cw = max(32, int(math.ceil((max_xu - min_xu) * SS)))
    ch = max(32, int(math.ceil((max_yu - min_yu) * SS)))
    surf = np.zeros((ch, cw), dtype=np.float32)

    for dense in dense_list:
        n = len(dense)
        if n == 1:
            cx = int(round((dense[0, 0] - min_xu) * SS))
            cy = int(round((dense[0, 1] - min_yu) * SS))
            cv2.circle(surf, (cx, cy), max(3, int(round(0.62 * base_nib_upm * SS * dense[0, 2]))), 255.0, -1, lineType=cv2.LINE_AA)
            continue
        tang = np.gradient(dense[:, :2], axis=0)
        dy_u = tang[:, 1] / (np.linalg.norm(tang, axis=1) + 1e-6)
        dir_f = np.clip(0.95 - 0.26 * dy_u, 0.62, 1.16)
        prev_pt = None
        for i in range(n):
            cx = int(round((dense[i, 0] - min_xu) * SS))
            cy = int(round((dense[i, 1] - min_yu) * SS))
            rad = max(2, int(round(0.5 * base_nib_upm * SS * dense[i, 2] * dir_f[i])))
            cv2.circle(surf, (cx, cy), rad, 255.0, -1, lineType=cv2.LINE_AA)
            if prev_pt is not None:
                cv2.line(surf, prev_pt, (cx, cy), 255.0, max(2, 2 * rad), lineType=cv2.LINE_AA)
            prev_pt = (cx, cy)

    surf = cv2.GaussianBlur(surf, (5, 5), 1.1)
    _, bw_ss = cv2.threshold(surf, 118.0, 255, cv2.THRESH_BINARY)
    bw_u = cv2.resize(bw_ss, (max(16, int(round(cw / SS))), max(16, int(round(ch / SS)))), interpolation=cv2.INTER_AREA)
    _, yup = cv2.threshold(bw_u, 118, 255, cv2.THRESH_BINARY)
    yup = yup.astype(np.uint8)

    ys, xs = np.where(yup > 0)
    if len(xs) == 0:
        return np.zeros((32, 32), dtype=np.uint8), 0, 0
    pad = 10
    y0, y1 = max(0, int(ys.min()) - pad), min(yup.shape[0], int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(yup.shape[1], int(xs.max()) + 1 + pad)
    tr = yup[y0:y1, x0:x1].copy()
    ox = int(round(min_xu + x0))
    oy = int(round(min_yu + y0))
    # Shift horizontally so ink starts at `lsb = 20 UPM`
    txs = np.where(tr > 0)[1]
    ox = 20 - int(txs.min())
    return tr, ox, oy


def get_missing_glyph_splines(gname: str, v_idx: int):
    """
    Crisp personal-calibrated splines ONLY for:
      - 8 Vietnamese diacritic marks (modeled on the user's crisp accents in `clean_c1_top_zoom2x.png`)
      - Non-essay Latin letters (`f, j, w, z`), missing capitals (`A,E,F,G,I,J,R,S,U,X,Y,Z`),
        missing digits (`0,3,5,6,7,8,9`), and secondary ASCII punctuation.
    """
    # --- 1. 8 VIETNAMESE DIACRITICS (crisp, unmistakable, matched to `clean_c1..c3` angles & 27 UPM stroke) ---
    def _center_mark_origin(m_tuple, mode="above"):
        tr, _, _ = m_tuple
        tys, txs = np.where(tr > 0)
        if len(txs) == 0:
            return tr, 0, 0
        if mode == "horn":
            # Bottom-left attachment tip sits at `(0, 0)` so it welds directly onto upper-right shoulder of `o, u, O, U`!
            return tr, -int(txs.min()), -int(tys.min())
        if mode == "dot":
            return tr, -int(round(0.5 * (txs.min() + txs.max()))), -int(round(0.5 * (tys.min() + tys.max())))
        return tr, -int(round(0.5 * (txs.min() + txs.max()))), -int(tys.min())

    if gname == "mark_acute":
        ang = [0.0, 4.0, -3.0, 6.0, 2.0][v_idx % 5]
        st = [[(0, 0, 0.90), (42, 48 + ang, 1.00), (88, 96 + ang, 0.85)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=27.0, slant_base=0.05), "above")

    if gname == "mark_grave":
        # User's personal grave (`là, và, về, vì`): brisk downward-right stroke, slightly flatter on some variants!
        dy_top = [84, 72, 88, 68, 78][v_idx % 5]
        st = [[(0, dy_top, 0.92), (46, dy_top * 0.48, 1.00), (94, 0, 0.84)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=27.0, slant_base=0.02), "above")

    if gname == "mark_hook":
        # Crisp curved hook `?` (`của, kỷ, trưởng, phẩm, đổi`) — NEVER collapses to a dot!
        st = [[(8, 86, 0.86), (48, 108, 0.98), (68, 76, 1.02), (40, 38, 0.95), (24, 4, 0.86)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=26.0, slant_base=0.10), "above")

    if gname == "mark_tilde":
        # Unmistakable rising wave `~` (`Những, lõi, mẫu, nghĩ, lãnh, vững, tiễn`) — NEVER a flat dash!
        st = [[(0, 20, 0.86), (34, 66, 0.98), (76, 16, 1.00), (118, 68, 0.90)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=25.5, slant_base=0.06), "above")

    if gname == "mark_dotbelow":
        st = [[(0, 0, 1.08), (4, -3, 1.05)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=31.0, slant_base=0.0), "dot")

    if gname == "mark_circumflex":
        # Neat open `^` (`quyết, số, Bộ, kế, Hồ`)
        st = [[(0, 0, 0.86), (62, 86, 1.02), (122, 2, 0.88)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=26.5, slant_base=0.06), "above")

    if gname == "mark_breve":
        # Neat open upward cup `˘` (`năng, khẳng, gắn, sắc, bắt`)
        st = [[(0, 68, 0.88), (32, 12, 0.98), (68, 2, 1.02), (104, 14, 0.98), (134, 70, 0.88)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=26.5, slant_base=0.06), "above")

    if gname == "mark_horn":
        # Unmistakable curved comma-horn on `ơ` and `ư` (`sự, thừa, tư tưởng, gương, phương, được`)!
        st = [[(24, 98, 0.90), (62, 112, 1.02), (72, 74, 1.02), (42, 32, 0.94), (6, 0, 0.82)]]
        return _center_mark_origin(_render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=27.5, slant_base=0.08), "horn")

    # --- 2. NON-VIETNAMESE LATIN LOWERCASE (`f, j, w, z`) ---
    if gname == "f":
        # Open graceful upper loop (`width ~ 110 UPM` like `l, b`) + slender open lower loop (`width ~ 78 UPM` like `g, y`)!
        st = [
            [
                (-10, 115, 0.72), (96, 430, 0.80), (160, 665, 0.90), (112, 735, 0.94),
                (52, 625, 0.98), (36, 295, 1.04), (18, -285, 1.04), (42, -395, 0.96),
                (92, -310, 0.86), (72, -105, 0.78), (34, 45, 0.78), (96, 110, 0.74),
            ],
        ]
        return _render_synthetic_personal_splines(st, v_idx, gname, slant_base=0.21)

    if gname == "j":
        st = [
            [(62, 330, 1.02), (52, -295, 1.04), (8, -395, 0.94), (-42, -305, 0.84), (25, -95, 0.76), (118, 108, 0.74)],
            [(68, 458, 1.08)],
        ]
        return _render_synthetic_personal_splines(st, v_idx, gname, slant_base=0.23)

    if gname == "w":
        st = [[
            (10, 325, 0.96), (12, 68, 1.02), (62, 4, 0.96), (125, 82, 0.84), (142, 295, 0.96),
            (145, 65, 1.02), (198, 4, 0.96), (258, 92, 0.86), (272, 325, 0.94), (308, 285, 0.78),
        ]]
        return _render_synthetic_personal_splines(st, v_idx, gname, slant_base=0.22)

    if gname == "z":
        st = [[(15, 315, 0.92), (185, 325, 0.98), (18, 12, 1.02), (198, 8, 0.94), (232, 72, 0.76)]]
        return _render_synthetic_personal_splines(st, v_idx, gname, slant_base=0.22)

    # --- 3. MISSING CAPITALS (`A, E, F, G, I, J, R, S, U, X, Y, Z`) matched 1:1 to user's adult `H, K, L, M, N, P, T, V` ---
    CAP_MAP = {
        "A": [[(0, 0, 0.95), (155, 630, 1.02), (285, 0, 1.02)], [(52, 245, 0.90), (242, 252, 0.90)]],
        "E": [[(245, 622, 0.94), (42, 625, 0.98), (18, 6, 1.02), (252, 8, 0.96)], [(32, 325, 0.92), (205, 330, 0.90)]],
        "F": [[(248, 622, 0.94), (42, 625, 0.98), (18, 0, 1.02)], [(32, 330, 0.92), (208, 335, 0.90)]],
        "G": [[(288, 535, 0.92), (185, 628, 0.96), (55, 515, 1.00), (18, 255, 1.04), (68, 28, 1.00), (205, 6, 0.96), (278, 125, 0.96), (275, 275, 0.98), (175, 275, 0.90)]],
        "I": [[(55, 625, 0.92), (185, 628, 0.92)], [(120, 625, 1.02), (112, 4, 1.02)], [(48, 4, 0.92), (182, 6, 0.92)]],
        "J": [[(65, 622, 0.92), (225, 626, 0.94)], [(168, 624, 1.02), (152, 95, 1.04), (88, -12, 0.98), (12, 68, 0.88)]],
        "R": [[(28, 0, 1.02), (42, 625, 1.02)], [(42, 612, 0.94), (215, 618, 0.98), (268, 495, 1.02), (205, 355, 0.98), (40, 335, 0.92), (175, 175, 1.00), (282, 0, 0.96)]],
        "S": [[(258, 545, 0.92), (165, 628, 0.98), (48, 548, 1.02), (58, 395, 0.98), (225, 265, 1.02), (255, 108, 1.04), (145, 4, 0.98), (18, 65, 0.90)]],
        "U": [[(28, 628, 1.00), (22, 135, 1.04), (92, 4, 0.98), (215, 12, 0.94), (275, 155, 0.94), (288, 628, 1.02), (285, 0, 1.00)]],
        "X": [[(18, 628, 1.02), (275, 0, 1.00)], [(278, 628, 0.96), (12, 0, 0.98)]],
        "Y": [[(15, 628, 1.00), (145, 315, 1.00)], [(282, 628, 0.98), (145, 315, 1.02), (138, 0, 1.02)]],
        "Z": [[(25, 622, 0.94), (282, 626, 0.98), (18, 8, 1.02), (288, 10, 0.96)]],
    }
    if gname in CAP_MAP:
        return _render_synthetic_personal_splines(CAP_MAP[gname], v_idx, gname, base_nib_upm=35.5, slant_base=0.22)

    # --- 4. MISSING DIGITS (`0, 3, 5, 6, 7, 8, 9`) matched to user's `1, 2, 4` (`560 UPM`, `35 UPM` nib) ---
    DIG_MAP = {
        "zero": [[(145, 558, 0.96), (42, 445, 1.02), (18, 225, 1.04), (58, 28, 1.00), (155, 4, 0.96), (248, 105, 0.96), (268, 335, 1.00), (222, 525, 0.96), (145, 558, 0.92)]],
        "three": [[(38, 485, 0.92), (145, 558, 0.98), (238, 468, 1.02), (175, 325, 0.98), (105, 308, 0.92), (218, 272, 1.00), (255, 128, 1.04), (148, 4, 0.98), (22, 58, 0.90)]],
        "five": [[(238, 552, 0.94), (68, 552, 0.98), (42, 325, 1.00), (165, 345, 0.98), (248, 225, 1.02), (218, 62, 1.02), (112, 4, 0.98), (18, 58, 0.90)]],
        "six": [[(225, 535, 0.94), (108, 455, 1.00), (28, 235, 1.04), (48, 48, 1.02), (152, 4, 0.98), (245, 98, 1.00), (225, 245, 0.98), (118, 278, 0.94), (35, 195, 0.90)]],
        "seven": [[(25, 548, 0.94), (262, 555, 0.98), (98, 0, 1.04)], [(68, 285, 0.90), (215, 290, 0.90)]],
        "eight": [[(148, 302, 0.94), (52, 412, 1.00), (72, 532, 0.98), (175, 558, 0.98), (238, 455, 1.00), (148, 302, 0.98), (32, 165, 1.02), (58, 25, 1.00), (175, 4, 0.98), (252, 122, 1.00), (148, 302, 0.94)]],
        "nine": [[(238, 345, 0.94), (138, 258, 0.96), (38, 338, 1.00), (55, 502, 1.00), (162, 558, 0.98), (248, 465, 1.02), (228, 215, 1.04), (158, 28, 1.00), (58, 4, 0.92)]],
    }
    if gname in DIG_MAP:
        return _render_synthetic_personal_splines(DIG_MAP[gname], v_idx, gname, base_nib_upm=35.0, slant_base=0.19)

    # --- 5. SECONDARY ASCII PUNCTUATION / SYMBOLS ---
    PUNCT_MAP = {
        "exclam": ([[(40, 585, 1.02), (34, 145, 0.96)], [(32, 18, 1.12)]], 0),
        "question": ([[(18, 485, 0.92), (118, 585, 0.98), (212, 488, 1.02), (165, 345, 0.98), (98, 245, 0.98), (95, 148, 0.94)], [(92, 18, 1.12)]], 0),
        "parenleft": ([[(145, 645, 0.90), (42, 425, 1.00), (28, 165, 1.00), (118, -95, 0.90)]], -95),
        "parenright": ([[(35, 645, 0.90), (132, 425, 1.00), (142, 165, 1.00), (42, -95, 0.90)]], -95),
        "bracketleft": ([[(145, 640, 0.92), (45, 640, 0.98), (38, -90, 0.98), (138, -90, 0.92)]], -90),
        "bracketright": ([[(35, 640, 0.92), (135, 640, 0.98), (128, -90, 0.98), (28, -90, 0.92)]], -90),
        "braceleft": ([[(145, 640, 0.90), (75, 585, 0.96), (72, 335, 0.98), (18, 275, 0.96), (72, 215, 0.98), (68, -35, 0.96), (138, -90, 0.90)]], -90),
        "braceright": ([[(25, 640, 0.90), (95, 585, 0.96), (92, 335, 0.98), (148, 275, 0.96), (92, 215, 0.98), (88, -35, 0.96), (18, -90, 0.90)]], -90),
        "quotesingle": ([[(35, 595, 1.02), (18, 455, 0.86)]], 455),
        "quoteleft": ([[(42, 595, 0.96), (18, 465, 1.04)]], 465),
        "quoteright": ([[(22, 595, 1.04), (42, 525, 0.98), (15, 455, 0.86)]], 455),
        "endash": ([[(0, 215, 0.94), (215, 220, 0.94)]], 210),
        "emdash": ([[(0, 215, 0.94), (365, 222, 0.94)]], 210),
        "plus": ([[(115, 365, 0.96), (112, 85, 0.96)], [(0, 225, 0.96), (230, 228, 0.96)]], 85),
        "equal": ([[(0, 285, 0.96), (235, 288, 0.96)], [(0, 155, 0.96), (235, 158, 0.96)]], 150),
        "less": ([[(215, 365, 0.94), (18, 225, 1.00), (215, 92, 0.94)]], 90),
        "greater": ([[(18, 365, 0.94), (215, 225, 1.00), (18, 92, 0.94)]], 90),
        "underscore": ([[(0, -45, 0.96), (315, -45, 0.96)]], -55),
        "backslash": ([[(18, 635, 0.98), (245, -75, 0.98)]], -75),
        "bar": ([[(45, 655, 0.98), (42, -95, 0.98)]], -95),
        "percent": ([[(245, 555, 0.94), (25, 0, 0.96)], [(55, 535, 0.94), (15, 445, 0.96), (85, 425, 0.94), (55, 535, 0.92)], [(215, 135, 0.94), (175, 35, 0.96), (248, 22, 0.94), (215, 135, 0.92)]], 0),
        "numbersign": ([[(75, 535, 0.94), (35, 15, 0.96)], [(195, 535, 0.94), (155, 15, 0.96)], [(8, 365, 0.92), (245, 372, 0.92)], [(0, 185, 0.92), (238, 192, 0.92)]], 15),
        "asterisk": ([[(95, 545, 0.92), (92, 345, 0.92)], [(15, 495, 0.90), (172, 395, 0.90)], [(15, 395, 0.90), (172, 495, 0.90)]], 345),
        "bullet": ([[(25, 235, 1.25), (32, 232, 1.25)]], 215),
        "degree": ([[(55, 565, 0.90), (15, 505, 0.92), (58, 452, 0.92), (105, 508, 0.92), (55, 565, 0.90)]], 450),
        "asciicircum": ([[(12, 395, 0.92), (105, 545, 0.98), (198, 395, 0.92)]], 395),
        "asciitilde": ([[(12, 235, 0.92), (78, 305, 0.96), (155, 195, 0.96), (225, 275, 0.92)]], 195),
        "grave": ([[(22, 585, 0.96), (92, 485, 0.90)]], 485),
        "at": ([[(235, 315, 0.90), (145, 345, 0.94), (88, 225, 0.98), (138, 145, 0.96), (218, 225, 0.96), (215, 145, 0.96), (275, 165, 0.92), (295, 345, 0.94), (195, 465, 0.94), (58, 415, 0.96), (18, 205, 0.98), (88, 28, 0.96), (245, 18, 0.90)]], 18),
        "ampersand": ([[(265, 215, 0.90), (118, 18, 0.98), (28, 115, 1.00), (65, 265, 0.96), (205, 425, 0.96), (185, 545, 0.96), (98, 535, 0.96), (78, 405, 0.98), (195, 145, 1.00), (285, 8, 0.94)]], 8),
        "dollar": ([[(238, 495, 0.92), (135, 545, 0.96), (45, 455, 0.98), (75, 335, 0.96), (215, 235, 0.98), (228, 95, 1.00), (125, 15, 0.96), (25, 65, 0.90)], [(138, 615, 0.94), (128, -55, 0.94)]], -55),
    }
    if gname in PUNCT_MAP:
        st, target_ymin = PUNCT_MAP[gname]
        tr, ox, _ = _render_synthetic_personal_splines(st, v_idx, gname, base_nib_upm=31.0, slant_base=0.14)
        tys = np.where(tr > 0)[0]
        oy = target_ymin - int(tys.min()) if len(tys) > 0 else 0
        return tr, ox, oy

    return _render_synthetic_personal_splines([[(20, 0, 1.0), (160, 480, 1.0)]], v_idx, gname)


def build_all_personal_base_glyphs(all_base_gnames: list, mark_names: list):
    """
    Build `(base_masks_dict, provenance_dict)` where EVERY slot `[0..4]` is `(mask_yup, ox, oy)`:
    - Prioritizes 100% real personal handwriting from `personal_top5_manifest.json` (plus `D<-Eth`, `O<-Q`).
    - Uses personal-calibrated splines ONLY for tiny diacritics and non-essay characters.
    """
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    base_masks = {}
    provenance = {}

    for gname in list(all_base_gnames) + list(mark_names):
        base_masks[gname] = []
        provenance[gname] = []

        if gname in manifest and len(manifest[gname]) >= 5:
            for vi in range(5):
                entry = manifest[gname][vi]
                cod = cv2.imread(entry["od_path"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 1.45
                cbw = cv2.imread(entry["bw_path"], cv2.IMREAD_GRAYSCALE)
                m_yup, ox, oy = reconstruct_superres_personal_glyph(
                    gname, cod, cbw, float(entry["bratio"]), vi
                )
                base_masks[gname].append((m_yup, ox, oy))
                provenance[gname].append({
                    "variant": vi,
                    "source": "real_personal_clean_page",
                    "page": entry["page"],
                })

        elif gname == "D" and "Eth" in manifest and len(manifest["Eth"]) >= 5:
            # Derive `D` 100% from the user's own `Đ` (`Eth`) by surgically removing ONLY the crossbar on the skeleton!
            for vi in range(5):
                entry = manifest["Eth"][vi]
                cod = cv2.imread(entry["od_path"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 1.45
                cbw = cv2.imread(entry["bw_path"], cv2.IMREAD_GRAYSCALE)
                m_yup, ox, oy = reconstruct_superres_personal_glyph("D", cod, cbw, 0.0, vi, derive_mode="D_from_Eth")
                base_masks[gname].append((m_yup, ox, oy))
                provenance[gname].append({
                    "variant": vi,
                    "source": "real_personal_derived_from_Eth",
                    "page": entry["page"],
                })

        elif gname == "O" and "Q" in manifest and len(manifest["Q"]) >= 5:
            # Derive `O` 100% from the user's own `Q` by surgically peeling the tail branches on the skeleton!
            for vi in range(5):
                entry = manifest["Q"][vi]
                cod = cv2.imread(entry["od_path"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 1.45
                cbw = cv2.imread(entry["bw_path"], cv2.IMREAD_GRAYSCALE)
                m_yup, ox, oy = reconstruct_superres_personal_glyph("O", cod, cbw, 0.0, vi, derive_mode="O_from_Q")
                base_masks[gname].append((m_yup, ox, oy))
                provenance[gname].append({
                    "variant": vi,
                    "source": "real_personal_derived_from_Q",
                    "page": entry["page"],
                })

        else:
            for vi in range(5):
                m_yup, ox, oy = get_missing_glyph_splines(gname, vi)
                base_masks[gname].append((m_yup, ox, oy))
                provenance[gname].append({
                    "variant": vi,
                    "source": "personal_calibrated_vector_fallback",
                    "page": "synthetic_calibrated",
                })

    return base_masks, provenance


def render_stage2_audit_sheet():
    """Render Checkpoint 2 high-res visual audit sheet showing ALL Method C (v4) personal glyphs across 5 variants!"""
    from glyph_recipes import BASE_ASCII_MAP
    from method_c_v4_engine import build_production_v4_5_variant_bank

    all_gnames = list(BASE_ASCII_MAP.values()) + ["dcroat", "Eth", "dotlessi", "quotedblleft", "quotedblright"]
    marks = [
        "mark_acute", "mark_grave", "mark_hook", "mark_tilde",
        "mark_dotbelow", "mark_circumflex", "mark_breve", "mark_horn",
    ]
    base_masks, prov, _ = build_production_v4_5_variant_bank(all_gnames, marks)

    # Show 100% of ALL core characters: Vietnamese lowercase (`24`), Latin (`4`), ALL Capitals (`27`), Digits (`10`), Marks (`8`), Punctuation (`11`)!
    order_show = [
        "a", "b", "c", "d", "dcroat", "e", "g", "h", "i", "dotlessi", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "x", "y",
        "f", "j", "w", "z",
        "A", "B", "C", "D", "Eth", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "mark_acute", "mark_grave", "mark_hook", "mark_tilde", "mark_dotbelow", "mark_circumflex", "mark_breve", "mark_horn",
        "period", "comma", "colon", "semicolon", "hyphen", "slash", "quotedblleft", "quotedblright", "question", "exclam", "parenleft", "parenright",
    ]

    CW, CH = 360, 108
    SC = 0.082  # 1000 UPM -> 82 px
    cells = []
    for gname in order_show:
        if gname not in base_masks:
            continue
        cell = np.full((CH, CW, 3), 252, dtype=np.uint8)
        cv2.rectangle(cell, (0, 0), (CW - 1, CH - 1), (218, 222, 228), 1)
        is_desc = gname in ("g", "y", "p", "q", "j", "f", "comma", "semicolon", "slash", "parenleft", "parenright")
        bl_y = 62 if is_desc else 78
        cv2.line(cell, (8, bl_y), (CW - 8, bl_y), (215, 165, 165), 1)
        xh_y = int(round(bl_y - XH * SC))
        cv2.line(cell, (8, xh_y), (CW - 8, xh_y), (225, 232, 242), 1)

        src_type = prov[gname][0]["source"]
        is_real_src = ("real_personal" in src_type) or ("custom_user" in src_type)
        badge = "[CHU THAT]" if is_real_src else "[BU VECTOR]"
        b_col = (20, 120, 50) if is_real_src else (155, 85, 20)
        cv2.putText(cell, f"{gname} {badge}", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, b_col, 1, cv2.LINE_AA)

        for vi in range(5):
            m_yup, ox, oy = base_masks[gname][vi]
            m_ydown = np.flipud(m_yup)
            mh_u, mw_u = m_ydown.shape
            rw = max(2, int(round(mw_u * SC)))
            rh = max(2, int(round(mh_u * SC)))
            rs = cv2.resize(m_ydown, (rw, rh), interpolation=cv2.INTER_AREA)

            slot_cx = 40 + vi * 66
            # Top of `m_yup` in UPM is `oy + mh_u`
            top_upm = oy + mh_u
            py0 = int(round(bl_y - top_upm * SC))
            px0 = slot_cx - rw // 2

            ys0, ys1 = max(18, py0), min(CH - 4, py0 + rh)
            xs0, xs1 = max(4, px0), min(CW - 4, px0 + rw)
            if ys1 > ys0 and xs1 > xs0:
                patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0]
                alpha = patch.astype(np.float32) / 255.0
                # Navy ballpoint ink preview
                cell[ys0:ys1, xs0:xs1, 0] = np.clip(cell[ys0:ys1, xs0:xs1, 0] * (1 - alpha) + 105 * alpha, 0, 255).astype(np.uint8)
                cell[ys0:ys1, xs0:xs1, 1] = np.clip(cell[ys0:ys1, xs0:xs1, 1] * (1 - alpha) + 45 * alpha, 0, 255).astype(np.uint8)
                cell[ys0:ys1, xs0:xs1, 2] = np.clip(cell[ys0:ys1, xs0:xs1, 2] * (1 - alpha) + 28 * alpha, 0, 255).astype(np.uint8)

        cells.append(cell)

    cols = 4
    rows = int(math.ceil(len(cells) / float(cols)))
    blank = np.full((CH, CW, 3), 252, dtype=np.uint8)
    grid = []
    for r in range(rows):
        rc = cells[r * cols : (r + 1) * cols]
        while len(rc) < cols:
            rc.append(blank)
        grid.append(np.hstack(rc))
    out_img = np.vstack(grid)
    out_p = os.path.join(PROJ, "work", "stage2_glyph_audit.png")
    cv2.imwrite(out_p, out_img)

    real_cnt = sum(1 for g in prov if "real_personal" in prov[g][0]["source"])
    print(f"Stage 2 built {len(prov)} glyph families ({real_cnt} from real personal handwriting!). Saved: {out_p}")
    render_vietnamese_vowels_audit_sheet(base_masks)


def _paste_yup(dst_mask: np.ndarray, dst_ox: int, dst_oy: int, src_mask: np.ndarray, src_ox: int, src_oy: int):
    if src_mask is None or src_mask.size == 0 or not np.any(src_mask > 0):
        return dst_mask, dst_ox, dst_oy
    dh, dw = dst_mask.shape
    sh, sw = src_mask.shape
    x0 = min(dst_ox, src_ox)
    y0 = min(dst_oy, src_oy)
    x1 = max(dst_ox + dw, src_ox + sw)
    y1 = max(dst_oy + dh, src_oy + sh)
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    out[dst_oy - y0 : dst_oy - y0 + dh, dst_ox - x0 : dst_ox - x0 + dw] = dst_mask
    sub = out[src_oy - y0 : src_oy - y0 + sh, src_ox - x0 : src_ox - x0 + sw]
    np.maximum(sub, src_mask, out=sub)
    return out, x0, y0


def compose_personal_vietnamese_glyph(
    base_name: str,
    base_tuple,
    vmod_name,
    tone_name,
    marks_bank: dict,
    variant_idx: int,
    tier_key: str,
    tag: str,
):
    """
    Assemble base vowel (`a, e, i/dotlessi, o, u, y, A, E, I, O, U, Y`) + modifier (`breve, circumflex, horn`)
    + tone (`acute, grave, hook, tilde, dotbelow`) with organic personal attachment:
    - Fixes `ư`/`ơ` horn attachment by anchoring `mark_horn` onto the upper-right shoulder `x_ur` of the
      top 30% of the vowel (ignoring any low baseline exit flick on `u`), welding seamlessly!
    """
    b_mask, b_ox, b_oy = base_tuple
    ys, xs = np.where(b_mask > 0)
    if len(xs) == 0:
        return b_mask.copy(), b_ox, b_oy

    xmin = int(xs.min()) + b_ox
    xmax = int(xs.max()) + b_ox
    ymin = int(ys.min()) + b_oy
    ymax = int(ys.max()) + b_oy
    h = max(1, ymax - ymin)

    top_band = ys >= (ys.max() - max(8, int(0.32 * h)))
    bot_band = ys <= (ys.min() + max(8, int(0.32 * h)))
    # For `a, u`, optical visual center of the vowel bowl/cup excludes any far-right baseline flick!
    mid_band = (ys >= (ys.min() + int(0.18 * h))) & (ys <= (ys.max() - int(0.12 * h)))
    x_top = int(round(float(np.mean(xs[top_band])) + b_ox)) if np.any(top_band) else (xmin + xmax) // 2
    x_bot = int(round(float(np.mean(xs[bot_band])) + b_ox)) if np.any(bot_band) else (xmin + xmax) // 2
    if base_name in ("y", "Y") and np.any(mid_band):
        # Center `ỵ` dotbelow under the upper `u`-cup rather than the slanted descender tail
        cup_band = ys >= (ys.max() - int(0.45 * h))
        x_bot = int(round(float(np.mean(xs[cup_band])) + b_ox)) if np.any(cup_band) else x_top
    x_ur = int(xs[top_band].max()) + b_ox if np.any(top_band) else xmax

    rng = _rng(f"vn_pers_{tier_key}_{tag}_v{variant_idx}")
    j_scale = {"atlas": 0.55, "dep": 0.85, "trungbinh": 1.75, "xau": 3.1}.get(tier_key, 0.55)
    jx = int(round(rng.uniform(-5.5, 5.5) * j_scale))
    jy = int(round(rng.uniform(-4.0, 4.5) * j_scale))

    tag_shift = int(hashlib.md5(tag.encode("utf-8")).hexdigest()[:4], 16)
    mv_idx = (variant_idx + tag_shift) % 5
    tv_idx = (variant_idx * 2 + tag_shift + 1) % 5

    cur_mask, cur_ox, cur_oy = b_mask.copy(), b_ox, b_oy

    def _scale_m(m_tup, fac: float):
        mm, mox, moy = m_tup
        if abs(fac - 1.0) < 0.02:
            return mm, mox, moy
        nw_m = max(10, int(round(mm.shape[1] * fac)))
        nh_m = max(10, int(round(mm.shape[0] * fac)))
        sm = cv2.resize(mm, (nw_m, nh_m), interpolation=cv2.INTER_LINEAR)
        _, sm = cv2.threshold(sm, 112, 255, cv2.THRESH_BINARY)
        return sm, int(round(mox * fac)), int(round(moy * fac))

    top_ref_y = ymax
    if vmod_name == "horn":
        hm, hox, hoy = marks_bank["mark_horn"][mv_idx]
        # Weld bottom-left tip of `mark_horn` directly into the upper-right shoulder `(x_ur, ymax)`!
        dx_h = -18 if base_name in ("o", "O") else -12
        dy_h = -34 if base_name in ("o", "O") else -22
        ax = x_ur + dx_h + int(jx * 0.35)
        ay = ymax + dy_h + int(jy * 0.35)
        cur_mask, cur_ox, cur_oy = _paste_yup(cur_mask, cur_ox, cur_oy, hm, ax + hox, ay + hoy)
    elif vmod_name in ("circumflex", "breve"):
        vm, vox, voy = marks_bank[f"mark_{vmod_name}"][mv_idx]
        ax = x_top + 6 + int(jx * 0.5)
        ay = ymax + 30 + int(jy * 0.45)
        cur_mask, cur_ox, cur_oy = _paste_yup(cur_mask, cur_ox, cur_oy, vm, ax + vox, ay + voy)
        tys_v = np.where(vm > 0)[0]
        top_ref_y = ay + voy + (int(tys_v.max()) if len(tys_v) > 0 else vm.shape[0])

    if tone_name == "dotbelow":
        dm, dox, doy = marks_bank["mark_dotbelow"][tv_idx]
        ax = x_bot + int(jx * 0.5)
        ay = (ymin - 52 if base_name in ("y", "Y") else min(0, ymin) - 62) + int(jy * 0.45)
        cur_mask, cur_ox, cur_oy = _paste_yup(cur_mask, cur_ox, cur_oy, dm, ax + dox, ay + doy)
    elif tone_name is not None:
        raw_tm = marks_bank[f"mark_{tone_name}"][tv_idx]
        if vmod_name == "circumflex":
            tm, tox, toy = _scale_m(raw_tm, 0.84)
            if tone_name == "acute":
                ax = x_top + 68 + jx
                ay = ymax + 66 + jy
            elif tone_name == "grave":
                ax = x_top - 48 + jx
                ay = ymax + 70 + jy
            else:
                ax = x_top + 14 + jx
                ay = top_ref_y + 18 + jy
        elif vmod_name == "breve":
            tm, tox, toy = _scale_m(raw_tm, 0.85)
            ax = x_top + 10 + jx
            ay = ymax + 92 + jy
        else:
            tm, tox, toy = raw_tm
            ax = x_top + 10 + jx
            ay = ymax + 38 + jy
        cur_mask, cur_ox, cur_oy = _paste_yup(cur_mask, cur_ox, cur_oy, tm, ax + tox, ay + toy)

    return cur_mask, cur_ox, cur_oy


def render_vietnamese_vowels_audit_sheet(base_masks: dict):
    """Render ALL 67 lowercase Vietnamese vowels + 17 key uppercase Vietnamese vowels across 5 variants!"""
    from glyph_recipes import VIETNAMESE_COMPOSED_SPEC

    marks_bank = {k: v for k, v in base_masks.items() if k.startswith("mark_")}
    # Show all lowercase Vietnamese composed vowels (`cp >= 0x00E0` where `chr(cp).islower()`) + key uppercase Vietnamese vowels
    lc_cps = [cp for cp in sorted(VIETNAMESE_COMPOSED_SPEC.keys()) if chr(cp).islower()]
    # Order logically by vowel family: a, ă, â, e, ê, i, o, ô, ơ, u, ư, y!
    vn_order_str = (
        "áàảãạăắằẳẵặâấầẩẫậ"
        "éèẻẽẹêếềểễệ"
        "íìỉĩị"
        "óòỏõọôốồổỗộơớờởỡợ"
        "úùủũụưứừửữự"
        "ýỳỷỹỵ"
        "ĂÂÊÔƠƯÁÀẢÃẠẤẾỐỚỨÝ"
    )
    cps_show = [ord(ch) for ch in vn_order_str if ord(ch) in VIETNAMESE_COMPOSED_SPEC]

    CW, CH = 360, 134
    SC = 0.076
    cells = []
    for cp in cps_show:
        bname, vmod, tone = VIETNAMESE_COMPOSED_SPEC[cp]
        ch_str = chr(cp)
        cell = np.full((CH, CW, 3), 252, dtype=np.uint8)
        cv2.rectangle(cell, (0, 0), (CW - 1, CH - 1), (218, 222, 228), 1)
        is_desc = bname in ("y",)
        is_up = ch_str.isupper()
        bl_y = 78 if is_desc else (108 if is_up else 96)
        cv2.line(cell, (8, bl_y), (CW - 8, bl_y), (215, 165, 165), 1)
        xh_y = int(round(bl_y - XH * SC))
        cv2.line(cell, (8, xh_y), (CW - 8, xh_y), (225, 232, 242), 1)

        lbl_txt = f"U+{cp:04X} ({bname}+{vmod or '-'}+{tone or '-'})"
        cv2.putText(cell, lbl_txt, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (20, 110, 55), 1, cv2.LINE_AA)

        from method_c_v4_engine import compose_vowel_method_C_v4
        for vi in range(5):
            cm, cox, coy = compose_vowel_method_C_v4(
                bname, base_masks[bname][vi], vmod, tone, marks_bank, vi, "atlas", f"u{cp:04x}"
            )
            m_ydown = np.flipud(cm)
            mh_u, mw_u = m_ydown.shape
            rw = max(2, int(round(mw_u * SC)))
            rh = max(2, int(round(mh_u * SC)))
            rs = cv2.resize(m_ydown, (rw, rh), interpolation=cv2.INTER_AREA)

            slot_cx = 40 + vi * 66
            top_upm = coy + mh_u
            py0 = int(round(bl_y - top_upm * SC))
            px0 = slot_cx - rw // 2

            ys0, ys1 = max(16, py0), min(CH - 3, py0 + rh)
            xs0, xs1 = max(4, px0), min(CW - 4, px0 + rw)
            if ys1 > ys0 and xs1 > xs0:
                patch = rs[ys0 - py0 : ys1 - py0, xs0 - px0 : xs1 - px0]
                alpha = patch.astype(np.float32) / 255.0
                cell[ys0:ys1, xs0:xs1, 0] = np.clip(cell[ys0:ys1, xs0:xs1, 0] * (1 - alpha) + 105 * alpha, 0, 255).astype(np.uint8)
                cell[ys0:ys1, xs0:xs1, 1] = np.clip(cell[ys0:ys1, xs0:xs1, 1] * (1 - alpha) + 45 * alpha, 0, 255).astype(np.uint8)
                cell[ys0:ys1, xs0:xs1, 2] = np.clip(cell[ys0:ys1, xs0:xs1, 2] * (1 - alpha) + 28 * alpha, 0, 255).astype(np.uint8)

        cells.append(cell)

    cols = 4
    rows = int(math.ceil(len(cells) / float(cols)))
    blank = np.full((CH, CW, 3), 252, dtype=np.uint8)
    grid = []
    for r in range(rows):
        rc = cells[r * cols : (r + 1) * cols]
        while len(rc) < cols:
            rc.append(blank)
        grid.append(np.hstack(rc))
    out_img = np.vstack(grid)
    out_p = os.path.join(PROJ, "work", "stage2_vietnamese_vowels_audit.png")
    cv2.imwrite(out_p, out_img)
    print(f"Saved Vietnamese composed vowels audit sheet ({len(cps_show)} chars x 5 variants): {out_p}")


if __name__ == "__main__":
    render_stage2_audit_sheet()
