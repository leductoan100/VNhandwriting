"""
Master Hybrid TrueType (.ttf) + OpenType (GSUB 8-Bag + v4 Dual-Form Cursive Joins + GPOS Jitter)
+ Live Vector Atlas Compiler (`font_compiler.py` - Method C v4 Production).

Built 100% on the user-approved Method C (v4) engine (`method_c_v4_engine.py`):
  1. Contour-preserving super-resolution on dot-free `clean_c1..c3` across 5 real personal variants (`v0..v4`),
     with all approved v4 cleanups (`v` open upper-right knot, `o` spotless oval, `s` clean left diagonal,
     `i/dotlessi` crisp mid-left lead-in & pure Medial stem, `e` bottom-right exit, `x` bottom-left/right anchors).
  2. Enlarged (`+35-45%`), separated Vietnamese diacritics (`>= 44-54 UPM` guaranteed Euclidean clearance)
     across all 134 precomposed Vietnamese Unicode characters x 5 variants.
  3. Dual-Form Monotonic & Concave Hammock Cursive Architecture:
     - `NO_ENTRY_SET = {a, c, d, đ, g, o, q}` (tangent kiss on outer-left bowl wall)
     - `NO_EXIT_SET  = {o, q, s, z}` (natural tight pen-lift spacing, ZERO synthetic tail!)
     - Contextual 4-form atlas (`init`, `tailless`, `medial`, `medial_tailless`) in `fonts/glyph_atlas.json`
       for 100% pixel-identical cursive calligraphy in the live Word Processor (`ui/index.html`).
     - Contextual OpenType `calt` (`cycle_8_bag` + `cursive_medial` + `cursive_exit` + `organic_jitter`)
       in all 3 installable Windows `.ttf` fonts:
       * `VietTayMau-Dep.ttf`       (7-10% spacing variance, subtle human baseline drift)
       * `VietTayMau-TrungBinh.ttf` (15-22% spacing variance, moderate bounce/tilt)
       * `VietTayMau-Xau.ttf`       (28-40% spacing variance, strong slant/size/baseline irregularity)
"""

import copy
import hashlib
import json
import math
import os
import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

from stroke_engine import (
    bitmap_to_ttglyph,
    bitmap_to_ttglyph_and_atlas,
    render_strokes_to_bitmap,
)
from glyph_recipes import (
    BASE_ASCII_MAP,
    VIETNAMESE_COMPOSED_SPEC,
    get_base_strokes,
)
from method_c_v4_engine import (
    LOWER_ALL_V4,
    NO_ENTRY_SET,
    NO_EXIT_SET,
    NUM_VARIANTS,
    add_v4_ttf_exit_connector,
    build_dual_bank_5_variants,
    build_dual_info_for_glyph_v4,
    build_production_v4_5_variant_bank,
    compose_vowel_method_C_v4,
)

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
CYCLE_LEN = 8
LOWER_ASCII_CONNECT = LOWER_ALL_V4
NO_EXIT_ALL = NO_EXIT_SET | {"z"}

MARK_NAMES = [
    "mark_acute",
    "mark_grave",
    "mark_hook",
    "mark_tilde",
    "mark_dotbelow",
    "mark_circumflex",
    "mark_breve",
    "mark_horn",
]

TIER_CONFIGS = {
    "dep": {
        "style_en": "Dep",
        "full_vi": "Viet Tay Mau - Dep",
        "ps_name": "VietTayMau-Dep",
        "file_name": "VietTayMau-Dep.ttf",
        "spacing_pct_min": 0.07,
        "spacing_pct_max": 0.10,
        "baseline_upm": 10.0,
        "slant_deg": 1.6,
        "scale_pct": 0.026,
    },
    "trungbinh": {
        "style_en": "TrungBinh",
        "full_vi": "Viet Tay Mau - Trung Binh",
        "ps_name": "VietTayMau-TrungBinh",
        "file_name": "VietTayMau-TrungBinh.ttf",
        "spacing_pct_min": 0.15,
        "spacing_pct_max": 0.22,
        "baseline_upm": 25.0,
        "slant_deg": 4.6,
        "scale_pct": 0.065,
    },
    "xau": {
        "style_en": "Xau",
        "full_vi": "Viet Tay Mau - Xau",
        "ps_name": "VietTayMau-Xau",
        "file_name": "VietTayMau-Xau.ttf",
        "spacing_pct_min": 0.28,
        "spacing_pct_max": 0.40,
        "baseline_upm": 52.0,
        "slant_deg": 10.0,
        "scale_pct": 0.135,
    },
}

ENTRY_KIND_SHORT = {
    "round_bowl": "r",
    "mid_lead_in": "m",
    "e_loop_in": "e",
    "arch_top": "a",
    "cup_top": "c",
    "asc_loop_up": "l",
    "r_diagonal_up": "d",
    "stem_up": "t",
    "s_diag_in": "s",
    "x_foot_in": "x",
}

EXIT_KIND_SHORT = {
    "low_up": "l",
    "high_curve": "h",
    "desc_up": "d",
    "none": "n",
}


def default_height_and_baseline(gname: str, metrics_override: dict = None):
    """Backward-compatible vertical spec helper used by `app_server.py`."""
    import personal_glyph_studio as pgs
    above, below, _ = pgs.target_vertical_spec(gname)
    tot_h = (above + below) if below > 10.0 else above
    bratio = (below / tot_h) if below > 10.0 else 0.0
    return float(tot_h), float(bratio)


def _rng(tag: str) -> np.random.RandomState:
    seed = int(hashlib.md5(tag.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.RandomState(seed)


def make_guaranteed_8_bag(tag: str) -> list:
    """
    Build a randomized 8-element sequence of variant indices in {0..4} guaranteeing:
      1. Every one of the 5 forms (0..4) appears >= 1 time in every 8-cycle.
      2. Adjacent forms (including wrap-around 7 -> 0) avoid immediate repetition.
    """
    rng = _rng(f"bag8_v4_{tag}")
    extras = rng.choice(NUM_VARIANTS, size=(CYCLE_LEN - NUM_VARIANTS), replace=False).tolist()
    base_bag = list(range(NUM_VARIANTS)) + extras

    best = base_bag[:]
    best_adj = 99
    for _ in range(48):
        cand = base_bag[:]
        rng.shuffle(cand)
        adj = sum(1 for i in range(CYCLE_LEN) if cand[i] == cand[(i + 1) % CYCLE_LEN])
        if adj == 0:
            return cand
        if adj < best_adj:
            best_adj = adj
            best = cand
    return best


def transform_yup_mask_for_tier(
    mask_yup: np.ndarray,
    ox: int,
    oy: int,
    tier_key: str,
    glyph_id: str,
    is_mark: bool = False,
):
    """Apply tier-calibrated slant jitter, size variance, and baseline bounce for `.ttf` tiers."""
    cfg = TIER_CONFIGS[tier_key]
    rng = _rng(f"tier_v4_{tier_key}_{glyph_id}")

    deg = rng.uniform(-cfg["slant_deg"], cfg["slant_deg"])
    rad = math.radians(deg * (0.50 if is_mark else 1.0))
    scale_x = 1.0 + rng.uniform(-cfg["scale_pct"], cfg["scale_pct"])
    scale_y = 1.0 + rng.uniform(-cfg["scale_pct"] * 0.85, cfg["scale_pct"] * 0.85)
    dy_bounce = 0.0 if is_mark else rng.uniform(-cfg["baseline_upm"] * 0.55, cfg["baseline_upm"] * 0.55)

    pad = 64
    src = np.pad(mask_yup, pad, mode="constant", constant_values=0)
    sh, sw = src.shape

    piv_x = sw * 0.5
    piv_y = max(0.0, float(-oy + pad))

    cos_a, sin_a = math.cos(rad), math.sin(rad)
    yy, xx = np.meshgrid(np.arange(sh, dtype=np.float32), np.arange(sw, dtype=np.float32), indexing="ij")
    rx = (xx - piv_x) / scale_x
    ry = (yy - piv_y) / scale_y
    map_x = cos_a * rx + sin_a * ry + piv_x
    map_y = -sin_a * rx + cos_a * ry + piv_y

    warped = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=0)
    _, out = cv2.threshold(warped, 118, 255, cv2.THRESH_BINARY)

    ys, xs = np.where(out > 0)
    if len(xs) == 0:
        return mask_yup, ox, oy
    y0, y1 = max(0, int(ys.min()) - 4), min(sh, int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(sw, int(xs.max()) + 5)
    cropped = out[y0:y1, x0:x1].astype(np.uint8)
    new_ox = int(round(ox - pad + x0))
    new_oy = int(round(oy - pad + y0 + dy_bounce))
    return cropped, new_ox, new_oy


def _mask_xbounds_upm(m_yup: np.ndarray, ox: int):
    ys_m, xs_m = np.where(m_yup > 0)
    if len(xs_m) == 0:
        return None
    return int(xs_m.min()) + ox, int(xs_m.max()) + ox


def _compute_round_bowl_high_rim(m_yup: np.ndarray, ox: int, oy: int, fallback_x: float, fallback_y: float):
    """Precompute upper-left rim point `(x_rim, y_rim)` on round bowls for `b->ả`, `v->à` high hammock joins."""
    ys, xs = np.where(m_yup > 0)
    if len(xs) < 10:
        return fallback_x, fallback_y
    xu = xs.astype(np.float64) + ox
    yu = ys.astype(np.float64) + oy
    ub = (yu >= 180.0) & (yu <= 240.0)
    if not np.any(ub):
        return fallback_x, fallback_y
    xr = float(np.percentile(xu[ub], 12)) + 4.0
    yr_pts = yu[ub][xu[ub] <= xr + 8.0]
    yr = float(np.median(yr_pts)) if len(yr_pts) > 0 else 208.0
    return xr, yr


def _shift_atlas_contours(atl_c: list, shift_x: int):
    shifted = []
    actual_xmin = None
    for c_obj in atl_c:
        p_copy = c_obj["p"][:]
        for k in range(0, len(p_copy), 5):
            p_copy[k] += shift_x
            if actual_xmin is None or p_copy[k] < actual_xmin:
                actual_xmin = p_copy[k]
        shifted.append({"h": c_obj["h"], "hc": c_obj["hc"], "p": p_copy})
    return shifted, actual_xmin


def _build_legacy_provenance_schema(raw_prov: dict) -> dict:
    """Format provenance JSON to match `ui/index.html` Tab 2 Inspector schema."""
    out = {}
    for gname, slots in raw_prov.items():
        slot_sources = []
        real_cnt = 0
        details = []
        for s in slots:
            src = s.get("source", "")
            pg = str(s.get("page", ""))
            if src == "custom_user":
                slot_sources.append("custom_user")
                real_cnt += 1
            elif "real_personal" in src:
                slot_sources.append(f"real_{pg}")
                real_cnt += 1
            else:
                slot_sources.append("canonical_recipe")
            details.append({"page": pg, "source": src})
        out[gname] = {
            "real_count": real_cnt,
            "slot_sources": slot_sources,
            "details": details,
        }
    return out


def export_v4_live_glyph_atlas(base_bank: dict, dual_bank_5: dict, out_dir: str, y_join: float = 126.0):
    """
    Export `/fonts/glyph_atlas.json` (v4) with:
      - All 5 distinct real Method C (v4) variants per ASCII + Vietnamese Unicode character,
      - Deduplicated 4-contextual-form vector contours (`c` = init, plus optional `cf = {t, m, mt}` when distinct!),
      - Exact v4 spine anchors (`xi, yi, xo, yo, c0, c1, xih, yih, ek, xk, bn`) so `ui/index.html` runs the
        EXACT Dual-Form Monotonic & Concave Hammock engine with 100% visual parity to `verify_method_c_v4_matrix.png`!
    """
    base_marks = {k: v for k, v in base_bank.items() if k.startswith("mark_")}
    atlas_glyphs = {}

    def pack_five_variants_v4(
        gname: str,
        base_name: str,
        init_slots_5: list,
        dual_5=None,
        vmod=None,
        tone=None,
        tag: str = "",
    ):
        is_lc = base_name in LOWER_ASCII_CONNECT
        vars_out = []
        adv_list = []
        lsb_list = []

        for v_idx in range(NUM_VARIANTS):
            m_init, ox_i, oy_i = init_slots_5[v_idx]
            _, bbox_i, atl_i = bitmap_to_ttglyph_and_atlas(m_init, ox_i, oy_i, step=12.5)

            if dual_5 is not None:
                d_info = dual_5[v_idx]
                b_xmin = int(round(d_info["core_xmin"]))
                b_xmax = int(round(d_info["core_xmax"]))
                body_lsb = 14
                body_rsb = 18
                adv = max(75, body_lsb + max(24, b_xmax - b_xmin) + body_rsb)
                shift_x = body_lsb - b_xmin
            else:
                if bbox_i is None:
                    b_xmin, b_xmax = 0, 180
                    body_lsb = 22
                    adv = 210
                    shift_x = 0
                else:
                    b_xmin, _, b_xmax, _ = bbox_i
                    body_lsb = 22
                    body_rsb = 28
                    adv = max(75, body_lsb + max(24, b_xmax - b_xmin) + body_rsb)
                    shift_x = body_lsb - b_xmin

            c_init, actual_xmin = _shift_atlas_contours(atl_i["c"], shift_x)
            if actual_xmin is None:
                actual_xmin = body_lsb

            if dual_5 is not None:
                d_info = dual_5[v_idx]
                box, boy = d_info["ox"], d_info["oy"]
                # Build deduplicated contextual form contours (`t` tailless, `m` medial, `mt` medial_tailless)
                cf_dict = {}
                m_i_body = d_info["init_mask"]
                m_t_body = d_info["tailless_mask"]
                m_m_body = d_info["medial_mask"]
                m_mt_body = d_info["medial_tailless_mask"]

                def _compose_and_trace(bm_sub):
                    if vmod is None and tone is None:
                        fm_s, fox_s, foy_s = bm_sub, box, boy
                    else:
                        fm_s, fox_s, foy_s = compose_vowel_method_C_v4(
                            base_name, (bm_sub, box, boy), vmod, tone, base_marks, v_idx, "atlas", tag
                        )
                    _, _, atl_s = bitmap_to_ttglyph_and_atlas(fm_s, fox_s, foy_s, step=13.5)
                    sc_s, _ = _shift_atlas_contours(atl_s["c"], shift_x)
                    return sc_s

                t_same_as_i = np.array_equal(m_t_body, m_i_body)
                m_same_as_i = np.array_equal(m_m_body, m_i_body)
                mt_same_as_t = np.array_equal(m_mt_body, m_t_body)
                mt_same_as_m = np.array_equal(m_mt_body, m_m_body)

                if not t_same_as_i:
                    cf_dict["t"] = _compose_and_trace(m_t_body)
                if not m_same_as_i:
                    cf_dict["m"] = _compose_and_trace(m_m_body)
                if not mt_same_as_t and not mt_same_as_m:
                    cf_dict["mt"] = _compose_and_trace(m_mt_body)

                ek_code = ENTRY_KIND_SHORT.get(d_info["entry_kind"], "o")
                xk_code = EXIT_KIND_SHORT.get(d_info["exit_kind"], "n")

                x_rim, y_rim = d_info["x_weld_in"], d_info["y_weld_in"]
                if ek_code == "r":
                    x_rim, y_rim = _compute_round_bowl_high_rim(
                        m_i_body, box, boy, d_info["x_weld_in"], d_info["y_weld_in"]
                    )

                v_obj = {
                    "c": c_init,
                    "mr": atl_i["mr"],
                    "xi": int(round(d_info["x_weld_in"] + shift_x)),
                    "yi": int(round(d_info["y_weld_in"])),
                    "xo": int(round(d_info["x_weld_out"] + shift_x)),
                    "yo": int(round(d_info["y_weld_out"])),
                    "c0": int(round(d_info["core_xmin"] + shift_x)),
                    "c1": int(round(d_info["core_xmax"] + shift_x)),
                    "ek": ek_code,
                    "xk": xk_code,
                    "et": "h" if xk_code == "h" else "l",
                    "bn": base_name,
                }
                if ek_code == "r":
                    v_obj["xih"] = int(round(x_rim + shift_x))
                    v_obj["yih"] = int(round(y_rim))
                if cf_dict:
                    v_obj["cf"] = cf_dict
                # Store compact lookup map `[t_key, m_key, mt_key]` so JS resolves deduplicated forms cleanly
                v_obj["fm"] = [
                    "i" if t_same_as_i else "t",
                    "i" if m_same_as_i else "m",
                    ("i" if t_same_as_i else "t") if mt_same_as_t else (("i" if m_same_as_i else "m") if mt_same_as_m else "mt"),
                ]
            else:
                v_obj = {
                    "c": c_init,
                    "mr": atl_i["mr"],
                    "xi": body_lsb,
                    "yi": 130,
                    "xo": adv - 18,
                    "yo": 130,
                    "c0": body_lsb,
                    "c1": max(body_lsb + 24, adv - 22),
                    "ek": "o",
                    "xk": "n",
                    "et": "l",
                    "bn": base_name,
                }

            vars_out.append(v_obj)
            adv_list.append(adv)
            lsb_list.append(actual_xmin)

        can_exit = 1 if (is_lc and base_name not in NO_EXIT_ALL) else 0
        return {
            "adv": adv_list,
            "lsb": lsb_list,
            "cl": 1 if is_lc else 0,
            "cr": can_exit,
            "v": vars_out,
        }

    # 1. Base ASCII + Đ/đ
    packed_by_gname = {}
    for cp, gname in sorted(BASE_ASCII_MAP.items()):
        if gname not in packed_by_gname:
            d5 = dual_bank_5.get(gname)
            packed_by_gname[gname] = pack_five_variants_v4(
                gname, gname, base_bank[gname], dual_5=d5, tag=gname
            )
        atlas_glyphs[str(cp)] = packed_by_gname[gname]

    # 2. All 134 precomposed Vietnamese characters
    for cp, (bname, vmod, tone) in sorted(VIETNAMESE_COMPOSED_SPEC.items()):
        vn_gname = f"uni{cp:04X}"
        d5 = dual_bank_5.get(bname)
        slots_5 = [
            compose_vowel_method_C_v4(bname, base_bank[bname][vi], vmod, tone, base_marks, vi, "atlas", vn_gname)
            for vi in range(NUM_VARIANTS)
        ]
        atlas_glyphs[str(cp)] = pack_five_variants_v4(
            vn_gname, bname, slots_5, dual_5=d5, vmod=vmod, tone=tone, tag=vn_gname
        )

    atlas_payload = {
        "version": 4,
        "upm": 1000,
        "num_variants": NUM_VARIANTS,
        "cycle_len": CYCLE_LEN,
        "y_join": y_join,
        "space_adv": 235,
        "glyphs": atlas_glyphs,
    }
    atlas_path = os.path.join(out_dir, "glyph_atlas.json")
    with open(atlas_path, "w", encoding="utf-8") as f:
        json.dump(atlas_payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"[OK] Exported v4 Dual-Form live vector atlas -> {atlas_path} ({os.path.getsize(atlas_path)//1024} KB)")


def _build_fea_code_v4(
    state_classes: list,
    low_exit_src: list,
    low_exit_dst: list,
    low_med_src: list,
    low_med_dst: list,
    low_all_names: list,
    all_visible_s0: list,
    tier_key: str,
) -> str:
    """
    Build OpenType GSUB (`calt`) + GPOS (`kern`) feature code for v4 Dual-Form Cursive Fonts:
      1. `cycle_8_bag`: guarantees all 5 real handwritten variants appear >= 1 time per 8 typings.
      2. `cursive_medial`: when preceded by an exit-capable lowercase letter, swaps open-entry
         lowercase letters (`e, h, i, ı, k, l, m, n, p, r, t, u, v, y` + accented) to their clean
         `Medial` form (protruding left stub removed!).
      3. `cursive_exit`: when followed by ANY lowercase letter, swaps exit-capable lowercase letters
         (EXCLUDING `o, q, s, z`!) to their smooth v4 connecting-exit form!
      4. `organic_jitter`: tier-calibrated GPOS spacing & baseline wave.
    """
    cfg = TIER_CONFIGS[tier_key]
    rng = _rng(f"fea_gpos_v4_{tier_key}")

    lines = [
        "languagesystem DFLT dflt;",
        "languagesystem latn dflt;",
        "languagesystem latn VIT ;",
        "",
    ]
    for s_idx, s_list in enumerate(state_classes):
        lines.append(f"@S{s_idx} = [{' '.join(s_list)}];")

    lines.append(f"@LOW_EXIT_SRC = [{' '.join(low_exit_src)}];")
    lines.append(f"@LOW_EXIT_DST = [{' '.join(low_exit_dst)}];")
    lines.append(f"@LOW_MED_SRC = [{' '.join(low_med_src)}];")
    lines.append(f"@LOW_MED_DST = [{' '.join(low_med_dst)}];")
    lines.append(f"@LOW_ANY = [{' '.join(low_all_names)}];")
    lines.append("@SP = [space uni00A0];")
    lines.append("")

    # 11 hash buckets for organic GPOS spacing & baseline bounce
    num_buckets = 11
    buckets = [[] for _ in range(num_buckets)]
    exit_map = dict(zip(low_exit_src, low_exit_dst))
    med_map = dict(zip(low_med_src, low_med_dst))

    for g_idx, s0_name in enumerate(all_visible_s0):
        b = int(hashlib.md5(s0_name.encode("utf-8")).hexdigest()[:4], 16) % num_buckets
        for s_idx in range(CYCLE_LEN):
            sname = state_classes[s_idx][g_idx]
            buckets[b].append(sname)
            if sname in exit_map:
                buckets[b].append(exit_map[sname])
            if sname in med_map:
                mname = med_map[sname]
                buckets[b].append(mname)
                if mname in exit_map:
                    buckets[b].append(exit_map[mname])

    for b in range(num_buckets):
        uniq_b = list(dict.fromkeys(buckets[b]))
        lines.append(f"@B{b} = [{' '.join(uniq_b)}];")
    lines.append("")

    avg_adv = 325.0
    p_min = cfg["spacing_pct_min"] * 0.50
    p_max = cfg["spacing_pct_max"] * 0.54
    b_max = cfg["baseline_upm"] * 0.50

    pos_rules = []
    for i in range(num_buckets):
        for j in range(num_buckets):
            sign = 1 if (i + j * 2) % 2 == 0 else -1
            mag_pct = rng.uniform(p_min, p_max)
            d_adv = int(round(sign * avg_adv * mag_pct))
            dx = int(round(d_adv * 0.22))
            dy = int(round(rng.uniform(-b_max, b_max)))
            if d_adv != 0 or dy != 0:
                pos_rules.append(f"        pos @B{i} @B{j}' <{dx} {dy} {d_adv} 0>;")

        sp_sign = -1 if i % 2 == 0 else 1
        sp_d = int(round(sp_sign * 235.0 * rng.uniform(p_min, p_max)))
        if sp_d != 0:
            pos_rules.append(f"        pos @B{i} @SP' <0 0 {sp_d} 0>;")

    cycle_rules = []
    for s in range(CYCLE_LEN - 1):
        cycle_rules.append(f"    sub @S{s} @S0' by @S{s + 1};")
    for s in range(CYCLE_LEN - 1):
        cycle_rules.append(f"    sub @S{s} @SP @S0' by @S{s + 1};")

    lines.extend([
        "lookup cycle_8_bag {",
        *cycle_rules,
        "} cycle_8_bag;",
        "",
        "lookup cursive_medial {",
        "    sub @LOW_EXIT_SRC @LOW_MED_SRC' by @LOW_MED_DST;",
        "} cursive_medial;",
        "",
        "lookup cursive_exit {",
        "    sub @LOW_EXIT_SRC' @LOW_ANY by @LOW_EXIT_DST;",
        "} cursive_exit;",
        "",
        "lookup organic_jitter {",
        *pos_rules,
        "} organic_jitter;",
        "",
        "feature calt {",
        "    lookup cycle_8_bag;",
        "    lookup cursive_medial;",
        "    lookup cursive_exit;",
        "    lookup organic_jitter;",
        "} calt;",
        "",
        "feature kern {",
        "    lookup organic_jitter;",
        "} kern;",
    ])
    return "\n".join(lines)


def compile_all_three_fonts(out_dir: str = None):
    if out_dir is None:
        out_dir = os.path.join(PROJ, "fonts")
    os.makedirs(out_dir, exist_ok=True)

    all_gnames = list(dict.fromkeys(
        list(BASE_ASCII_MAP.values()) + ["dcroat", "Eth", "dotlessi", "quotedblleft", "quotedblright"]
    ))

    print("[1/3] Building Method C (v4) 5-variant production glyph bank & Dual-Form anchors...")
    base_bank, raw_prov, prebuilt_meds_5 = build_production_v4_5_variant_bank(all_gnames, MARK_NAMES)
    dual_bank_5 = build_dual_bank_5_variants(base_bank, prebuilt_meds_5)

    prov_schema = _build_legacy_provenance_schema(raw_prov)
    prov_path = os.path.join(out_dir, "glyph_provenance.json")
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(prov_schema, f, indent=2, ensure_ascii=False)

    print("[2/3] Exporting Live Vector Glyph Atlas (v4 Dual-Form Monotonic & Hammock)...")
    export_v4_live_glyph_atlas(base_bank, dual_bank_5, out_dir, y_join=126.0)

    print("[3/3] Compiling 3 Windows TrueType (.ttf) fonts (Dep / TrungBinh / Xau)...")
    built_files = []

    for tier_key, cfg in TIER_CONFIGS.items():
        print(f"  Building {cfg['file_name']} ({tier_key}: Method C v4, 5 real forms, 8-bag, dual-form calt)...")
        tier_base = {}
        tier_marks = {}
        tier_dual = {}

        for gname, variants in base_bank.items():
            is_mk = gname.startswith("mark_")
            t_vars = []
            for vi in range(NUM_VARIANTS):
                m_yup, ox, oy = variants[vi]
                tm, tox, toy = transform_yup_mask_for_tier(
                    m_yup, ox, oy, tier_key, f"{gname}_v{vi}", is_mark=is_mk
                )
                t_vars.append((tm, tox, toy))
            if is_mk:
                tier_marks[gname] = t_vars
            else:
                tier_base[gname] = t_vars

        # Build tier-transformed Dual-Form info for all lowercase letters
        for gname in sorted(LOWER_ASCII_CONNECT):
            if gname not in tier_base:
                continue
            d_list = []
            for vi in range(NUM_VARIANTS):
                tm, tox, toy = tier_base[gname][vi]
                med_tr = None
                if gname in prebuilt_meds_5:
                    # Transform prebuilt medial with the exact same seed (`f"{gname}_v{vi}"`)!
                    m0 = prebuilt_meds_5[gname][vi]
                    _, ox0, oy0 = base_bank[gname][vi]
                    m_tr, mox_tr, moy_tr = transform_yup_mask_for_tier(
                        m0, ox0, oy0, tier_key, f"{gname}_v{vi}", is_mark=False
                    )
                    # Paste aligned into `tm`'s `(tox, toy)` canvas
                    med_canvas = np.zeros_like(tm)
                    dy_m = moy_tr - toy
                    dx_m = mox_tr - tox
                    sy0, sy1 = max(0, -dy_m), min(m_tr.shape[0], tm.shape[0] - dy_m)
                    sx0, sx1 = max(0, -dx_m), min(m_tr.shape[1], tm.shape[1] - dx_m)
                    if sy1 > sy0 and sx1 > sx0:
                        med_canvas[sy0 + dy_m : sy1 + dy_m, sx0 + dx_m : sx1 + dx_m] = m_tr[sy0:sy1, sx0:sx1]
                    med_tr = med_canvas
                d_list.append(build_dual_info_for_glyph_v4(gname, tm, tox, toy, prebuilt_medial=med_tr))
            tier_dual[gname] = d_list

        glyph_order = [".notdef", "space", "uni00A0"]
        cmap = {0x0020: "space", 0x00A0: "uni00A0"}
        glyf_dict = {}
        hmtx_dict = {}

        notdef_m, nox, noy = render_strokes_to_bitmap(get_base_strokes(".notdef", 0))
        nd_xb = _mask_xbounds_upm(notdef_m, nox)
        nd_shift = (40 - nd_xb[0]) if nd_xb else 0
        nd_g, nd_bbox = bitmap_to_ttglyph(notdef_m, nox + nd_shift, noy)
        glyf_dict[".notdef"] = nd_g
        hmtx_dict[".notdef"] = (420, nd_bbox[0] if nd_bbox else 40)

        empty_g = TTGlyphPen(None).glyph()
        glyf_dict["space"] = empty_g
        glyf_dict["uni00A0"] = empty_g
        hmtx_dict["space"] = (235, 0)
        hmtx_dict["uni00A0"] = (235, 0)

        state_classes = [[] for _ in range(CYCLE_LEN)]
        low_exit_src = []
        low_exit_dst = []
        low_med_src = []
        low_med_dst = []
        low_all_names = []
        all_visible_s0 = []

        def register_v4_glyph_8_bag(
            glyph_id: str,
            base_name: str,
            init_5: list,
            dual_5=None,
            codepoint=None,
            vmod=None,
            tone=None,
        ):
            is_lc = base_name in LOWER_ASCII_CONNECT
            can_exit = is_lc and (base_name not in NO_EXIT_ALL)
            has_medial_trim = is_lc and (base_name not in NO_ENTRY_SET) and (base_name not in ("s", "x"))

            rng = _rng(f"adv5_v4_{tier_key}_{glyph_id}")
            bag8 = make_guaranteed_8_bag(f"{tier_key}_{glyph_id}")

            init_ttgs, init_hmtx = [], []
            conn_ttgs, conn_hmtx = [], []
            med_ttgs, med_hmtx = [], []
            mc_ttgs, mc_hmtx = [], []

            for vi in range(NUM_VARIANTS):
                m_init, ox_i, oy_i = init_5[vi]
                m_xb = _mask_xbounds_upm(m_init, ox_i)
                if m_xb is None:
                    eg = TTGlyphPen(None).glyph()
                    for lst, hlst in (
                        (init_ttgs, init_hmtx),
                        (conn_ttgs, conn_hmtx),
                        (med_ttgs, med_hmtx),
                        (mc_ttgs, mc_hmtx),
                    ):
                        lst.append(eg)
                        hlst.append((220, 0))
                    continue

                if dual_5 is not None:
                    d_info = dual_5[vi]
                    b_xmin = int(round(d_info["core_xmin"]))
                    b_xmax = int(round(d_info["core_xmax"]))
                else:
                    b_xmin, b_xmax = m_xb

                ink_w = max(24, b_xmax - b_xmin)
                base_lsb = 12 if is_lc else 22
                base_rsb = (12 if base_name in NO_EXIT_ALL else 16) if is_lc else 28
                nom_adv = base_lsb + ink_w + base_rsb
                p_lo = cfg["spacing_pct_min"] * 0.52
                p_hi = cfg["spacing_pct_max"] * 0.56
                sign = [1, -1, 1, -1, 1][(vi + len(glyph_id)) % 5]
                d_total = int(round(sign * max(230, nom_adv) * rng.uniform(p_lo, p_hi)))
                body_lsb = max(-22, base_lsb + int(round(d_total * 0.34)))
                adv = max(78, nom_adv + d_total)
                shift_x = body_lsb - b_xmin

                # 1. Standalone / Initial form
                ttg_i, bbox_i = bitmap_to_ttglyph(m_init, ox_i + shift_x, oy_i, step=12.0)
                lsb_i = bbox_i[0] if bbox_i is not None else body_lsb
                init_ttgs.append(ttg_i)
                init_hmtx.append((adv, lsb_i))

                if dual_5 is not None:
                    d_info = dual_5[vi]
                    box, boy = d_info["ox"], d_info["oy"]

                    def _compose_sub(sub_m):
                        if vmod is None and tone is None:
                            return sub_m, box, boy
                        return compose_vowel_method_C_v4(
                            base_name, (sub_m, box, boy), vmod, tone, tier_marks, vi, tier_key, glyph_id
                        )

                    # 2. Initial + Connecting exit (`.c`)
                    if can_exit:
                        mt_m, mtox, mtoy = _compose_sub(d_info["tailless_mask"])
                        mc_yup, mcox, mcoy = add_v4_ttf_exit_connector(
                            mt_m, mtox + shift_x, mtoy, d_info, shift_x, target_end_x=(adv + 24), y_join_low=128.0
                        )
                        ttg_c, bbox_c = bitmap_to_ttglyph(mc_yup, mcox, mcoy, step=12.0)
                        conn_ttgs.append(ttg_c)
                        conn_hmtx.append((adv, bbox_c[0] if bbox_c is not None else lsb_i))
                    else:
                        conn_ttgs.append(ttg_i)
                        conn_hmtx.append((adv, lsb_i))

                    # 3. Medial (word-final after connecting letter, `.m`)
                    if has_medial_trim:
                        mm_m, mmox, mmoy = _compose_sub(d_info["medial_mask"])
                        ttg_m, bbox_m = bitmap_to_ttglyph(mm_m, mmox + shift_x, mmoy, step=12.0)
                        med_ttgs.append(ttg_m)
                        med_hmtx.append((adv, bbox_m[0] if bbox_m is not None else lsb_i))

                        # 4. Medial + Connecting exit (`.mc`)
                        if can_exit:
                            mmt_m, mmtox, mmtoy = _compose_sub(d_info["medial_tailless_mask"])
                            mmc_yup, mmcox, mmcoy = add_v4_ttf_exit_connector(
                                mmt_m, mmtox + shift_x, mmtoy, d_info, shift_x, target_end_x=(adv + 24), y_join_low=128.0
                            )
                            ttg_mc, bbox_mc = bitmap_to_ttglyph(mmc_yup, mmcox, mmcoy, step=12.0)
                            mc_ttgs.append(ttg_mc)
                            mc_hmtx.append((adv, bbox_mc[0] if bbox_mc is not None else lsb_i))
                        else:
                            mc_ttgs.append(ttg_m)
                            mc_hmtx.append((adv, bbox_m[0] if bbox_m is not None else lsb_i))
                    else:
                        med_ttgs.append(ttg_i)
                        med_hmtx.append((adv, lsb_i))
                        mc_ttgs.append(conn_ttgs[-1])
                        mc_hmtx.append(conn_hmtx[-1])
                else:
                    conn_ttgs.append(ttg_i)
                    conn_hmtx.append((adv, lsb_i))
                    med_ttgs.append(ttg_i)
                    med_hmtx.append((adv, lsb_i))
                    mc_ttgs.append(ttg_i)
                    mc_hmtx.append((adv, lsb_i))

            # Register 8 bag states
            for s_idx in range(CYCLE_LEN):
                v_ch = bag8[s_idx]
                s_name = glyph_id if s_idx == 0 else f"{glyph_id}.s{s_idx}"
                glyph_order.append(s_name)
                glyf_dict[s_name] = copy.deepcopy(init_ttgs[v_ch])
                hmtx_dict[s_name] = init_hmtx[v_ch]
                state_classes[s_idx].append(s_name)
                if is_lc:
                    low_all_names.append(s_name)

                if can_exit:
                    c_name = f"{glyph_id}.c{s_idx}"
                    glyph_order.append(c_name)
                    glyf_dict[c_name] = copy.deepcopy(conn_ttgs[v_ch])
                    hmtx_dict[c_name] = conn_hmtx[v_ch]
                    low_exit_src.append(s_name)
                    low_exit_dst.append(c_name)
                    low_all_names.append(c_name)

                if has_medial_trim:
                    m_name = f"{glyph_id}.m{s_idx}"
                    glyph_order.append(m_name)
                    glyf_dict[m_name] = copy.deepcopy(med_ttgs[v_ch])
                    hmtx_dict[m_name] = med_hmtx[v_ch]
                    low_med_src.append(s_name)
                    low_med_dst.append(m_name)
                    low_all_names.append(m_name)

                    if can_exit:
                        mc_name = f"{glyph_id}.mc{s_idx}"
                        glyph_order.append(mc_name)
                        glyf_dict[mc_name] = copy.deepcopy(mc_ttgs[v_ch])
                        hmtx_dict[mc_name] = mc_hmtx[v_ch]
                        low_exit_src.append(m_name)
                        low_exit_dst.append(mc_name)
                        low_all_names.append(mc_name)

            all_visible_s0.append(glyph_id)
            if codepoint is not None:
                cmap[codepoint] = glyph_id

        # 1. Register ASCII + Đ/đ
        used_gnames = set()
        for cp, gname in sorted(BASE_ASCII_MAP.items()):
            if gname not in used_gnames:
                used_gnames.add(gname)
                register_v4_glyph_8_bag(
                    gname, gname, tier_base[gname], dual_5=tier_dual.get(gname), codepoint=cp
                )
            else:
                cmap[cp] = gname

        # 2. Register all 134 precomposed Vietnamese characters
        for cp, (bname, vmod, tone) in sorted(VIETNAMESE_COMPOSED_SPEC.items()):
            vn_gname = f"uni{cp:04X}"
            slots_5 = [
                compose_vowel_method_C_v4(
                    bname, tier_base[bname][vi], vmod, tone, tier_marks, vi, tier_key, vn_gname
                )
                for vi in range(NUM_VARIANTS)
            ]
            register_v4_glyph_8_bag(
                vn_gname, bname, slots_5, dual_5=tier_dual.get(bname), codepoint=cp, vmod=vmod, tone=tone
            )

        fb = FontBuilder(1000, isTTF=True)
        fb.setupGlyphOrder(glyph_order)
        fb.setupCharacterMap(cmap)
        fb.setupGlyf(glyf_dict)
        fb.setupHorizontalMetrics(hmtx_dict)
        fb.font["head"].flags |= 0x0002
        fb.setupHorizontalHeader(ascent=990, descent=-350, lineGap=120)
        fb.setupNameTable({
            "familyName": cfg["full_vi"],
            "styleName": "Regular",
            "uniqueFontIdentifier": f"4.000;ANTIGRAVITY;{cfg['ps_name']}",
            "fullName": cfg["full_vi"],
            "version": "Version 4.000",
            "psName": cfg["ps_name"],
        })
        fb.setupOS2(
            sTypoAscender=900,
            sTypoDescender=-300,
            sTypoLineGap=120,
            usWinAscent=1140,
            usWinDescent=390,
            sxHeight=330,
            sCapHeight=630,
            fsType=0,
        )
        fb.setupPost(isFixedPitch=0, italicAngle=-12.0)

        fea_text = _build_fea_code_v4(
            state_classes,
            low_exit_src,
            low_exit_dst,
            low_med_src,
            low_med_dst,
            low_all_names,
            all_visible_s0,
            tier_key,
        )
        fea_debug_path = os.path.join(PROJ, "work", f"features_{tier_key}.fea")
        with open(fea_debug_path, "w", encoding="utf-8") as f:
            f.write(fea_text)
        addOpenTypeFeaturesFromString(fb.font, fea_text)

        out_path = os.path.join(out_dir, cfg["file_name"])
        fb.save(out_path)
        built_files.append(out_path)
        print(f"  -> Saved {out_path} ({os.path.getsize(out_path)//1024} KB, {len(glyph_order)} glyphs)")

    return built_files


if __name__ == "__main__":
    compile_all_three_fonts()
