"""
Handwriting Stroke Recipes & Vietnamese Smart Diacritic Composition Table.
Modeled directly after the slender, brisk gel-pen Vietnamese cadet/student script
in sample_pages/page1_camket.jpg & page2_so63.jpg.
"""

import math

# Vertical metric constants (1000 UPM) — empirically calibrated across Pages 1, 2, 3
XH = 330.0       # Lowercase x-height (compact bowls, 1.00x)
ASC = 695.0      # Tall slender loops/stems (b, d, h, k, l = 2.11x XH)
T_TOP = 590.0    # 't' stem top (1.79x XH)
CAP = 610.0      # Uppercase cap height (1.85x XH — naturally lower than ASC!)
DIG = 485.0      # Digits 0-9 height (1.47x XH)
DESC = -355.0    # Descender loops (g, j, p, q, y = -1.08x XH)


def _oval(cx, cy, rx, ry, start_deg=65, sweep_deg=365, steps=14, p_mid=1.0):
    """Generate natural hand-drawn oval control points."""
    pts = []
    for i in range(steps):
        ang = math.radians(start_deg + sweep_deg * (i / (steps - 1)))
        p = 0.82 if i in (0, steps - 1) else p_mid
        pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang), p))
    return pts


def get_base_strokes(name: str, variant: int = 0):
    """
    Return list of strokes [(x, y, pressure), ...] in unslanted upright coordinates
    (global rightward slant is applied during rendering).
    variant in {0, 1, 2} introduces genuine structural allograph nuances.
    """
    v = variant % 3

    # -------------------- LOWERCASE --------------------
    if name == "a":
        bowl = _oval(118, 162, 95, 160, start_deg=52, sweep_deg=345, steps=13)
        flick_x = 242 + v * 8
        stem = [(210, 315, 0.92), (206, 155, 1.02), (208, 26, 0.96), (flick_x, 58 + v * 8, 0.72)]
        return [bowl, stem]

    if name == "b":
        if v == 1:
            # Slender single stem + compact round belly
            stem = [(58, ASC, 0.92), (52, 360, 1.0), (52, 40, 0.98), (78, 12, 0.92),
                    (175, 18, 0.96), (218, 155, 1.0), (178, 305, 0.94), (68, 275, 0.82)]
            return [stem]
        # Tall narrow cursive loop + round belly
        loop = [(55, 220, 0.82), (112, 540, 0.86), (92, ASC, 0.90), (54, 650, 0.98),
                (50, 260, 1.02), (55, 38, 0.98), (145, 8, 0.96), (218, 152, 1.0),
                (176, 308, 0.94), (72, 268, 0.80)]
        return [loop]

    if name == "c":
        return [[(205, 278 - v * 6, 0.82), (148, 326, 0.94), (58, 252, 1.0),
                 (46, 122, 1.02), (115, 8, 0.96), (218 + v * 8, 62 + v * 6, 0.76)]]

    if name in ("d", "dcroat"):
        bowl = _oval(118, 160, 94, 158, start_deg=55, sweep_deg=342, steps=13)
        if v == 2:
            # Slight upper narrow loop on d stem
            stem = [(208, 240, 0.84), (242, 580, 0.86), (216, ASC + 10, 0.90),
                    (204, 480, 1.0), (205, 28, 0.98), (248, 62, 0.74)]
        else:
            stem = [(210, ASC - v * 12, 0.92), (206, 360, 1.02), (206, 28, 0.98), (246, 58, 0.74)]
        strokes = [bowl, stem]
        if name == "dcroat":
            bar_y = 535 + (v - 1) * 14
            strokes.append([(118, bar_y - 8, 0.85), (212, bar_y, 0.96), (305, bar_y + 10, 0.82)])
        return strokes

    if name == "e":
        return [[(56, 152 + v * 6, 0.84), (188, 205, 0.92), (202, 288, 0.94),
                 (132, 328, 0.96), (54, 238, 1.02), (56, 82, 1.0),
                 (134, 6, 0.95), (222, 68 + v * 8, 0.76)]]

    if name == "f":
        stem = [(185, 650, 0.86), (132, ASC, 0.94), (98, 520, 1.0),
                (88, 120, 1.0), (76, DESC + 45, 0.94), (42, DESC + 75, 0.76)]
        bar = [(34, 322, 0.84), (172, 334 + v * 6, 0.92)]
        return [stem, bar]

    if name == "g":
        bowl = _oval(118, 166, 92, 156, start_deg=52, sweep_deg=345, steps=12)
        loop = [(208, 312, 0.94), (204, 40, 1.02), (196, DESC + 22, 0.98),
                (136, DESC - 10, 0.92), (82, DESC + 55, 0.86), (145, -25, 0.82), (228, 72, 0.72)]
        return [bowl, loop]

    if name == "h":
        if v == 1:
            stem = [(58, ASC, 0.94), (52, 340, 1.02), (50, 12, 0.98)]
        else:
            stem = [(52, 250, 0.80), (108, 560, 0.86), (86, ASC, 0.92),
                    (52, 620, 1.0), (50, 14, 0.98)]
        arch = [(54, 195, 0.86), (138, 326, 0.96), (204, 275, 1.0),
                (202, 28, 0.98), (242, 62, 0.74)]
        return [stem, arch]

    if name in ("i", "dotlessi"):
        stem = [(72, 322, 0.92), (68, 145, 1.0), (74, 20, 0.96), (124, 62, 0.74)]
        if name == "dotlessi":
            return [stem]
        dot = [(76, 462 + v * 8, 1.02), (88 + v * 5, 482 + v * 6, 0.85)]
        return [stem, dot]

    if name == "j":
        stem = [(108, 322, 0.94), (102, 20, 1.0), (88, DESC + 18, 0.96),
                (40, DESC + 8, 0.88), (28, -110, 0.76)]
        dot = [(110, 468, 1.02), (122, 488, 0.85)]
        return [stem, dot]

    if name == "k":
        stem = [(52, 250, 0.80), (105, 560, 0.86), (84, ASC, 0.92),
                (52, 610, 1.0), (50, 12, 0.98)]
        if v == 0:
            # Cursive looped k (very common in Vietnamese handwriting!)
            arm = [(56, 185, 0.84), (178, 330, 0.92), (206, 268, 0.94),
                   (108, 182, 0.96), (208, 22, 0.96), (242, 54, 0.74)]
        else:
            arm = [(198, 326, 0.90), (76, 180, 0.96), (206, 20, 0.96), (238, 52, 0.74)]
        return [stem, arm]

    if name == "l":
        return [[(50, 195, 0.80), (116, 530, 0.86), (96, ASC + 8, 0.92),
                 (54, 615, 1.0), (52, 42, 0.98), (92, 8, 0.94), (154, 68, 0.74)]]

    if name == "m":
        s1 = [(36, 285, 0.84), (52, 325, 0.94), (50, 12, 0.98)]
        s2 = [(54, 225, 0.86), (122, 326, 0.96), (168, 275, 1.0), (166, 14, 0.98)]
        s3 = [(170, 225, 0.86), (238, 326, 0.96), (286, 272, 1.0),
              (284, 24, 0.98), (324, 60, 0.74)]
        return [s1, s2, s3]

    if name == "n":
        s1 = [(38, 285, 0.84), (56, 326, 0.94), (52, 12, 0.98)]
        s2 = [(56, 218, 0.86), (138, 328, 0.96), (202, 274, 1.0),
              (200, 24, 0.98), (242, 62, 0.74)]
        return [s1, s2]

    if name == "o":
        bowl = _oval(124, 165, 96, 158, start_deg=72, sweep_deg=355, steps=14)
        flick = [(142, 316, 0.84), (218, 336 + v * 6, 0.74)]
        return [bowl, flick]

    if name == "p":
        stem = [(56, 332, 0.94), (52, 40, 1.02), (48, DESC, 0.96)]
        belly = [(56, 245, 0.86), (142, 328, 0.96), (212, 215, 1.0),
                 (178, 38, 0.96), (68, 22, 0.82)]
        return [stem, belly]

    if name == "q":
        bowl = _oval(118, 168, 92, 156, start_deg=52, sweep_deg=345, steps=12)
        stem = [(208, 322, 0.94), (202, 20, 1.02), (198, DESC, 0.96), (246, DESC + 58, 0.76)]
        return [bowl, stem]

    if name == "r":
        if v == 0:
            # Classic Vietnamese cursive cusp-shoulder r
            return [[(34, 95, 0.80), (74, 334, 0.92), (105, 312, 0.90),
                     (168, 326, 0.94), (166, 32, 0.98), (208, 64, 0.74)]]
        stem = [(54, 325, 0.94), (52, 12, 0.98)]
        arm = [(56, 215, 0.86), (122, 328, 0.96), (182, 305, 0.86)]
        return [stem, arm]

    if name == "s":
        if v in (0, 2):
            # Authentic Vietnamese cursive 's' (rising entry diagonal + peak + belly)
            return [[(30, 52, 0.78), (118, 342, 0.92), (138, 295, 0.94),
                     (198, 152, 1.0), (148, 12, 0.98), (58, 36, 0.88), (94, 92, 0.74)]]
        # Print-cursive hybrid 's'
        return [[(186, 286, 0.84), (118, 330, 0.94), (54, 265, 0.98),
                 (188, 118, 1.0), (124, 8, 0.98), (46, 54, 0.82)]]

    if name == "t":
        stem = [(88, T_TOP - v * 14, 0.92), (82, 280, 1.02), (84, 34, 0.98),
                (118, 10, 0.92), (176, 64, 0.74)]
        bar = [(28, 385 + (v - 1) * 12, 0.84), (178, 402 + v * 8, 0.90)]
        return [stem, bar]

    if name == "u":
        cup = [(52, 322, 0.92), (48, 82, 1.0), (108, 10, 0.96), (196, 118, 0.92)]
        stem = [(200, 324, 0.94), (196, 24, 0.98), (238, 62, 0.74)]
        return [cup, stem]

    if name == "v":
        return [[(42, 320, 0.90), (108, 16, 1.02), (142, 28, 0.96),
                 (205, 322, 0.92), (172, 308, 0.76)]]

    if name == "w":
        return [[(38, 320, 0.90), (86, 16, 1.0), (156, 268, 0.94),
                 (224, 16, 1.0), (292, 324, 0.90), (264, 312, 0.76)]]

    if name == "x":
        if v == 0:
            # Opposing curved C-strokes (handwritten algebraic/cursive x)
            s1 = [(42, 298, 0.84), (108, 245, 0.98), (112, 95, 0.98), (44, 24, 0.84)]
            s2 = [(206, 304, 0.84), (124, 238, 0.98), (122, 95, 0.98), (208, 28, 0.82)]
            return [s1, s2]
        return [
            [(46, 318, 0.90), (202, 14, 0.98)],
            [(198, 320, 0.88), (44, 16, 0.96)],
        ]

    if name == "y":
        cup = [(48, 322, 0.92), (46, 82, 1.0), (108, 14, 0.96), (198, 128, 0.90)]
        loop = [(202, 324, 0.94), (196, 25, 1.02), (186, DESC + 15, 0.96),
                (122, DESC - 12, 0.90), (76, DESC + 60, 0.84), (218, 55, 0.72)]
        return [cup, loop]

    if name == "z":
        s1 = [(48, 316, 0.88), (198, 322, 0.94), (52, 18, 1.0), (208, 24, 0.90)]
        if v == 1:
            return [s1, [(68, 168, 0.84), (176, 174, 0.86)]]
        return [s1]

    # -------------------- UPPERCASE --------------------
    if name == "A":
        legs = [(36, 10, 0.90), (168, CAP, 0.98), (282, 8, 1.0)]
        bar = [(72, 258 + v * 10, 0.86), (258, 274 + v * 8, 0.90)]
        return [legs, bar]

    if name == "B":
        stem = [(66, CAP - 10, 0.94), (60, 12, 1.0)]
        lobes = [(52, CAP - 28, 0.86), (212, CAP + 6, 0.94), (242, 515, 0.98),
                 (102, 368, 0.94), (258, 215, 1.0), (208, 14, 0.98), (56, 24, 0.86)]
        return [stem, lobes]

    if name == "C":
        return [[(282, CAP - 65, 0.84), (198, CAP + 8, 0.94), (72, 510, 1.0),
                 (56, 185, 1.02), (156, 8, 0.98), (295, 86, 0.78)]]

    if name in ("D", "Eth"):
        stem = [(72, CAP - 8, 0.94), (66, 12, 1.0)]
        arc = [(44, CAP - 28, 0.86), (196, CAP + 8, 0.94), (288, 370, 1.02),
               (212, 22, 0.98), (48, 18, 0.88)]
        strokes = [stem, arc]
        if name == "Eth":  # Uppercase Đ
            strokes.append([(18, 358 + v * 10, 0.88), (186, 368 + v * 8, 0.96)])
        return strokes

    if name == "E":
        if v == 1:
            # Cursive double-loop E
            return [[(248, CAP - 35, 0.86), (132, CAP + 8, 0.94), (68, 520, 0.98),
                     (185, 378, 0.92), (92, 368, 0.92), (56, 165, 1.0),
                     (148, 10, 0.96), (268, 72, 0.78)]]
        spine = [(252, CAP - 8, 0.90), (74, CAP, 0.96), (64, 18, 1.0), (262, 22, 0.90)]
        mid = [(70, 358, 0.88), (222, 368, 0.90)]
        return [spine, mid]

    if name == "F":
        spine = [(254, CAP - 6, 0.90), (78, CAP, 0.96), (66, 12, 1.0)]
        mid = [(70, 355, 0.88), (224, 366, 0.90)]
        return [spine, mid]

    if name == "G":
        arc = [(276, CAP - 60, 0.84), (188, CAP + 8, 0.94), (66, 495, 1.0),
               (58, 168, 1.02), (165, 10, 0.98), (275, 145, 0.96), (272, 295, 0.94)]
        bar = [(182, 288, 0.86), (298, 296, 0.90)]
        return [arc, bar]

    if name == "H":
        s1 = [(66, CAP, 0.94), (58, 12, 1.0)]
        s2 = [(256, CAP + 6, 0.94), (248, 10, 1.0)]
        bar = [(48, 356 + v * 8, 0.86), (268, 372 + v * 8, 0.90)]
        return [s1, s2, bar]

    if name == "I":
        stem = [(132, CAP - 6, 0.94), (124, 14, 1.0)]
        top = [(74, CAP - 10, 0.86), (192, CAP, 0.88)]
        bot = [(68, 14, 0.86), (188, 20, 0.88)]
        return [stem, top, bot]

    if name == "J":
        stem = [(198, CAP - 6, 0.94), (190, 110, 1.0), (132, 8, 0.96), (48, 86, 0.82)]
        top = [(122, CAP - 8, 0.86), (258, CAP + 4, 0.88)]
        return [stem, top]

    if name == "K":
        s1 = [(66, CAP, 0.94), (58, 12, 1.0)]
        s2 = [(266, CAP - 12, 0.90), (68, 338, 0.96), (272, 14, 0.98)]
        return [s1, s2]

    if name == "L":
        return [[(76, CAP, 0.94), (62, 28, 1.0), (92, 12, 0.96), (258, 26, 0.86)]]

    if name == "M":
        return [[(52, 12, 0.92), (68, CAP, 0.96), (184, 145, 0.98),
                 (302, CAP + 6, 0.96), (312, 10, 1.0)]]

    if name == "N":
        return [[(56, 12, 0.92), (66, CAP, 0.96), (264, 14, 1.0), (274, CAP + 8, 0.92)]]

    if name == "O":
        return [_oval(168, 346, 116, 336, start_deg=76, sweep_deg=356, steps=16)]

    if name == "P":
        stem = [(68, CAP - 8, 0.94), (60, 10, 1.0)]
        lobe = [(52, CAP - 25, 0.86), (218, CAP + 8, 0.94), (258, 495, 1.0),
                (198, 338, 0.96), (64, 332, 0.84)]
        return [stem, lobe]

    if name == "Q":
        ov = _oval(168, 348, 116, 336, start_deg=76, sweep_deg=356, steps=16)
        tail = [(175, 125, 0.88), (298, -28, 0.94), (332, -8, 0.78)]
        return [ov, tail]

    if name == "R":
        stem = [(68, CAP - 8, 0.94), (60, 10, 1.0)]
        lobe = [(52, CAP - 25, 0.86), (216, CAP + 8, 0.94), (254, 502, 0.98),
                (188, 352, 0.96), (68, 348, 0.90), (274, 12, 0.98)]
        return [stem, lobe]

    if name == "S":
        return [[(254, CAP - 62, 0.84), (168, CAP + 10, 0.94), (66, 545, 0.98),
                 (112, 395, 0.96), (258, 225, 1.0), (192, 10, 0.98), (54, 72, 0.82)]]

    if name == "T":
        stem = [(158, CAP - 10, 0.94), (148, 12, 1.0)]
        bar = [(34, CAP - 16 + v * 6, 0.86), (286, CAP + 6, 0.90)]
        return [stem, bar]

    if name == "U":
        return [[(62, CAP, 0.92), (58, 152, 1.0), (156, 10, 0.98),
                 (258, 162, 0.94), (264, CAP + 6, 0.94), (262, 14, 0.96)]]

    if name == "V":
        return [[(46, CAP, 0.92), (158, 12, 1.02), (276, CAP + 8, 0.90)]]

    if name == "W":
        return [[(38, CAP, 0.92), (108, 12, 1.0), (192, 465, 0.94),
                 (276, 12, 1.0), (352, CAP + 8, 0.90)]]

    if name == "X":
        return [
            [(52, CAP, 0.92), (268, 12, 1.0)],
            [(264, CAP + 4, 0.90), (48, 14, 0.98)],
        ]

    if name == "Y":
        cup = [(52, CAP, 0.92), (156, 338, 0.98)]
        stem = [(268, CAP + 6, 0.92), (156, 338, 1.0), (148, 10, 1.0)]
        return [cup, stem]

    if name == "Z":
        z = [(54, CAP - 8, 0.88), (268, CAP + 2, 0.94), (56, 16, 1.0), (276, 22, 0.90)]
        bar = [(92, 345, 0.84), (228, 354, 0.88)]
        return [z, bar]

    # -------------------- DIGITS 0-9 --------------------
    if name == "zero":
        return [_oval(134, DIG * 0.5, 96, DIG * 0.49, start_deg=76, sweep_deg=356, steps=15)]

    if name == "one":
        if v == 2:
            # With base serif like '1. Chỉ sử dụng' in page 1
            s1 = [(68, DIG - 115, 0.86), (142, DIG, 0.96), (136, 16, 1.0)]
            s2 = [(72, 14, 0.88), (206, 18, 0.88)]
            return [s1, s2]
        return [[(76, DIG - 95, 0.84), (138, DIG, 0.96), (132, 12, 1.0)]]

    if name == "two":
        return [[(56, DIG - 120, 0.86), (142, DIG + 6, 0.94), (222, DIG - 95, 0.98),
                 (168, 225, 0.96), (52, 18, 1.0), (238, 24, 0.90)]]

    if name == "three":
        return [[(62, DIG - 75, 0.84), (152, DIG + 6, 0.94), (214, DIG - 95, 0.98),
                 (116, 288, 0.94), (228, 148, 1.0), (148, 8, 0.98), (48, 58, 0.82)]]

    if name == "four":
        s1 = [(186, DIG - 20, 0.90), (44, 158, 0.98), (246, 166, 0.92)]
        s2 = [(188, DIG, 0.94), (182, 8, 1.0)]
        return [s1, s2]

    if name == "five":
        body = [(74, DIG - 12, 0.92), (64, 305, 0.96), (178, 312, 0.96),
                (224, 165, 1.0), (146, 10, 0.98), (48, 55, 0.82)]
        cap = [(72, DIG - 10, 0.88), (228, DIG + 4, 0.88)]
        return [body, cap]

    if name == "six":
        return [[(208, DIG - 25, 0.86), (112, 390, 0.96), (54, 168, 1.02),
                 (136, 10, 0.98), (218, 138, 0.98), (142, 258, 0.94), (62, 195, 0.84)]]

    if name == "seven":
        # Vietnamese crossed 7 ('7h00' in page 1)
        s1 = [(48, DIG - 12, 0.88), (228, DIG, 0.96), (104, 10, 1.0)]
        bar = [(76, 265 + v * 8, 0.86), (212, 275 + v * 8, 0.88)]
        return [s1, bar]

    if name == "eight":
        return [[(152, DIG, 0.92), (72, DIG - 95, 0.96), (142, 275, 0.98),
                 (218, 132, 1.0), (136, 8, 0.98), (56, 128, 0.98),
                 (142, 275, 0.96), (212, DIG - 90, 0.94), (152, DIG, 0.88)]]

    if name == "nine":
        bowl = _oval(134, DIG - 142, 84, 136, start_deg=48, sweep_deg=345, steps=12)
        tail = [(216, DIG - 115, 0.94), (198, 135, 1.0), (112, 6, 0.94), (58, 42, 0.80)]
        return [bowl, tail]

    # -------------------- VIETNAMESE STANDALONE MARKS --------------------
    # Designed around origin (0, 0) so smart stacking places them cleanly at anchor (ax, ay)
    if name == "mark_acute":
        return [[(-24, -10, 0.96), (52 + v * 5, 86 + v * 4, 0.78)]]

    if name == "mark_grave":
        return [[(-36, 86 + v * 4, 0.82), (38 + v * 4, -8, 0.94)]]

    if name == "mark_hook":
        return [[(-18, 82, 0.82), (32, 98, 0.92), (38, 42, 0.96), (-4, 2, 0.88)]]

    if name == "mark_tilde":
        return [[(-62, 18, 0.82), (-18, 56, 0.94), (24, 12, 0.94), (68, 54, 0.80)]]

    if name == "mark_dotbelow":
        return [[(-6, -12, 1.06), (8, 6, 0.92)]]

    if name == "mark_circumflex":
        return [[(-68, -4, 0.84), (2, 82 + v * 4, 0.96), (70, -6, 0.84)]]

    if name == "mark_breve":
        return [[(-66, 68, 0.84), (-2, 4, 0.98), (68, 72, 0.84)]]

    if name == "mark_horn":
        # Sweeping Vietnamese horn attached to upper-right rim of o/u
        return [[(18, 62, 0.82), (48, 35, 0.94), (32, -26, 0.96), (-8, -48, 0.86)]]

    # -------------------- PUNCTUATION & SYMBOLS --------------------
    if name == "period":
        return [[(36, 16, 1.08), (50, 32, 0.92)]]

    if name == "comma":
        return [[(48, 44, 1.02), (46, -8, 0.94), (22, -62, 0.78)]]

    if name == "colon":
        return [[(42, 265, 1.04), (54, 280, 0.90)], [(38, 22, 1.04), (50, 36, 0.90)]]

    if name == "semicolon":
        return [[(46, 265, 1.04), (58, 280, 0.90)], [(48, 44, 1.0), (44, -8, 0.92), (20, -62, 0.78)]]

    if name == "exclam":
        return [[(62, CAP - 15, 0.96), (56, 148, 0.92)], [(52, 18, 1.08), (64, 34, 0.92)]]

    if name == "question":
        arc = [(38, CAP - 105, 0.84), (128, CAP + 6, 0.94), (196, CAP - 95, 0.98),
               (108, 265, 0.96), (98, 152, 0.90)]
        dot = [(92, 18, 1.08), (104, 34, 0.92)]
        return [arc, dot]

    if name in ("hyphen", "endash"):
        w = 158 if name == "hyphen" else 235
        return [[(32, 215, 0.88), (32 + w, 224 + v * 5, 0.88)]]

    if name == "emdash":
        return [[(28, 218, 0.88), (365, 228, 0.88)]]

    if name == "underscore":
        return [[(16, -24, 0.88), (268, -20, 0.88)]]

    if name == "parenleft":
        return [[(148, CAP + 25, 0.84), (54, 315, 1.0), (128, -95, 0.84)]]

    if name == "parenright":
        return [[(44, CAP + 25, 0.84), (138, 315, 1.0), (58, -95, 0.84)]]

    if name == "bracketleft":
        return [[(152, CAP + 20, 0.88), (64, CAP + 18, 0.94), (56, -85, 0.94), (146, -85, 0.88)]]

    if name == "bracketright":
        return [[(42, CAP + 20, 0.88), (132, CAP + 18, 0.94), (124, -85, 0.94), (36, -85, 0.88)]]

    if name == "braceleft":
        return [[(156, CAP + 20, 0.86), (92, 520, 0.94), (92, 340, 0.94),
                 (42, 285, 0.96), (88, 225, 0.94), (86, 40, 0.94), (148, -85, 0.86)]]

    if name == "braceright":
        return [[(42, CAP + 20, 0.86), (106, 520, 0.94), (106, 340, 0.94),
                 (156, 285, 0.96), (108, 225, 0.94), (106, 40, 0.94), (44, -85, 0.86)]]

    if name == "slash":
        return [[(226, CAP + 30, 0.88), (34, -75, 0.96)]]

    if name == "backslash":
        return [[(38, CAP + 30, 0.88), (224, -75, 0.96)]]

    if name == "bar":
        return [[(72, CAP + 40, 0.92), (66, -95, 0.94)]]

    if name in ("quotesingle", "quoteright", "quoteleft"):
        return [[(52, CAP - 5, 0.98), (36, CAP - 115, 0.80)]]

    if name in ("quotedbl", "quotedblleft", "quotedblright"):
        return [
            [(44, CAP - 5, 0.98), (28, CAP - 115, 0.80)],
            [(114, CAP - 2, 0.98), (98, CAP - 112, 0.80)],
        ]

    if name == "plus":
        return [[(132, 385, 0.90), (128, 95, 0.92)], [(32, 238, 0.88), (232, 246, 0.88)]]

    if name == "equal":
        return [[(34, 288, 0.88), (228, 296, 0.88)], [(32, 168, 0.88), (226, 176, 0.88)]]

    if name == "less":
        return [[(212, 382, 0.88), (44, 232, 0.96), (208, 88, 0.88)]]

    if name == "greater":
        return [[(42, 382, 0.88), (210, 232, 0.96), (46, 88, 0.88)]]

    if name == "asterisk":
        return [
            [(98, 520, 0.88), (96, 330, 0.88)],
            [(32, 472, 0.86), (164, 378, 0.86)],
            [(164, 472, 0.86), (32, 378, 0.86)],
        ]

    if name == "percent":
        c1 = _oval(72, 455, 42, 58, steps=10)
        sl = [(228, DIG + 10, 0.88), (46, 8, 0.94)]
        c2 = _oval(206, 95, 42, 58, steps=10)
        return [c1, sl, c2]

    if name == "numbersign":
        return [
            [(88, DIG, 0.88), (68, 18, 0.90)],
            [(192, DIG + 4, 0.88), (172, 20, 0.90)],
            [(28, 355, 0.86), (242, 368, 0.86)],
            [(22, 185, 0.86), (236, 198, 0.86)],
        ]

    if name == "dollar":
        s = get_base_strokes("S", v)[0]
        bar = [(158, CAP + 48, 0.88), (146, -45, 0.90)]
        return [s, bar]

    if name == "ampersand":
        return [[(238, 225, 0.86), (92, 52, 0.98), (52, 165, 0.98),
                 (186, 445, 0.94), (145, DIG + 15, 0.94), (88, 435, 0.96),
                 (248, 12, 0.94)]]

    if name == "at":
        inner = _oval(168, 235, 62, 85, steps=11)
        outer = [(228, 305, 0.90), (226, 145, 0.96), (288, 165, 0.94),
                 (298, 355, 0.94), (172, 465, 0.96), (44, 245, 1.0),
                 (142, 22, 0.96), (268, 52, 0.84)]
        return [inner, outer]

    if name == "asciicircum":
        return [[(38, 375, 0.86), (126, 525, 0.96), (214, 372, 0.86)]]

    if name == "asciitilde":
        return [[(34, 242, 0.84), (96, 298, 0.94), (168, 212, 0.94), (232, 275, 0.84)]]

    if name == "grave":
        return [[(48, CAP - 5, 0.86), (108, CAP - 95, 0.92)]]

    if name == "ellipsis":
        return [
            [(34, 16, 1.06), (46, 30, 0.90)],
            [(134, 18, 1.06), (146, 32, 0.90)],
            [(234, 20, 1.06), (246, 34, 0.90)],
        ]

    if name == "bullet":
        return [_oval(82, 255, 26, 28, steps=10)]

    if name == "degree":
        return [_oval(76, CAP - 65, 36, 40, steps=10)]

    if name == "dong":  # ₫
        st = get_base_strokes("dcroat", v)
        st.append([(48, -42, 0.86), (242, -36, 0.86)])
        return st

    # Fallback rectangle for .notdef
    return [[(40, 0, 0.9), (40, 600, 0.9), (320, 600, 0.9), (320, 0, 0.9), (40, 0, 0.9)]]


# ==============================================================================
# UNICODE MAPPINGS (ASCII + Punctuation + Full 134 Vietnamese Precomposed Chars)
# ==============================================================================

BASE_ASCII_MAP = {
    0x0021: "exclam",
    0x0022: "quotedbl",
    0x0023: "numbersign",
    0x0024: "dollar",
    0x0025: "percent",
    0x0026: "ampersand",
    0x0027: "quotesingle",
    0x0028: "parenleft",
    0x0029: "parenright",
    0x002A: "asterisk",
    0x002B: "plus",
    0x002C: "comma",
    0x002D: "hyphen",
    0x002E: "period",
    0x002F: "slash",
    0x0030: "zero",
    0x0031: "one",
    0x0032: "two",
    0x0033: "three",
    0x0034: "four",
    0x0035: "five",
    0x0036: "six",
    0x0037: "seven",
    0x0038: "eight",
    0x0039: "nine",
    0x003A: "colon",
    0x003B: "semicolon",
    0x003C: "less",
    0x003D: "equal",
    0x003E: "greater",
    0x003F: "question",
    0x0040: "at",
    **{0x0041 + i: chr(0x0041 + i) for i in range(26)},
    0x005B: "bracketleft",
    0x005C: "backslash",
    0x005D: "bracketright",
    0x005E: "asciicircum",
    0x005F: "underscore",
    0x0060: "grave",
    **{0x0061 + i: chr(0x0061 + i) for i in range(26)},
    0x007B: "braceleft",
    0x007C: "bar",
    0x007D: "braceright",
    0x007E: "asciitilde",
    # Extra Vietnamese & typographic symbols
    0x0110: "Eth",           # Đ
    0x0111: "dcroat",        # đ
    0x00B0: "degree",        # °
    0x2013: "endash",        # –
    0x2014: "emdash",        # —
    0x2018: "quoteleft",     # ‘
    0x2019: "quoteright",    # ’
    0x201C: "quotedblleft",  # “
    0x201D: "quotedblright", # ”
    0x2022: "bullet",        # •
    0x2026: "ellipsis",      # …
    0x20AB: "dong",          # ₫
}

# Complete Vietnamese vowel + diacritic recipes:
# codepoint -> (base_glyph_name, vowel_mod_or_None, tone_or_None)
# vowel_mod in {None, 'breve', 'circumflex', 'horn'}
# tone in {None, 'acute', 'grave', 'hook', 'tilde', 'dotbelow'}
VIETNAMESE_COMPOSED_SPEC = {
    # A / a
    0x00C1: ("A", None, "acute"),
    0x00C0: ("A", None, "grave"),
    0x1EA2: ("A", None, "hook"),
    0x00C3: ("A", None, "tilde"),
    0x1EA0: ("A", None, "dotbelow"),
    0x00E1: ("a", None, "acute"),
    0x00E0: ("a", None, "grave"),
    0x1EA3: ("a", None, "hook"),
    0x00E3: ("a", None, "tilde"),
    0x1EA1: ("a", None, "dotbelow"),
    # Ă / ă
    0x0102: ("A", "breve", None),
    0x1EAE: ("A", "breve", "acute"),
    0x1EB0: ("A", "breve", "grave"),
    0x1EB2: ("A", "breve", "hook"),
    0x1EB4: ("A", "breve", "tilde"),
    0x1EB6: ("A", "breve", "dotbelow"),
    0x0103: ("a", "breve", None),
    0x1EAF: ("a", "breve", "acute"),
    0x1EB1: ("a", "breve", "grave"),
    0x1EB3: ("a", "breve", "hook"),
    0x1EB5: ("a", "breve", "tilde"),
    0x1EB7: ("a", "breve", "dotbelow"),
    # Â / â
    0x00C2: ("A", "circumflex", None),
    0x1EA4: ("A", "circumflex", "acute"),
    0x1EA6: ("A", "circumflex", "grave"),
    0x1EA8: ("A", "circumflex", "hook"),
    0x1EAA: ("A", "circumflex", "tilde"),
    0x1EAC: ("A", "circumflex", "dotbelow"),
    0x00E2: ("a", "circumflex", None),
    0x1EA5: ("a", "circumflex", "acute"),
    0x1EA7: ("a", "circumflex", "grave"),
    0x1EA9: ("a", "circumflex", "hook"),
    0x1EAB: ("a", "circumflex", "tilde"),
    0x1EAD: ("a", "circumflex", "dotbelow"),
    # E / e
    0x00C9: ("E", None, "acute"),
    0x00C8: ("E", None, "grave"),
    0x1EBA: ("E", None, "hook"),
    0x1EBC: ("E", None, "tilde"),
    0x1EB8: ("E", None, "dotbelow"),
    0x00E9: ("e", None, "acute"),
    0x00E8: ("e", None, "grave"),
    0x1EBB: ("e", None, "hook"),
    0x1EBD: ("e", None, "tilde"),
    0x1EB9: ("e", None, "dotbelow"),
    # Ê / ê
    0x00CA: ("E", "circumflex", None),
    0x1EBE: ("E", "circumflex", "acute"),
    0x1EC0: ("E", "circumflex", "grave"),
    0x1EC2: ("E", "circumflex", "hook"),
    0x1EC4: ("E", "circumflex", "tilde"),
    0x1EC6: ("E", "circumflex", "dotbelow"),
    0x00EA: ("e", "circumflex", None),
    0x1EBF: ("e", "circumflex", "acute"),
    0x1EC1: ("e", "circumflex", "grave"),
    0x1EC3: ("e", "circumflex", "hook"),
    0x1EC5: ("e", "circumflex", "tilde"),
    0x1EC7: ("e", "circumflex", "dotbelow"),
    # I / i (top tones use dotlessi; dotbelow keeps dotted 'i'!)
    0x00CD: ("I", None, "acute"),
    0x00CC: ("I", None, "grave"),
    0x1EC8: ("I", None, "hook"),
    0x0128: ("I", None, "tilde"),
    0x1ECA: ("I", None, "dotbelow"),
    0x00ED: ("dotlessi", None, "acute"),
    0x00EC: ("dotlessi", None, "grave"),
    0x1EC9: ("dotlessi", None, "hook"),
    0x0129: ("dotlessi", None, "tilde"),
    0x1ECB: ("i", None, "dotbelow"),
    # O / o
    0x00D3: ("O", None, "acute"),
    0x00D2: ("O", None, "grave"),
    0x1ECE: ("O", None, "hook"),
    0x00D5: ("O", None, "tilde"),
    0x1ECC: ("O", None, "dotbelow"),
    0x00F3: ("o", None, "acute"),
    0x00F2: ("o", None, "grave"),
    0x1ECF: ("o", None, "hook"),
    0x00F5: ("o", None, "tilde"),
    0x1ECD: ("o", None, "dotbelow"),
    # Ô / ô
    0x00D4: ("O", "circumflex", None),
    0x1ED0: ("O", "circumflex", "acute"),
    0x1ED2: ("O", "circumflex", "grave"),
    0x1ED4: ("O", "circumflex", "hook"),
    0x1ED6: ("O", "circumflex", "tilde"),
    0x1ED8: ("O", "circumflex", "dotbelow"),
    0x00F4: ("o", "circumflex", None),
    0x1ED1: ("o", "circumflex", "acute"),
    0x1ED3: ("o", "circumflex", "grave"),
    0x1ED5: ("o", "circumflex", "hook"),
    0x1ED7: ("o", "circumflex", "tilde"),
    0x1ED9: ("o", "circumflex", "dotbelow"),
    # Ơ / ơ
    0x01A0: ("O", "horn", None),
    0x1EDA: ("O", "horn", "acute"),
    0x1EDC: ("O", "horn", "grave"),
    0x1EDE: ("O", "horn", "hook"),
    0x1EE0: ("O", "horn", "tilde"),
    0x1EE2: ("O", "horn", "dotbelow"),
    0x01A1: ("o", "horn", None),
    0x1EDB: ("o", "horn", "acute"),
    0x1EDD: ("o", "horn", "grave"),
    0x1EDF: ("o", "horn", "hook"),
    0x1EE1: ("o", "horn", "tilde"),
    0x1EE3: ("o", "horn", "dotbelow"),
    # U / u
    0x00DA: ("U", None, "acute"),
    0x00D9: ("U", None, "grave"),
    0x1EE6: ("U", None, "hook"),
    0x0168: ("U", None, "tilde"),
    0x1EE4: ("U", None, "dotbelow"),
    0x00FA: ("u", None, "acute"),
    0x00F9: ("u", None, "grave"),
    0x1EE7: ("u", None, "hook"),
    0x0169: ("u", None, "tilde"),
    0x1EE5: ("u", None, "dotbelow"),
    # Ư / ư
    0x01AF: ("U", "horn", None),
    0x1EE8: ("U", "horn", "acute"),
    0x1EEA: ("U", "horn", "grave"),
    0x1EEC: ("U", "horn", "hook"),
    0x1EEE: ("U", "horn", "tilde"),
    0x1EF0: ("U", "horn", "dotbelow"),
    0x01B0: ("u", "horn", None),
    0x1EE9: ("u", "horn", "acute"),
    0x1EEB: ("u", "horn", "grave"),
    0x1EED: ("u", "horn", "hook"),
    0x1EEF: ("u", "horn", "tilde"),
    0x1EF1: ("u", "horn", "dotbelow"),
    # Y / y
    0x00DD: ("Y", None, "acute"),
    0x1EF2: ("Y", None, "grave"),
    0x1EF6: ("Y", None, "hook"),
    0x1EF8: ("Y", None, "tilde"),
    0x1EF4: ("Y", None, "dotbelow"),
    0x00FD: ("y", None, "acute"),
    0x1EF3: ("y", None, "grave"),
    0x1EF7: ("y", None, "hook"),
    0x1EF9: ("y", None, "tilde"),
    0x1EF5: ("y", None, "dotbelow"),
}
