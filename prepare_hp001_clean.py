"""
Stage 1A: Strip 4-hàng-1-ô-ly grid line contours from HP001.ttf -> work/ref_fonts/HP001_clean.ttf
and inspect its complete glyph & Vietnamese diacritic inventory.
"""

import array
import os
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates
from PIL import Image, ImageDraw, ImageFont

PROJ = r"C:\Users\P16\.gemini\antigravity\scratch\vietnamese-handwriting-font"
GRID_YS = [0, 825, -825, 1648, -1648, 2472, -2472]


def main():
    src = os.path.join(PROJ, "work", "ref_fonts", "HP001.ttf")
    dst = os.path.join(PROJ, "work", "ref_fonts", "HP001_clean.ttf")
    f = TTFont(src)
    glyf = f["glyf"]

    # First decompose any composite glyphs or strip grid contours from simple glyphs
    for gname in f.getGlyphOrder():
        g = glyf[gname]
        if g.isComposite() or g.numberOfContours <= 0:
            continue
        new_coords = []
        new_flags = []
        new_ends = []
        start = 0
        for end in g.endPtsOfContours:
            pts = list(g.coordinates[start : end + 1])
            flgs = list(g.flags[start : end + 1])
            start = end + 1
            ys = [p[1] for p in pts]
            h = max(ys) - min(ys)
            ym = 0.5 * (max(ys) + min(ys))
            if len(pts) <= 6 and h <= 40 and any(abs(ym - gy) <= 36 for gy in GRID_YS):
                continue
            new_coords.extend(pts)
            new_flags.extend(flgs)
            new_ends.append(len(new_coords) - 1)
        if len(new_ends) == 0:
            glyf[gname] = TTGlyphPen(None).glyph()
        else:
            g.coordinates = GlyphCoordinates(new_coords)
            g.flags = array.array("B", new_flags)
            g.endPtsOfContours = new_ends
            g.numberOfContours = len(new_ends)
            g.recalcBounds(glyf)

    f.save(dst)

    im = Image.new("RGB", (1380, 560), (250, 250, 248))
    dr = ImageDraw.Draw(im)
    fnt = ImageFont.truetype(dst, 42)
    lines = [
        "a b c d đ e g h i k l m n o p q r s t u v x y   |   0 1 2 3 4 5 6 7 8 9",
        "f j w z   |   A B C D Đ E F G H I J K L M N O P Q R S T U V W X Y Z",
        "ă â ê ô ơ ư   á à ả ã ạ   ấ ầ ẩ ẫ ậ   ắ ằ ẳ ẵ ặ   ế ề ể ễ ệ",
        "ố ồ ổ ỗ ộ   ớ ờ ở ỡ ợ   ứ ừ ử ữ ự   í ì ỉ ĩ ị   ý ỳ ỷ ỹ ỵ   , . : ; - / ( ) ! ?",
        "Nghị quyết số 24-NQ/TW của Bộ Chính trị là sự kế thừa, phát triển tư tưởng",
        "Hồ Chí Minh và các quy định của Đảng về trách nhiệm nêu gương của cán bộ.",
    ]
    for idx, ln in enumerate(lines):
        dr.text((24, 18 + idx * 86), ln, font=fnt, fill=(25, 50, 125))

    out_png = os.path.join(PROJ, "work", "ref_fonts", "hp001_clean_check.png")
    im.save(out_png)
    print("Saved:", dst, "and", out_png)


if __name__ == "__main__":
    main()
