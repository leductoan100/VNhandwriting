"""
Local Desktop Web Server (v2) for "Phần Mềm Soạn Thảo Chữ Viết Tay Cá Nhân & Xưởng Font 5 Biến Thể".
Provides:
- Static serving of UI (`ui/index.html`), Live Vector Atlas (`fonts/glyph_atlas.json`),
  canonical/reference handwriting pages, and compiled `.ttf` fonts (`fonts/*.ttf`)
- `/api/status` : Provenance & custom glyph status across all 5 variants (`v0..v4`)
- `/api/preview_crop` : Live non-destructive line removal & ink extraction preview
- `/api/save_custom_glyph` : Save user's cropped/drawn handwriting into `custom_glyphs/` (slots 0..4 or all 5)
  and recompile `.ttf` fonts + `glyph_atlas.json`
- `/api/rebuild_fonts` : Force recompile `Dep` / `TrungBinh` / `Xau` `.ttf` files & `glyph_atlas.json`
"""

import base64
import io
import json
import mimetypes
import os
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np

from font_compiler import NUM_VARIANTS, compile_all_three_fonts, default_height_and_baseline

PROJ = os.path.dirname(os.path.abspath(__file__))
PORT = 8765


def render_pdf_bytes_to_pages(pdf_bytes: bytes, scale: float = 2.4):
    """Render every page of an uploaded PDF into high-DPI PNG data URLs using pypdfium2."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    pages_out = []
    try:
        n_pages = len(doc)
        for idx in range(n_pages):
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG", optimize=True)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                pages_out.append({
                    "page_index": idx,
                    "width": pil_img.width,
                    "height": pil_img.height,
                    "data_url": f"data:image/png;base64,{b64}",
                })
            finally:
                page.close()
    finally:
        doc.close()
    return pages_out


def decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw_bytes = base64.b64decode(data_url)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_gray_to_data_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def extract_clean_ink_from_bgr(bgr: np.ndarray, remove_lines: bool = True, thresh_bias: int = 13):
    """
    Return tightly-cropped `(clean_bw, clean_gray)` at native resolution:
    - `clean_bw`: uint8 (255 = ink, 0 = bg)
    - `clean_gray`: uint8 paper-polarity optical density (0 = darkest ink, 255 = white bg)
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr.copy()
    k = max(15, (max(gray.shape[:2]) // 2) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    norm = cv2.divide(gray, bg, scale=255)

    win = max(15, (min(gray.shape[:2]) // 2) | 1)
    if win < 21:
        _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bw = cv2.adaptiveThreshold(
            norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, win, int(thresh_bias)
        )

    if remove_lines and bw.shape[1] >= 16:
        # Non-destructive line removal: protect pixels with vertical stroke continuity both above OR below
        hlen = max(12, int(bw.shape[1] * 0.72))
        hkern = cv2.getStructuringElement(cv2.MORPH_RECT, (hlen, 1))
        ruled = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hkern)
        vkern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        strong = cv2.dilate(cv2.erode(bw, vkern), vkern)
        erased = cv2.subtract(ruled, strong)
        bw = cv2.subtract(bw, erased)
        norm = np.where(erased > 0, 255, norm).astype(np.uint8)

    nl, lbl, st, _ = cv2.connectedComponentsWithStats(bw)
    clean = np.zeros_like(bw)
    for i in range(1, nl):
        if st[i, cv2.CC_STAT_AREA] >= 5:
            clean[lbl == i] = 255

    ys, xs = np.where(clean > 0)
    if len(xs) == 0:
        return clean, np.full_like(clean, 255)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    cbw = clean[y0:y1, x0:x1]
    cgr = np.where(cbw > 0, norm[y0:y1, x0:x1], 255).astype(np.uint8)
    return cbw, cgr


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/project_state":
            state_path = os.path.join(PROJ, "work", "saved_project_state.json")
            if os.path.exists(state_path):
                try:
                    with open(state_path, "r", encoding="utf-8") as f:
                        st = json.load(f)
                    self._send_json({"ok": True, "exists": True, "state": st})
                except Exception as e:
                    self._send_json({"ok": False, "error": str(e)}, 500)
            else:
                self._send_json({"ok": True, "exists": False, "state": None})
            return

        if route == "/api/status":
            prov_file = os.path.join(PROJ, "fonts", "glyph_provenance.json")
            prov = {}
            if os.path.exists(prov_file):
                with open(prov_file, "r", encoding="utf-8") as f:
                    prov = json.load(f)
            custom_file = os.path.join(PROJ, "custom_glyphs", "manifest.json")
            custom = {}
            if os.path.exists(custom_file):
                with open(custom_file, "r", encoding="utf-8") as f:
                    custom = json.load(f)
            self._send_json({"ok": True, "provenance": prov, "custom": custom, "ts": int(time.time())})
            return

        if route in ("/", "/index.html"):
            rel = os.path.join("ui", "index.html")
        else:
            rel = route.lstrip("/").replace("/", os.sep)

        full_path = os.path.abspath(os.path.join(PROJ, rel))
        if not full_path.startswith(os.path.abspath(PROJ)) or not os.path.isfile(full_path):
            self.send_error(404, "File not found")
            return

        ctype, _ = mimetypes.guess_type(full_path)
        if full_path.endswith(".ttf"):
            ctype = "font/ttf"
        elif full_path.endswith(".json"):
            ctype = "application/json; charset=utf-8"
        elif full_path.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        elif ctype is None:
            ctype = "application/octet-stream"

        with open(full_path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            data = json.loads(raw_body)
        except Exception:
            self._send_json({"ok": False, "error": "Invalid JSON"}, 400)
            return

        if parsed.path == "/api/preview_crop":
            bgr = decode_data_url_to_bgr(data.get("image", ""))
            remove_lines = bool(data.get("remove_lines", True))
            thresh_bias = int(data.get("thresh_bias", 13))
            mask, cgr = extract_clean_ink_from_bgr(bgr, remove_lines=remove_lines, thresh_bias=thresh_bias)
            preview = np.where(mask > 0, cgr, 255).astype(np.uint8)
            self._send_json({"ok": True, "preview_url": encode_gray_to_data_url(preview)})
            return

        if parsed.path == "/api/save_custom_glyph":
            gname = str(data.get("glyph_name", "a")).strip()
            variant_mode = str(data.get("variant_mode", "0"))  # "0".."4" or "all"
            remove_lines = bool(data.get("remove_lines", True))
            thresh_bias = int(data.get("thresh_bias", 13))
            rebuild_now = bool(data.get("rebuild", True))

            bgr = decode_data_url_to_bgr(data.get("image", ""))
            mask, cgr = extract_clean_ink_from_bgr(bgr, remove_lines=remove_lines, thresh_bias=thresh_bias)
            if np.count_nonzero(mask) < 8:
                self._send_json({"ok": False, "error": "Không tìm thấy nét chữ rõ trong vùng cắt!"}, 400)
                return

            cdir = os.path.join(PROJ, "custom_glyphs")
            os.makedirs(cdir, exist_ok=True)
            manifest_path = os.path.join(cdir, "manifest.json")
            manifest = {}
            if os.path.exists(manifest_path):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)

            _, def_bratio = default_height_and_baseline(gname)
            bratio = data.get("baseline_ratio", def_bratio)

            safe_tag = f"up_{gname}" if (len(gname) == 1 and gname.isupper()) else f"lo_{gname}"
            slots = list(range(NUM_VARIANTS)) if variant_mode == "all" else [int(variant_mode) % NUM_VARIANTS]
            for s in slots:
                fname_bw = f"user_{safe_tag}_v{s}_bw.png"
                fname_gr = f"user_{safe_tag}_v{s}_gray.png"
                fpath_bw = os.path.join(cdir, fname_bw)
                fpath_gr = os.path.join(cdir, fname_gr)
                if variant_mode == "all" and s > 0:
                    h, w = mask.shape
                    M = np.float32([[1.0 + 0.02 * (s - 2), -0.018 * (s - 2), 4], [0.0, 1.0 - 0.015 * (s - 2), 4]])
                    wbw = cv2.warpAffine(mask, M, (w + 12, h + 12), borderValue=0)
                    wgr = cv2.warpAffine(cgr, M, (w + 12, h + 12), borderValue=255)
                    cv2.imwrite(fpath_bw, wbw)
                    cv2.imwrite(fpath_gr, wgr)
                else:
                    cv2.imwrite(fpath_bw, mask)
                    cv2.imwrite(fpath_gr, cgr)
                manifest[f"{gname}__v{s}"] = {
                    "mask_file": fname_bw,
                    "gray_file": fname_gr,
                    "baseline_ratio_from_bottom": bratio,
                    "updated_at": int(time.time()),
                }

            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)

            if rebuild_now:
                compile_all_three_fonts()

            self._send_json({"ok": True, "saved_slots": slots, "ts": int(time.time())})
            return

        if parsed.path == "/api/project_state":
            state_dir = os.path.join(PROJ, "work")
            os.makedirs(state_dir, exist_ok=True)
            state_path = os.path.join(state_dir, "saved_project_state.json")
            if data.get("clear"):
                if os.path.exists(state_path):
                    os.remove(state_path)
                self._send_json({"ok": True, "cleared": True, "ts": int(time.time())})
                return
            state_obj = data.get("state")
            if not isinstance(state_obj, dict):
                self._send_json({"ok": False, "error": "Missing state object"}, 400)
                return
            tmp_path = state_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state_obj, f, ensure_ascii=False)
            os.replace(tmp_path, state_path)
            self._send_json({"ok": True, "ts": int(time.time())})
            return

        if parsed.path == "/api/render_pdf":
            pdf_b64 = str(data.get("pdf_base64", ""))
            if "," in pdf_b64:
                pdf_b64 = pdf_b64.split(",", 1)[1]
            if not pdf_b64:
                self._send_json({"ok": False, "error": "Không có dữ liệu PDF!"}, 400)
                return
            scale = float(data.get("scale", 2.4))
            scale = max(1.2, min(3.5, scale))
            try:
                pdf_bytes = base64.b64decode(pdf_b64)
                pages = render_pdf_bytes_to_pages(pdf_bytes, scale=scale)
                self._send_json({"ok": True, "page_count": len(pages), "pages": pages})
            except Exception as e:
                self._send_json({"ok": False, "error": f"Lỗi đọc file PDF: {e}"}, 500)
            return

        if parsed.path == "/api/rebuild_fonts":
            compile_all_three_fonts()
            self._send_json({"ok": True, "ts": int(time.time())})
            return

        self._send_json({"ok": False, "error": "Unknown endpoint"}, 404)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(PROJ)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), AppHandler)
    url = f"http://127.0.0.1:{PORT}"
    print("=" * 68)
    print(f"  PHẦN MỀM SOẠN THẢO CHỮ VIẾT TAY & XƯỞNG FONT 5 KIỂU: {url}")
    print("  Nhấn Ctrl+C tại cửa sổ này khi muốn đóng phần mềm.")
    print("=" * 68)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã đóng phần mềm.")


if __name__ == "__main__":
    main()
