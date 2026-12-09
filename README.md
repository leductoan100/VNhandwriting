# Phần Mềm Soạn Thảo Chữ Viết Tay Cá Nhân & Xưởng Font 5 Biến Thể

Hệ thống tạo font chữ viết tay tiếng Việt cá nhân hóa (**Method C v4**) kết hợp ứng dụng web soạn thảo, điền biểu mẫu PDF/ảnh kiểu Canva và vẽ đồ thị kiểu Paint.

---

## 1. Tính Năng Chính

### 1.1. Bộ Font Chữ Viết Tay Cá Nhân (Method C v4)
- **5 biến thể thật cho mỗi ký tự (`v0..v4`)**: tái tạo từ mẫu chữ viết tay gốc với chu kỳ xoay vòng 8 lần gõ, tránh lặp khuôn mẫu máy móc.
- **Nối nét liền mạch tự nhiên**:
  - Hỗ trợ ghép nối đầu/cuối thông minh theo ngữ cảnh (`Initial`, `Medial`, `Final`, `Isolated`).
  - Dấu tiếng Việt tách rõ ràng, cân đối, không dính thân chữ.
- **3 cấp độ chữ cài đặt trực tiếp vào Windows (`.TTF`, `3,275` glyphs/font)**:
  - `VietTayMau-Dep.ttf` (**Mức Đẹp**)
  - `VietTayMau-TrungBinh.ttf` (**Mức Trung bình**)
  - `VietTayMau-Xau.ttf` (**Mức Xấu**)
- **Tùy chỉnh trực tiếp trên web**: độ dày nét bút, độ đồng nhất dày/mỏng, độ nghiêng chữ, đậm nhạt mực, màu mực bút bi/bút nước, mức độ nối liền nét, sai số cách chữ và lệch dòng.

### 1.2. Soạn Thảo Văn Bản & Điền Biểu Mẫu PDF Kiểu Canva
- **Upload PDF nhiều trang hoặc Ảnh nền**: tự động tách từng trang PDF sắc nét qua backend (`/api/render_pdf`, dùng `pypdfium2`), chọn khổ giấy A4 hoặc theo đúng tỷ lệ trang gốc.
- **Quản lý trang linh hoạt**: thêm trang trống, nhân bản trang, di chuyển trang lên/xuống, xóa trang.
- **Ô chữ tự do kiểu Canva (mở rộng không giới hạn 2 chiều)**:
  - Nhấp đúp trực tiếp lên trang để đặt ô chữ mới tại đúng vị trí, hoặc bấm **➕ Thêm ô chữ**.
  - Kéo thả tự do, kéo tay nắm mở rộng chiều rộng/chiều cao không giới hạn 2 chiều, chỉnh riêng cỡ chữ, giãn dòng, căn lề (trái/giữa/phải), thụt đầu dòng cho từng ô.
  - Phím mũi tên `↑ ↓ ← →` để nhích `1 px` (giữ `Shift` nhích `5 px`), `Ctrl + D` nhân bản ô, `Delete` xóa.

### 1.3. Bôi Đen Chọn Nhiều, Clipboard & Kéo Thả Ảnh/PDF
- **Chọn nhiều đối tượng**: kéo chuột tạo khung bôi đen (**Marquee**) để chọn nhiều ô cùng lúc, `Shift + Click` chọn thêm/bớt, `Ctrl + A` chọn tất cả ô trên trang hiện tại.
- **Sao chép & Dán (`Ctrl + C` / `Ctrl + V`)**:
  - Copy/paste nhiều ô chữ hoặc ảnh nội bộ sang vị trí khác hoặc sang trang khác.
  - Dán trực tiếp **ảnh từ Clipboard ngoài** (ảnh chụp màn hình `Win+Shift+S`, ảnh copy từ web/Excel/Word) thành ảnh trôi nổi kéo thả & co giãn được trên trang.
  - Dán văn bản thuần từ ngoài thành ô chữ viết tay mới.
- **Kéo thả file trực tiếp**: kéo file Ảnh (`.png`, `.jpg`,...) hoặc `.pdf` từ Windows Explorer thả thẳng vào trang để chèn dưới dạng đối tượng trôi nổi.

### 1.4. Công Cụ Vẽ Paint (Vector Canvas 120 FPS)
- Thanh công cụ vẽ ghim phía trên vùng xem tài liệu:
  - **🖱️ Chọn / Ô chữ**: thao tác chọn, kéo, sửa ô chữ và ảnh.
  - **✏️ Bút vẽ tự do**, **📏 Đường thẳng**, **↗️ Mũi tên**, **▭ Hình chữ nhật**, **◯ Elip**, **● Chấm điểm** (vẽ đồ thị thực nghiệm).
  - Giữ phím **`Shift`** khi vẽ Đường thẳng / Mũi tên / Hình khối để khóa thẳng ngang, dọc hoặc góc 45°.
  - Tùy chọn **Nét đứt**, chọn màu mực, chỉnh độ dày nét (`px`), **🧽 Tẩy**, **Hoàn tác (`Ctrl + Z`)**, **Làm lại (`Ctrl + Y`)**, và **Xóa nét vẽ trang hiện tại**.

### 1.5. Đồng Bộ Trình Duyệt & Xuất Tài Liệu
- **Lưu & Đồng bộ trên máy chủ (`/api/project_state`)**: nút **💾 Lưu (Đồng bộ Edge)** và **🔄 Nạp lại** được ghim ở thanh đầu trang giúp mở cùng một dự án giữa nhiều trình duyệt (Chrome, Edge, v.v.).
- **Xuất file chất lượng cao**:
  - **🖨️ In / Xuất PDF (A4)**: xuất file PDF giữ nguyên nền + chữ viết tay + hình vẽ.
  - **🖼️ Tải Ảnh PNG (300 DPI)**: xuất ảnh từng trang độ phân giải cao.

### 1.6. Xưởng Tinh Chỉnh & Cắt Chữ Cá Nhân
- **Tab 2 (`2. Kiểm Tra 5 Dạng / Ký Tự`)**: xem và kiểm tra đủ 5 biến thể của từng ký tự tiếng Việt.
- **Tab 3 (`3. Cắt / Thêm Chữ Của Tôi`)**: cắt, chỉnh sửa hoặc thay thế từng ký tự từ ảnh chữ viết tay mới rồi biên dịch lại ngay bộ `.TTF` & Atlas (`/api/save_custom_glyph`, `/api/rebuild_fonts`).

---

## 2. Cài Đặt & Khởi Chạy

### Yêu cầu môi trường
- Python 3.10+
- Các thư viện Python chính:
  ```powershell
  pip install pypdfium2 opencv-python numpy fonttools pillow
  ```

### Khởi chạy ứng dụng web
Mở PowerShell tại thư mục dự án và chạy:
```powershell
$env:PYTHONUTF8 = "1"
python -u app_server.py
```
*(Thêm `--no-browser` nếu không muốn tự động mở trình duyệt.)*

Truy cập ứng dụng tại: **http://127.0.0.1:8765/**

---

## 3. Cấu Trúc Thư Mục & Tài Liệu Liên Quan

- `app_server.py`: Web server cục bộ (`http://127.0.0.1:8765`), cung cấp các API:
  - `GET /api/status` — Trạng thái atlas & font
  - `POST /api/render_pdf` — Chuyển từng trang PDF sang ảnh nền độ phân giải cao
  - `GET / POST /api/project_state` — Lưu và đồng bộ trạng thái dự án
  - `POST /api/save_custom_glyph`, `POST /api/rebuild_fonts` — Lưu ký tự tùy chỉnh & biên dịch lại font `.TTF`
- `ui/index.html`: Toàn bộ giao diện Word Processor, Canva Text Box, Paint Canvas 120 FPS và `window.hwApp`.
- `fonts/`: Bộ font `.TTF` đã biên dịch và `glyph_atlas.json` cho render vector trên web.
- `method_c_v4_engine.py`, `font_compiler.py`, `personal_glyph_studio.py`: Bộ xử lý ảnh, dựng nét nối Method C v4 và biên dịch file TrueType `.TTF`.
- `AI_WEB_GUIDE.md`: **Hướng dẫn chi tiết cho AI Agent** thao tác chính xác từng pixel trên web qua API `window.hwApp` hoặc qua giao diện chuột/bàn phím.

---

## 4. Tự Động Hóa Cho AI (`window.hwApp`)
Ứng dụng cung cấp sẵn API `window.hwApp` trong trình duyệt để AI có thể đọc trạng thái trang, thêm/sửa/xóa ô chữ chính xác đến từng pixel, vẽ vector đồ thị, quản lý trang và xuất file. Xem chi tiết đầy đủ tại **[AI_WEB_GUIDE.md](./AI_WEB_GUIDE.md)**.
