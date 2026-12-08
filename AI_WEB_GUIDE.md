# Hướng Dẫn Thao Tác Cho AI Trên Web (`http://127.0.0.1:8765`)
## Điền Chữ Viết Tay & Vẽ Đồ Thị Đúng Vị Trí, Đúng Kích Cỡ Trên Biểu Mẫu PDF / Ảnh

Tài liệu này dành cho **AI Agent vận hành trình duyệt** (Browser Agent, Playwright, Computer-Use Agent, hoặc người dùng muốn ra lệnh cho AI điền tự động lên ứng dụng tại `http://127.0.0.1:8765`).

---

## 1. Hệ Tọa Độ & Quy Ước Kích Cỡ Của Trang Giấy
- Mọi trang (kể cả trang PDF upload lên) đều chuẩn hóa về **chiều rộng logic cố định `pageW = 794 px`** (tương ứng khổ A4 portrait `794 × 1123 px` ở 96 DPI; nếu chọn `bg_ratio`, `pageH = Math.round(794 * imgH / imgW)`).
- **Quy ước tọa độ `(x, y)` của mỗi ô chữ (`box`)**:
  - `x`: khoảng cách theo trục ngang (px) tính từ **mép trái trang** đến mép trái dòng chữ.
  - `y`: tọa độ **đường chân chữ (baseline) của dòng đầu tiên** tính từ **mép trên trang** — tức là **đặt `y` trùng đúng với tọa độ Y của dòng kẻ chấm (hoặc cao hơn dòng chấm `1–2 px`)** thì chân chữ sẽ đậu khít ngay trên dòng chấm!
  - `w`: chiều rộng khung (px) — chữ tự động xuống dòng khi vượt quá `w` (không giới hạn chiều rộng).
  - `h`: chiều cao khung (px, `null` = tự động theo số dòng, không giới hạn chiều cao).
  - `fontSize`: cỡ chữ viết tay (px). **Bảng cỡ chữ khuyến nghị cho biểu mẫu A4 (`pageW = 794 px`)**:
    | Vị trí trên biểu mẫu | `fontSize` khuyến nghị | `lineHeight` khuyến nghị |
    |---|---|---|
    | Thông tin đầu trang (*Họ và tên, Lớp, Nhóm, Kíp, Ngày tháng*) | `18 – 21` | `26` |
    | Đoạn văn điền trên dòng kẻ chấm (*Mục đích, Cơ sở lý thuyết, Nhận xét*) | `20 – 22` | **Đo chính xác khoảng cách 2 dòng chấm trên PDF** (thường `27.5 – 29.5`) |
    | Ô số liệu trong bảng (*Bảng 1, Bảng 2*) | `14 – 16` | `20` |
    | Nhãn trục tọa độ & số trên đồ thị (*Ox, Oy, 0, 1, 2...*) | `13 – 15` | `18` |
    | Công thức điền chỗ trống (*K = ..., n = ...*) | `17 – 19` | `25` |

---

## 2. Cách A (Khuyến Nghị — Chính Xác Tuyệt Đối Từng Pixel): Dùng API `window.hwApp`
Nếu AI có quyền thực thi JavaScript trên trang (`evaluate` / DevTools / Playwright), **ưu tiên tuyệt đối dùng `window.hwApp`** thay vì kéo chuột thủ công:

### Danh sách hàm API có sẵn trên `window.hwApp`
```js
// 1. Xem trạng thái hiện tại (số trang, kích thước từng trang, danh sách ô chữ)
window.hwApp.getState();

// 2. Xóa đoạn văn liên tục mặc định (khi chỉ muốn dùng ô chữ Canva điền PDF)
window.hwApp.setContinuousText('');

// 3. Thêm 1 ô chữ viết tay đúng tọa độ & kích cỡ lên trang `pageIdx` (bắt đầu từ 0)
const id = window.hwApp.addBox(0, {
  text: 'Nguyễn Văn A',
  x: 132,
  y: 160,
  w: 290,
  fontSize: 20,
  lineHeight: 28.2,
  align: 'left',   // 'left' | 'center' | 'right'
  indent: 0        // thụt đầu dòng (px)
});

// 4. Sửa vị trí / kích cỡ / nội dung của 1 ô chữ đã tạo
window.hwApp.updateBox(0, id, { x: 135, y: 158, fontSize: 19.5 });

// 5. Xóa 1 ô hoặc xóa toàn bộ ô chữ trên 1 trang
window.hwApp.deleteBox(0, id);
window.hwApp.clearBoxes(0);

// 6. Vẽ hình / đồ thị (Paint vector) chính xác theo tọa độ trên trang `pageIdx`
window.hwApp.addDrawing(3, { type: 'arrow', x0: 100, y0: 900, x1: 700, y1: 900, color: '#1c3575', width: 2.2 });
window.hwApp.addDrawing(3, { type: 'dot', x: 220, y: 640, r: 3.5, color: '#1c3575' });
window.hwApp.addDrawing(3, { type: 'line', x0: 220, y0: 640, x1: 220, y1: 900, color: '#1c3575', width: 1.4, dashed: true });
window.hwApp.addDrawing(3, { type: 'pen', points: [[120,880],[220,640],[350,420]], color: '#1c3575', width: 2.0 });

// 7. Quản lý trang
window.hwApp.duplicatePage(1);     // Nhân bản trang 2
window.hwApp.insertBlankPage(1);   // Chèn trang trống sau trang 2
window.hwApp.deletePage(2);        // Xóa trang 3

// 8. Bỏ chọn khung xanh trước khi chụp màn hình kiểm chứng / xuất file
window.hwApp.deselect();
window.hwApp.exportPNG();          // Tải ảnh 300 DPI
window.hwApp.printPDF();           // Mở hộp thoại In / Xuất PDF A4
```

### Ví dụ mẫu: Tự động điền chuẩn Trang 1 (*Báo cáo Thí nghiệm Vật lý — 794×1123 px*)
```js
window.hwApp.setContinuousText('');
window.hwApp.clearBoxes(0);

// Khung thông tin sinh viên (Trang 1, pageIdx = 0)
window.hwApp.addBox(0, { text: 'Nguyễn Văn A', x: 130, y: 157, w: 260, fontSize: 19.5 });
window.hwApp.addBox(0, { text: 'Kỹ thuật ĐK&TĐH', x: 96,  y: 180, w: 120, fontSize: 17.5 });
window.hwApp.addBox(0, { text: '02',            x: 242, y: 180, w: 55,  fontSize: 18.5 });
window.hwApp.addBox(0, { text: '01',            x: 332, y: 180, w: 60,  fontSize: 18.5 });
window.hwApp.addBox(0, { text: 'Ba',            x: 96,  y: 202, w: 80,  fontSize: 18.5 });
window.hwApp.addBox(0, { text: '08',            x: 274, y: 202, w: 32,  fontSize: 18.0 });
window.hwApp.addBox(0, { text: '12',            x: 314, y: 202, w: 32,  fontSize: 18.0 });
window.hwApp.addBox(0, { text: '26',            x: 364, y: 202, w: 32,  fontSize: 18.0 });

// Đoạn nhiều dòng mục 1. MỤC ĐÍCH THÍ NGHIỆM (căn lineHeight khớp đúng khoảng cách 2 dòng chấm!)
window.hwApp.addBox(0, {
  text: 'Khảo sát sự phân bố cảm ứng từ B dọc theo trục của ống dây mang dòng điện và xác định mối quan hệ giữa cảm ứng từ tại tâm ống dây với cường độ dòng điện I, từ đó tính mật độ vòng dây n của ống dây.',
  x: 56,
  y: 286,
  w: 682,
  fontSize: 20.5,
  lineHeight: 28.2,
  indent: 24
});

window.hwApp.deselect();
```

---

## 3. Cách B (Dành Cho AI Chỉ Thao Tác Chuột & Bàn Phím / Vision Agent)
Nếu AI không chạy được JS mà thao tác trực tiếp trên giao diện:
1. **Upload nền PDF**:
   - Bấm nút **📑 Tải nền PDF / Ảnh lên** (`#inp-bg-upload`) ở mục **4** bên cột trái → chọn file `.pdf`.
   - Chờ thông báo *"Đã tải xong N trang PDF!"*.
   - Nếu cột trái vẫn còn đoạn văn mẫu, bấm **🧹 Xóa đoạn liên tục**.
2. **Đặt ô chữ vào đúng chỗ**:
   - **Nhấp đúp chuột** trực tiếp ngay trên dòng chấm muốn điền (ví dụ sau chữ `Họ và tên:`), hoặc bấm **➕ Thêm ô chữ** trên thanh công cụ của trang đó.
   - Gõ nội dung vào ô **✏️ Ô chữ tự do đang chọn** (`#box-text-input`) ở đầu cột trái.
3. **Chỉnh đúng kích cỡ & khớp dòng chấm**:
   - Dùng thanh trượt **Cỡ chữ ô** (`#rng-box-fs`) và **Giãn dòng ô** (`#rng-box-lh`) ở đầu cột trái.
   - Kéo **tay nắm cạnh phải (`↔`)** để đặt chiều rộng đúng bằng chiều dài dòng chấm.
   - Kéo ô chữ bằng chuột đến gần vị trí cần đặt, sau đó bấm ra ngoài ô nhập text rồi dùng phím mũi tên **`↑ ↓ ← →`** (nhích `1px`, giữ `Shift` nhích `5px`) để chân chữ nằm khít trên dòng chấm.
   - Để điền nhanh các ô cùng hàng (*Lớp → Nhóm → Kíp*, hoặc các ô bảng số liệu): bấm **`Ctrl + D`** (hoặc **📄 Nhân bản**) rồi kéo ngang sang ô kế tiếp và sửa chữ.
4. **Vẽ đồ thị & trục tọa độ (Paint)**:
   - Chọn công cụ trên thanh Paint ghim phía trên trang:
     - **↗️ Mũi tên** + giữ **`Shift`**: vẽ trục `Ox`, `Oy` thẳng tuyệt đối.
     - **● Chấm điểm**: bấm chấm các điểm đo thực nghiệm `(x, B)` hoặc `(I, B)`.
     - **✏️ Bút vẽ** hoặc **📏 Đường thẳng**: nối đường cong / đường hồi quy tuyến tính; tích **Nét đứt** để vẽ đường gióng.
     - **↩️ Hoàn tác (`Ctrl + Z`)** hoặc **🧽 Tẩy** nếu vẽ nhầm.
   - Xong thì bấm lại **🖱️ Chọn / Ô chữ** để tiếp tục điền nhãn chữ viết tay.

---

## 4. Quy Trình 2 Vòng Tự Kiểm Chứng Của AI (Bắt Buộc Trước Khi Bàn Giao)
Sau khi điền xong mỗi trang, AI phải luôn thực hiện vòng kiểm tra trực quan (Visual QA):
1. Gọi `window.hwApp.deselect()` (hoặc bấm vùng trống) để ẩn khung nét đứt màu xanh.
2. Chụp ảnh màn hình trang vừa điền và tự kiểm tra **4 tiêu chí**:
   - **Không đè chữ in sẵn**: Chữ viết tay bắt đầu cách nhãn in sẵn (`Họ và tên:`, `Lớp:`, `K =`) ít nhất `6–10 px`.
   - **Khớp dòng chấm (Baseline Alignment)**: Dòng đầu và dòng cuối của đoạn nhiều dòng đều đậu sát trên dòng chấm của PDF. Nếu dòng cuối bị lệch xuống/lên `Δy` px sau `N` dòng → điều chỉnh ngay `lineHeight += Δy / (N - 1)` rồi gọi `updateBox(...)`!
   - **Không tràn khung bảng / mép giấy**: Toàn bộ chữ nằm gọn trong `w`, không chạm vạch kẻ dọc bên phải của bảng hoặc lề phải trang.
   - **Chữ viết tay tự nhiên & dễ đọc**: Không quá to gây dính dòng trên/dưới, không quá nhỏ khó đọc.
3. Khi tất cả các trang đều đạt, bấm **🖨️ In / Xuất PDF (A4)** (chọn *Save as PDF*) hoặc **🖼️ Tải Ảnh PNG (300 DPI)**.
