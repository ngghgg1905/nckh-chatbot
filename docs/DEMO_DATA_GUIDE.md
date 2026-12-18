# Tài liệu Dữ liệu Demo & Chuẩn hóa SQLite

Tài liệu này mô tả cách tách biệt dữ liệu seed, database vận hành, database kiểm thử và danh sách mã khách hàng mẫu theo từng kịch bản nghiệp vụ cho team Frontend / QA.

---

## 1. Kiến trúc tách biệt 3 lớp dữ liệu

| Lớp dữ liệu | Đường dẫn | Vai trò & Lưu trữ Git |
|---|---|---|
| **Dữ liệu seed ban đầu (100 KH)** | `data/seed_customers.json` (~65 KB) | Nguồn khởi tạo chuẩn, sạch, sinh từ `telecom_data_top10.csv` (không sửa dataset huấn luyện). **Giữ trong Git** để deploy. |
| **Database vận hành (Runtime)** | Biến môi trường `DB_PATH` (mặc định `artifacts/customers.db`) | SQLite lưu trạng thái hiện hành (`topup`, `register`, `cooldown`). Tự động khởi tạo nếu chưa tồn tại, **không ghi đè** khi khởi động lại. **Loại trừ khỏi Git** (`.gitignore`). |
| **Database kiểm thử tự động** | Thư mục tạm (`tempfile.TemporaryDirectory`) truyền qua `DB_PATH` | Dùng riêng cho `tests/test_api.py`, tự động xóa sau khi chạy xong, **không ảnh hưởng** đến database vận hành. |

---

## 2. Giới hạn lưu trữ tạm thời của SQLite trên Render Free

- Trên gói **Render Free Web Service**, hệ thống tệp cục bộ là **tạm thời (ephemeral filesystem)**.
- Khi service khởi động lần đầu (hoặc khởi động lại sau khi sleep / redeploy), nếu file tại `DB_PATH` chưa tồn tại, Backend sẽ tự động tạo SQLite và nạp 100 khách hàng sạch từ `data/seed_customers.json` (~65 KB, không phải đọc file CSV 66.123 dòng).
- **Lưu ý quan trọng**: Mọi giao dịch ghi (`POST /api/v1/topup`, `POST /api/v1/register`) lưu vào SQLite trên Render Free **sẽ được reset về trạng thái seed ban đầu sau mỗi lần service spin-down, restart hoặc redeploy**. Khi cần lưu trữ bền vững cho production, cần nâng cấp lên PostgreSQL hoặc gắn Render Persistent Disk (trỏ `DB_PATH` vào mount path của disk).

---

## 3. Reset dữ liệu demo thủ công

Backend **không** mở endpoint HTTP reset công khai và **không** tự xóa DB khi khởi động lại. Để reset dữ liệu demo về trạng thái sạch ban đầu một cách chủ động (chạy thủ công trên terminal):

```powershell
# Reset database mặc định (hoặc theo biến môi trường DB_PATH)
.\.venv\Scripts\python.exe scripts/reset_demo_db.py

# Hoặc chỉ định đường dẫn database cụ thể
.\.venv\Scripts\python.exe scripts/reset_demo_db.py --db-path artifacts/customers.db
```

---

## 4. Danh sách khách hàng demo theo kịch bản (FE / QA)

Tất cả 100 khách hàng có mã `KH0001` – `KH0100` tương ứng số điện thoại `0901000001` – `0901000100`.

| Kịch bản kiểm thử | Mã KH | Số điện thoại | Trạng thái ban đầu | Kết quả kỳ vọng khi gọi `POST /api/v1/recommend` |
|---|---|---|---|---|
| **1. Đủ điều kiện Upsell (5G, Nhánh B)** | `KH0005` | `0901000005` | `DATA10`, 5G (`1`), số dư `169,100đ` | `BRANCH_B_AI_UPSELL`, `action_type: "UPSELL"`, gợi ý `DATA20` |
| **1b. Đủ điều kiện Upsell (5G, DATA50 → DATA100)** | `KH0093` | `0901000093` | `DATA50`, 5G (`1`), số dư `450,000đ` | `BRANCH_B_AI_UPSELL`, `action_type: "UPSELL"`, gợi ý `DATA100` (`400,000đ`, 5G) |
| **2. Không đủ số dư (Nhánh A — Low Balance)** | `KH0052`, `KH0053`, `KH0054` | `0901000052` – `0901000054` | `DATA5`, số dư `< 100,000đ` | `BRANCH_A_LOW_BALANCE`, `action_type: "TOPUP_OR_ADVANCE"` (có thể test tiếp `/topup` → Nhánh B) |
| **3. Thiết bị 4G đủ điều kiện Upsell** | `KH0092` | `0901000092` | `DATA10`, 4G (`0`), số dư `200,000đ` | `BRANCH_B_AI_UPSELL`, chỉ gợi ý gói 4G (`requires_5g: false`) |
| **4. Thiết bị 5G** | `KH0005`, `KH0024`, `KH0093` | `0901000005`, `0901000024`, `0901000093` | `device_5g_support = 1` | Được phép gợi ý kể cả gói 5G (`DATA100`) |
| **5. Khách hàng thuộc Blacklist** | `KH0095`, `KH0096` | `0901000095`, `0901000096` | `is_blacklisted = true` | `FAST_CHECK_STOP`, `action_type: "NONE"` (lý do Blacklist) |
| **6. Khách hàng vừa hủy gói cước (Rule 3)** | `KH0097` | `0901000097` | `DATA10`, 5G, vừa hủy `["DATA20"]` | Loại `DATA20` theo **Rule 3**, ánh xạ sang gói phù hợp khác |
| **6b. Khách hàng vừa hủy gói cước (Rule 3 — 4G)** | `KH0098` | `0901000098` | `DATA5`, 4G, vừa hủy `["DATA10"]` | Loại `DATA10` theo **Rule 3**, gợi ý gói cao hơn hợp lệ |
| **7. Đang trong Cooldown 24 giờ** | `KH0099` | `0901000099` | Đăng ký gói cách thời điểm seed **2 giờ** | `FAST_CHECK_STOP`, `action_type: "NONE"` (lý do vừa đăng ký trong 24h) |
| **8a. Không còn gói cao hơn (Hết bậc gói — Rule 2)** | `KH0100` | `0901000100` | `DATA100` (`400,000đ`), 5G, số dư `500,000đ` | `FAST_CHECK_STOP`, `can_upsell: false`, `action_type: "NONE"` (không mời nạp tiền, không gọi AI) |
| **8b. Không còn gói cao hơn (Máy 4G ở DATA50 — Rule 1)** | `KH0094` | `0901000094` | `DATA50`, 4G (`0`), số dư `450,000đ` | `FAST_CHECK_STOP`, `can_upsell: false`, `action_type: "NONE"` (`DATA100` bị chặn bởi Rule 1) |
