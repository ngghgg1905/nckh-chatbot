# Telecom Upsell AI Backend (XGBoost + FastAPI)

Backend API cho đề tài NCKH 2026: **Gợi ý gói cước viễn thông (Upsell) bằng XGBoost & Business Rules Filtering**, sẵn sàng tích hợp với Chatbot / Frontend (Flutter, Web).

## 1. Cấu trúc thư mục

- `train_model.py`: Huấn luyện mô hình XGBoost trên `data/telecom_upsell_synthetic_100k.csv` và xuất model + metrics vào `artifacts/`.
- `app/main.py`: FastAPI server với CORS mở cho FE và Swagger UI tại `/docs`.
- `app/model_service.py`: Nạp model XGBoost, dự đoán xác suất các gói cước.
- `app/business_rules.py`: Bộ lọc gói ngừng bán, gói không cao hơn gói hiện tại, thiết bị không hỗ trợ 5G, gói vừa hủy và bước nhảy giá lớn; sinh lý do gợi ý + câu trả lời Chatbot.
- `app/customer_store.py`: Quản lý CSDL SQLite (`DB_PATH`, mặc định `artifacts/customers.db`) với WAL mode, timeout và giao dịch nguyên tử; tự động seed sạch 100 thuê bao từ `data/seed_customers.json` khi DB rỗng.
- `data/seed_customers.json`: Bộ dữ liệu seed demo gồm 100 khách hàng (`KH0001`–`KH0100` / `0901000001`–`0901000100`), dùng mã gói hiện có trong catalog để test FE/QA (chi tiết tại `docs/DEMO_DATA_GUIDE.md`).
- `app/security.py`: Xác thực `X-API-Key` (fail-closed khi thiếu `API_KEY`) và Rate Limiter in-memory (sliding window, trả `HTTP 429`).
- `app/logging_config.py`: Cấu hình structured logging ra `stdout` có `request_id`, không ghi API key hay thông tin nhạy cảm khách hàng.
- `.env.example`: Mẫu biến môi trường (`APP_ENV`, `ALLOWED_ORIGINS`, `API_KEY`, `DB_PATH`, `LOG_LEVEL`, `RATE_LIMIT`, `TRANSACTION_RATE_LIMIT`, `MAX_CONCURRENT_INFERENCE`, `XGBOOST_NTHREAD`).

## 2. Yêu cầu môi trường & Cài đặt

- **Python**: `3.12.10` (đã cố định trong `.python-version`, tương thích với `artifacts/xgb_upsell_model.joblib` và môi trường triển khai Render).
- **Thư viện chính** (đã cố định phiên bản trong `requirements.txt`): `scikit-learn==1.6.1`, `xgboost==3.2.0`, `numpy==2.2.6`, `pandas==2.3.3`, `joblib==1.6.0`, `fastapi==0.168.3`, `uvicorn==0.58.0`, `pydantic==2.14.4`.
- **Biến môi trường cấu hình** (xem mẫu đầy đủ trong `.env.example`, **không** commit file `.env` thật lên Git):
  - `APP_ENV`: `development` hoặc `production`.
  - `ALLOWED_ORIGINS`: Danh sách origin FE được phép gọi CORS (phân tách bằng dấu phẩy, không dùng `*`).
  - `API_KEY`: Khóa bí mật xác thực header `X-API-Key` cho các endpoint bảo vệ (bắt buộc cấu hình; nếu thiếu sẽ fail-closed `HTTP 503`).
  - `DB_PATH`: Đường dẫn file SQLite vận hành (mặc định `artifacts/customers.db`).
  - `SQLITE_TIMEOUT_SECONDS`: Timeout chờ khóa SQLite (mặc định `30.0` giây).
  - `LOG_LEVEL`: Mức log (`INFO`, `WARNING`, `ERROR`...).
  - `RATE_LIMIT` / `TRANSACTION_RATE_LIMIT`: Giới hạn tần suất in-memory cho `/recommend`, `/predict` (mặc định `60/minute`) và `/topup`, `/register` (mặc định `20/minute`).
  - `MAX_CONCURRENT_INFERENCE` / `XGBOOST_NTHREAD`: Giới hạn đồng thời suy luận và số luồng XGBoost (mặc định `2` / `2` phù hợp Render Free 512MB RAM).

### Tạo môi trường ảo & cài đặt thư viện (Windows PowerShell)

```powershell
# Tạo môi trường ảo biệt lập
python -m venv .venv

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# Cài đặt đúng phiên bản thư viện đã kiểm chứng
python -m pip install -r requirements.txt

# Kiểm tra xung đột thư viện
python -m pip check
```

### Khởi động Backend

```powershell
# Đặt biến môi trường tối thiểu trước khi chạy local
$env:API_KEY = "dev-local-api-key"

# Khởi động API server (local)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Hoặc khi chạy production (1 worker phù hợp Render Free)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Sau khi chạy, mở Swagger UI cho FE xem tài liệu API tương tác tại:
`http://localhost:8000/docs`

### Danh mục 48 gói cước mới

Dự án đã chuyển danh mục hiển thị sang 48 gói cước lấy từ
`docs/Danh_sach_Goi_cuoc_Vien_thong.xlsx`.

Nguồn seed danh mục được lưu tại:

- `data/packages.json`
- Bảng SQLite `packages` trong `artifacts/customers.db`

Khi server khởi động, `app/package_store.py` tạo bảng `packages` và nạp đủ 48
gói nếu bảng chưa có dữ liệu. Cập nhật file Excel hoặc `data/packages.json` sẽ
được đồng bộ lại cấu trúc catalog khi server khởi động.
Catalog được cache trong bộ nhớ theo từng process; cập nhật trạng thái qua API
`PATCH` sẽ làm mới cache của process đang xử lý request.

API danh mục:

- `GET /api/v1/packages`: xem 48 gói cùng trạng thái.
- `PATCH /api/v1/packages/{code}/status`: bật/tắt gói bằng API key.

Ví dụ tắt gói:

```json
{
  "is_active": false
}
```

Gói `is_active=false` không được đề xuất hoặc đăng ký. Model hiện dự đoán 7 mã
gói tháng (`60K`, `75K`, `95K`, `120K`, `150K`, `5G200`, `5G300`). Với gói hiện
tại của khách, hệ thống lấy giá/dung lượng thực từ catalog để lọc gợi ý, đồng
thời gom mã gói đó vào một trong các tier cũ để tạo feature đầu vào cho model.
Việc gom tier này là heuristic theo giá/dung lượng/5G, chưa phải crosswalk lịch
sử được nhà mạng xác nhận. Seed demo hiện dùng mã gói có trong catalog; thông tin
hành vi và số dư vẫn là dữ liệu giả lập.

### Dataset upsell mô phỏng 100.000 dòng

`data/telecom_upsell_synthetic_100k.csv` chứa 10 feature hiện tại và 7 nhãn
gói tháng có thể phân biệt từ các feature: `60K`, `75K`, `95K`, `120K`, `150K`,
`5G200`, `5G300`. Không đưa gói `5G150` vào nhãn vì cùng mức giá với `150K`
nhưng feature hiện tại không thể biểu diễn sở thích 5G; các gói gaming, mạng xã
hội, Office hoặc nhiều tháng cũng không phù hợp với 10 feature hiện có.

10 feature đầu vào của model là `current_package_encoded`, `data_pressure`,
`device_5g_support`, `max_data_day`, `price_sensitivity`, `topup_avg_amount`,
`promo_sms_open_rate`, `balance_to_price`, `remaining_balance` và `age`.
`current_package_encoded` là mã hóa của gói hiện tại. `current_price` không
phải feature thứ 11: đây là giá trị trung gian dùng để tính `balance_to_price`
và so sánh giá khi áp dụng luật lọc gói.

Tạo lại dataset:

```powershell
py scripts/generate_upsell_dataset.py
```

Huấn luyện lại từ dataset:

```powershell
py train_model.py --data-path data/telecom_upsell_synthetic_100k.csv
```

**Lưu ý:** Đây là dữ liệu mô phỏng, không phải lựa chọn upsell quan sát từ khách
hàng thật. Nhãn được sinh theo luật giải thích được: lọc gói có giá cao hơn gói
hiện tại và tương thích 5G, giới hạn theo ngân sách ước tính từ nạp tiền/số dư,
sau đó chọn gói rẻ nhất đáp ứng nhu cầu data ước tính; nếu không gói nào đủ thì
chọn gói có dung lượng lớn nhất trong ngân sách. Các mức dùng data cao được lấy
mẫu thường xuyên hơn để dữ liệu có đủ hồ sơ phù hợp với các gói 75K/95K/150K,
thay vì tăng nhân tạo trọng số nhãn hiếm. Tiền dùng cùng thang số giá KIP trong
Excel; `DATA5`–`DATA50` trong dataset huấn luyện là các hồ sơ gói hiện tại giả
lập, chưa phải crosswalk được xác nhận với nhà mạng. Accuracy/F1 trên dữ liệu
này chỉ đo mức mô hình bắt chước luật sinh nhãn, không chứng minh chất lượng với
khách hàng thật. Lệnh huấn luyện sẽ thay model và metadata trong `artifacts/`,
nên lưu bản hiện tại trước khi chạy; dùng huấn luyện full, không dùng
`--incremental`.

### Luật nghiệp vụ và fallback khi thiếu dữ liệu

- Gói gợi ý phải đang hoạt động, có chu kỳ 30 ngày, giá cao hơn gói hiện tại,
  phù hợp thiết bị và không nằm trong danh sách vừa hủy/gói bị loại trừ.
- `/api/v1/predict` chấp nhận feature bị thiếu. Khi biết gói hiện tại, hệ thống
  dùng giá trị trung tính cho feature thiếu, vẫn chạy dự đoán/fallback theo
  catalog và đánh dấu `fallback_used`, `fallback_reason`; các lý do dựa trên
  feature thiếu sẽ không được dùng để khẳng định hành vi khách hàng.
- Khi không xác định được gói hiện tại, hệ thống trả tối đa 3 gói data tháng
  phổ thông, không gọi đó là upsell (`can_upsell=false`) và bật
  `requires_confirmation_before_register=true`. Cần xác nhận gói hiện tại và
  thiết bị trước khi đăng ký.
- Nếu không tìm thấy hồ sơ khách hàng cho `/recommend`, API vẫn trả `404`;
  fallback phổ thông dùng cho dự đoán không định danh qua `/predict` hoặc hồ sơ
  hiện có nhưng thiếu dữ liệu.

### Kiểm thử & Reset dữ liệu demo

```powershell
# Chạy kiểm thử tự động trên database tạm biệt lập (không ảnh hưởng DB vận hành)
.\.venv\Scripts\python.exe tests/test_api.py

# Reset database demo thủ công về trạng thái seed 100 khách hàng sạch
.\.venv\Scripts\python.exe scripts/reset_demo_db.py
```

> **Lưu ý khi triển khai trên Render Free**: Hệ thống tệp của Render Free là tạm thời (ephemeral). Khi service khởi động lại sau sleep hoặc redeploy, database SQLite sẽ tự động được tạo mới và seed lại 100 khách hàng sạch từ `data/seed_customers.json`; các giao dịch `/topup` và `/register` trước đó sẽ không được lưu lâu dài cho đến khi chuyển sang PostgreSQL hoặc gắn Persistent Disk. Xem chi tiết tại `docs/DEMO_DATA_GUIDE.md`.

## 3. Các Endpoint chính cho FE / Chatbot

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái server & model |
| `GET` | `/api/v1/model-info` | Xem độ chính xác (Accuracy, F1...) và Feature Importance |
| `GET` | `/api/v1/packages` | Danh sách 48 gói cước cùng trạng thái |
| `GET` | `/api/v1/customers` | Danh sách khách hàng mẫu để test |
| `GET` | `/api/v1/customers/{phone_or_id}` | Tra cứu chi tiết 1 khách hàng |
| `POST` | `/api/v1/recommend` | **FE/Chatbot gọi bằng `phone_number` hoặc `customer_id`** -> trả về gói gợi ý, lý do & `chatbot_message` |
| `POST` | `/api/v1/predict` | Dự đoán trực tiếp; hỗ trợ feature thiếu và gói hiện tại chưa xác định |
| `POST` | `/api/v1/register` | Nút **"Đăng ký ngay"** trên Chatbot/FE để nâng cấp gói cho khách hàng |
