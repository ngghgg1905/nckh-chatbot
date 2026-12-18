# Telecom Upsell AI Backend (XGBoost + FastAPI)

Backend API cho đề tài NCKH 2026: **Gợi ý gói cước viễn thông (Upsell) bằng XGBoost & Business Rules Filtering**, sẵn sàng tích hợp với Chatbot / Frontend (Flutter, Web).

## 1. Cấu trúc thư mục

- `train_model.py`: Huấn luyện mô hình XGBoost trên `telecom_data_top10.csv` và xuất model + metrics vào `artifacts/`.
- `app/main.py`: FastAPI server với CORS mở cho FE và Swagger UI tại `/docs`.
- `app/model_service.py`: Nạp model XGBoost, dự đoán xác suất các gói cước.
- `app/business_rules.py`: Bộ lọc nghiệp vụ (Rule 1: chặn gói 5G cho máy 4G; Rule 2: chỉ gợi ý gói giá cao hơn gói hiện tại; Rule 3: loại gói vừa hủy tháng trước) và sinh lý do gợi ý + câu trả lời Chatbot.
- `app/customer_store.py`: Quản lý CSDL SQLite (`DB_PATH`, mặc định `artifacts/customers.db`) với WAL mode, timeout và giao dịch nguyên tử; tự động seed sạch 100 thuê bao từ `data/seed_customers.json` khi DB rỗng.
- `data/seed_customers.json`: Bộ dữ liệu seed sạch gồm 100 khách hàng (`KH0001`–`KH0100` / `0901000001`–`0901000100`) bao phủ đầy đủ các kịch bản FE/QA (chi tiết tại `docs/DEMO_DATA_GUIDE.md`).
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
| `GET` | `/api/v1/packages` | Danh sách gói cước (`DATA5` -> `DATA100`) |
| `GET` | `/api/v1/customers` | Danh sách khách hàng mẫu để test |
| `GET` | `/api/v1/customers/{phone_or_id}` | Tra cứu chi tiết 1 khách hàng |
| `POST` | `/api/v1/recommend` | **FE/Chatbot gọi bằng `phone_number` hoặc `customer_id`** -> trả về gói gợi ý, lý do & `chatbot_message` |
| `POST` | `/api/v1/predict` | Dự đoán trực tiếp bằng 10 features đầu vào |
| `POST` | `/api/v1/register` | Nút **"Đăng ký ngay"** trên Chatbot/FE để nâng cấp gói cho khách hàng |
