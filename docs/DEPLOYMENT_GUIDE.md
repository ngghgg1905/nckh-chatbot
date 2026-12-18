# Hướng dẫn Triển khai Backend lên Render Free (`nckh-chatbot`)

Tài liệu này hướng dẫn từng bước đưa repository độc lập `nckh-chatbot` lên GitHub (riêng tư) và triển khai dịch vụ web FastAPI + XGBoost lên **Render Free** bằng **Render Blueprint (`render.yaml`)**.

---

## 1. Chuẩn bị trước khi triển khai

Đảm bảo thư mục `nckh-chatbot` chứa đầy đủ các tệp bắt buộc:
- Mã nguồn: `app/`, `scripts/`, `tests/`
- Artifacts mô hình: `artifacts/xgb_upsell_model.joblib`, `artifacts/metadata.json`
- Dữ liệu seed 100 khách hàng: `data/seed_customers.json`
- Cấu hình triển khai & môi trường: `render.yaml`, `.python-version` (`3.12.10`), `requirements.txt`, `.env.example`, `.gitignore`
- **Không** commit `.env`, `.venv/`, `artifacts/customers.db`, `telecom_data_top10.csv` hay file log/backup.

---

## 2. Tạo Repository GitHub riêng tư & Push mã nguồn

1. Đăng nhập GitHub → chọn **New repository**:
   - **Repository name**: `nckh-chatbot`
   - **Visibility**: chọn **Private** (riêng tư)
   - Không tích chọn *Add a README file* hoặc *.gitignore* (vì dự án đã có sẵn).
2. Tại thư mục `nckh-chatbot` trên máy local, khởi tạo Git và kiểm tra danh sách file trước khi push:

```powershell
cd c:\Users\Admin\Downloads\Nckh\Nckh\nckh-chatbot

git init
git branch -M main

# Kiểm tra kỹ danh sách file sẽ được commit (đảm bảo không có .env, .venv, customers.db)
git status

git add .
git commit -m "Prepare standalone nckh-chatbot backend for Render deployment"

git remote add origin https://github.com/<USERNAME>/nckh-chatbot.git
git push -u origin main
```

---

## 3. Kết nối GitHub & Triển khai bằng Render Blueprint

1. Đăng nhập [Render Dashboard](https://dashboard.render.com/).
2. Chọn **New +** → **Blueprint**.
3. Kết nối tài khoản GitHub (cấp quyền truy cập cho repo riêng tư `nckh-chatbot`) và chọn repository `nckh-chatbot` (nhánh `main`).
4. Render sẽ tự động đọc file `render.yaml` ở thư mục gốc repository với các thông số:
   - **Service Name**: `nckh-chatbot` (`web`, `runtime: python`, `plan: free`)
   - **Python Version**: tự động nhận `3.12.10` từ `.python-version`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - **Health Check Path**: `/api/v1/health`

---

## 4. Nhập các biến môi trường bảo mật (`sync: false`)

Trong màn hình tạo Blueprint (hoặc sau đó tại **Service → Environment**), Render sẽ yêu cầu nhập 2 biến có `sync: false`:

| Biến môi trường | Giá trị cần nhập | Lưu ý bảo mật |
|---|---|---|
| `API_KEY` | Chuỗi bí mật ngẫu nhiên dài ≥ 32 ký tự (VD sinh bằng `python -c "import secrets; print(secrets.token_urlsafe(32))"`) | **Không** chia sẻ công khai, **không** đưa vào mã Frontend trình duyệt. Nếu bỏ trống, server sẽ fail-closed (`HTTP 503`). |
| `ALLOWED_ORIGINS` | Domain Frontend thực tế, phân tách bằng dấu phẩy (VD: `https://my-chatbot-fe.vercel.app`) | Không có dấu `/` cuối URL, không dùng `*`. |

Các biến còn lại (`APP_ENV=production`, `DB_PATH=artifacts/customers.db`, `LOG_LEVEL=INFO`, `RATE_LIMIT=60/minute`, `TRANSACTION_RATE_LIMIT=20/minute`, `MAX_CONCURRENT_INFERENCE=2`, `XGBOOST_NTHREAD=2`) được tự động đồng bộ từ `render.yaml`.

Nhấn **Apply** để bắt đầu quá trình build và khởi chạy.

---

## 5. Kiểm tra Build Logs & Runtime Logs

1. Vào mục **Events / Logs** trên Render Dashboard:
   - **Build Logs**: Xác nhận Render dùng Python `3.12.10` và cài đặt thành công `requirements.txt` không có lỗi xung đột.
   - **Runtime Logs**: Xác nhận xuất hiện các dòng log chuẩn hóa:
     - `Starting Telecom Upsell AI API (env=production)`
     - `Database initialized successfully (customers=100)`
     - `XGBoost model loaded (classes=4, nthread=2, max_concurrent_inference=2)`
     - **Không** có cảnh báo `InconsistentVersionWarning`, **không** lộ `API_KEY` hay SĐT khách hàng.

---

## 6. Kiểm thử Swagger UI & API Online

Giả sử URL Render là `https://nckh-chatbot.onrender.com`:

1. **Kiểm tra công khai (không cần API key)**:
   - Mở trình duyệt tới `https://nckh-chatbot.onrender.com/` → trả `{"service": "Telecom Upsell AI API", "status": "ok", ...}`.
   - Mở `https://nckh-chatbot.onrender.com/api/v1/health` → trả `HTTP 200` với `model_loaded: true`, `database_ok: true`.
   - Mở `https://nckh-chatbot.onrender.com/docs` → giao diện Swagger UI hiển thị đầy đủ 10 endpoints.
   - Kiểm tra `GET /api/v1/model-info` và `GET /api/v1/packages` (`DATA100 = 400000`).
2. **Kiểm tra API bảo vệ (có `X-API-Key`)**:
   - Trong Swagger UI, nhấn nút **Authorize**, nhập giá trị `API_KEY` đã cấu hình trên Render.
   - Gọi `GET /api/v1/customers?limit=10` → `200 OK` (nếu bỏ key phải trả `401 Unauthorized`).
   - Gọi `POST /api/v1/recommend` với `{"msisdn": "0901000005", "context": "Open_Chat"}` → `200 OK`, `BRANCH_B_AI_UPSELL`.
   - Gọi `POST /api/v1/recommend` với `{"customer_id": "KH0095"}` → `FAST_CHECK_STOP` (Blacklist).

---

## 7. Xử lý lỗi thường gặp

| Triệu chứng / Mã lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `HTTP 503` trên endpoint bảo vệ | Chưa nhập biến môi trường `API_KEY` trên Render | Vào **Environment** → thêm `API_KEY` → **Save Changes** (Render tự redeploy). |
| `HTTP 401` / `403` | Thiếu hoặc sai header `X-API-Key` | Kiểm tra lại giá trị `X-API-Key` gửi từ BFF/Proxy hoặc Swagger Authorize. |
| Lỗi CORS trên trình duyệt | Domain Frontend chưa có trong `ALLOWED_ORIGINS` | Thêm chính xác origin (gồm `https://`, không có `/` cuối) vào `ALLOWED_ORIGINS`. |
| `HTTP 429 Too Many Requests` | Vượt ngưỡng `RATE_LIMIT` hoặc `TRANSACTION_RATE_LIMIT` | Đợi theo header `Retry-After` hoặc điều chỉnh biến môi trường tương ứng. |
| Service phản hồi chậm lần đầu (~30–50s) | Render Free tự sleep sau 15 phút không có traffic (Cold Start) | Bình thường trên gói Free; sau cold start tốc độ phản hồi ~10–30 ms. |
| Dữ liệu `/topup`, `/register` bị reset sau khi sleep | Hệ thống tệp Render Free là tạm thời (ephemeral) | Tự động seed lại 100 khách sạch từ `data/seed_customers.json`; để lưu lâu dài cần chuyển sang PostgreSQL hoặc Persistent Disk. |

---

## 8. Redeploy & Rollback phiên bản

- **Redeploy tự động**: Mỗi khi push commit mới lên nhánh `main` của GitHub, Render tự động build và deploy lại.
- **Redeploy thủ công**: Tại Render Dashboard → **Manual Deploy** → chọn **Deploy latest commit** (hoặc **Clear build cache & deploy** khi thay đổi `requirements.txt`).
- **Rollback nhanh**: Tại tab **Events** của service trên Render → tìm bản deploy ổn định trước đó → nhấn **Rollback to this deploy**.
