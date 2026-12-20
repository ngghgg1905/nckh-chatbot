# Hướng dẫn Tích hợp Backend API cho Team Frontend / Chatbot

Tài liệu này giúp team Frontend (Flutter / Web / Chatbot) nắm rõ cách gọi API, cấu trúc dữ liệu JSON và cách xử lý giao diện theo từng trạng thái mà Backend trả về.

---

## 1. Thông tin kết nối & Tài liệu tương tác

- **Base URL (Local)**: `http://localhost:8000` (hoặc domain Render khi deploy).
- **CORS**: Cấu hình theo danh sách origin trong biến môi trường `ALLOWED_ORIGINS` (mặc định hỗ trợ `localhost:3000`, `localhost:5173`, `localhost:8000`).
- **Xác thực (`X-API-Key`)**:
  - Các endpoint **công khai** (không cần key): `GET /`, `GET /api/v1/health`, `GET /api/v1/model-info`, `GET /api/v1/packages`.
  - Các endpoint **bảo vệ** (bắt buộc header `X-API-Key`): `/api/v1/customers*`, `/api/v1/recommend`, `/api/v1/predict`, `/api/v1/topup`, `/api/v1/register`.
  - **Lưu ý bảo mật cho Frontend**: **Không** nhúng `API_KEY` trực tiếp vào mã nguồn Web/Flutter chạy phía client. Khi triển khai thật, Frontend nên gọi qua một **Backend Proxy / BFF** (Node/Next.js/Serverless Function) để server-to-server gắn header `X-API-Key` (hoặc tích hợp xác thực người dùng bằng JWT ở tầng BFF).
- **Swagger UI (Test & xem schema trực tiếp)**: `http://localhost:8000/docs` (nhấn nút **Authorize** để nhập `X-API-Key`).

### Khởi động Backend (nếu chạy trên máy cá nhân)
```powershell
$env:API_KEY = "dev-local-api-key"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 2. Luồng tích hợp chuẩn trên Giao diện Chatbot

Khi người dùng mở khung chat hoặc bắt đầu phiên tư vấn, FE chỉ cần gọi **1 API chính**: `POST /api/v1/recommend`, sau đó rẽ nhánh giao diện dựa vào trường `recommendation.action_type`:

| `action_type` | `pipeline_branch` | Ý nghĩa | Giao diện FE cần hiển thị |
|---|---|---|---|
| `"UPSELL"` | `"BRANCH_B_AI_UPSELL"` | Đủ điều kiện & có gói nâng cấp phù hợp | Hiển thị bong bóng chat `chatbot_message`, danh sách `reasons`, thẻ gói `recommended_package` và nút **"Đăng ký ngay"** (gọi `/register`). |
| `"TOPUP_OR_ADVANCE"` | `"BRANCH_A_LOW_BALANCE"` | Số dư không đủ mức tối thiểu để nâng cấp | Hiển thị `chatbot_message` mời nạp thẻ/ứng tiền và nút **"Nạp tiền"** (có thể test bằng `/topup`). |
| `"NONE"` | `"FAST_CHECK_STOP"` | Khách vừa đăng ký trong 24h hoặc nằm trong Blacklist | **Không hiển thị** popup/thẻ gợi ý Upsell để tránh làm phiền người dùng. |
| `"NONE"` | `"BRANCH_B_AI_UPSELL"` + `fallback_used: true` | Chưa xác định gói hiện tại; backend trả danh sách gói phổ thông tham khảo | Nếu `recommended_package` khác `null`, hiển thị thẻ tham khảo và `chatbot_message`; không hiển thị nút đăng ký cho đến khi xác nhận gói hiện tại và thiết bị. |

Khi `fallback_used: true`, FE không nên chỉ dựa vào `action_type` để quyết định
có hiển thị gói hay không. Hồ sơ thiếu feature có thể dùng giá trị trung tính;
nếu `recommended_package` tồn tại thì hiển thị như gợi ý tham khảo. Với trường
hợp chưa biết gói hiện tại, `can_upsell` vẫn là `false` có chủ ý và cần xác nhận
thông tin trước khi đăng ký.

---

## 3. Chi tiết các Endpoint cho FE

### 3.1. Gợi ý gói cước theo Số điện thoại / Mã KH (Endpoint chính)
- **URL**: `POST /api/v1/recommend`
- **Request Body** (truyền `phone_number`, `msisdn` hoặc `customer_id`):
```json
{
  "msisdn": "0901000005",
  "context": "Open_Chat"
}
```
- **Response mẫu (`200 OK` - Trường hợp `"UPSELL"`)**:
```json
{
  "context": "Open_Chat",
  "customer": {
    "customer_id": "KH0005",
    "phone_number": "0901000005",
    "full_name": "Hoàng Minh Anh",
    "current_package": "DATA10",
    "remaining_balance": 200000.0,
    "device_5g_support": 1
  },
  "recommendation": {
    "action_type": "UPSELL",
    "pipeline_branch": "BRANCH_B_AI_UPSELL",
    "fast_check_reason": null,
    "current_package": "DATA10",
    "recommended_package": {
      "package_code": "DATA20",
      "package_name": "Gói DATA20",
      "price_vnd": 150000,
      "data_gb": 20,
      "requires_5g": false,
      "probability": 0.8512,
      "similarity_score": 1.0,
      "matched_from_legacy": null,
      "affordable_now": true,
      "description": "20GB/tháng tốc độ cao, thoải mái xem phim và họp trực tuyến."
    },
    "alternative_packages": [],
    "filtered_out": [],
    "reasons": [
      "Gói hiện tại của bạn đã hết lưu lượng data tốc độ cao.",
      "Áp lực sử dụng data cao (gấp 2.2 lần định mức gói hiện tại)."
    ],
    "reason_details": [
      {
        "rule_id": "R_QUOTA_EXHAUSTED",
        "category": "DATA_USAGE",
        "title": "Đã hết data tốc độ cao",
        "detail": "Gói hiện tại của bạn đã hết lưu lượng data tốc độ cao.",
        "priority": 96
      },
      {
        "rule_id": "R_HIGH_DATA_PRESSURE",
        "category": "DATA_USAGE",
        "title": "Áp lực sử dụng data rất cao",
        "detail": "Áp lực sử dụng data cao (gấp 2.2 lần định mức gói hiện tại).",
        "priority": 92
      }
    ],
    "mapping_note": null,
    "chatbot_message": "Dựa trên thói quen sử dụng của bạn, hệ thống gợi ý nâng cấp từ DATA10 lên Gói DATA20 (20GB/tháng - 150,000đ)...",
    "can_upsell": true
  }
}
```
> **Mẹo cho FE**:
> - Nếu muốn hiển thị nhanh: dùng luôn `chatbot_message` và danh sách `reasons`.
> - Nếu muốn hiển thị dạng thẻ/badge đẹp hơn (hoặc gửi ngữ cảnh cho Gemini): dùng `reason_details` (có sẵn `category`: `DATA_USAGE`, `FINANCIAL`, `DEVICE_TECH`, `BEHAVIOR`, `PACKAGE_FIT`, `title` và `priority` đã sắp xếp giảm dần).

---

### 3.2. Đăng ký nâng cấp gói (Nút "Đăng ký ngay")
- **URL**: `POST /api/v1/register`
- **Request Body**:
```json
{
  "msisdn": "0901000005",
  "target_package": "DATA20"
}
```
- **Response mẫu (`200 OK`)**:
```json
{
  "success": true,
  "message": "Đăng ký thành công Gói DATA20 cho thuê bao 0901000005.",
  "customer_id": "KH0005",
  "phone_number": "0901000005",
  "previous_package": "DATA10",
  "new_package": "DATA20",
  "price_vnd": 150000,
  "remaining_balance": 50000.0
}
```
- **Lưu ý**: Sau khi đăng ký thành công, hệ thống tự động trừ `remaining_balance`, cập nhật `current_package`, tính lại `balance_to_price` và `data_pressure`, đồng thời ghi nhận `last_registered_at` (trong 24h tới nếu gọi lại `/recommend` sẽ trả về `action_type: "NONE"`, và gọi `/register` trực tiếp sẽ bị từ chối `400`). API `/register` cũng kiểm tra đầy đủ: gói đang hoạt động, không hạ gói, tương thích 4G/5G, không trùng gói vừa hủy (Rule 3), không thuộc Blacklist và thực thi giao dịch nguyên tử chống đăng ký trùng đồng thời.

---

### 3.3. Nạp tiền giả lập (Nút "Nạp tiền" hoặc dùng để demo)
- **URL**: `POST /api/v1/topup`
- **Request Body**:
```json
{
  "msisdn": "0901000001",
  "amount_vnd": 150000
}
```
- **Response (`200 OK`)**: Trả về `previous_balance`, `new_balance` và `last_topup_at`. Khi FE gọi lại `POST /api/v1/recommend` ngay sau đó, `chatbot_message` sẽ tự động mở đầu bằng `"Bạn vừa nạp tiền! ..."`.

---

### 3.4. Các Endpoint hỗ trợ & Tra cứu khác

| Method | Endpoint | Mục đích cho FE |
|---|---|---|
| `GET` | `/api/v1/customers?limit=20&offset=0` | Lấy danh sách khách hàng mẫu (`0901000001` – `0901000100`) để làm dropdown chọn user test trên UI. |
| `GET` | `/api/v1/customers/{phone_or_id}` | Xem thông tin chi tiết 1 thuê bao (số dư, gói đang dùng, máy 4G/5G...). |
| `GET` | `/api/v1/packages` | Lấy danh mục toàn bộ gói cước (`DATA5`, `DATA10`, `DATA20`, `DATA30`, `DATA50`, `DATA100`) để hiển thị bảng giá trong Chatbot. |
| `POST` | `/api/v1/predict` | Gửi trực tiếp 10 thông số hành vi (không cần tra cứu DB) — dùng cho màn hình Demo AI / Admin. |
| `GET` | `/api/v1/model-info` | Lấy thông số độ chính xác mô hình (Accuracy, F1, Feature Importance) để hiển thị trang thống kê nếu cần. |
| `GET` | `/api/v1/health` | Kiểm tra trạng thái server (`status: "ok"`). |

---

## 4. Xử lý lỗi HTTP chuẩn

| Mã lỗi | Nguyên nhân thường gặp | Cách FE xử lý |
|---|---|---|
| `400 Bad Request` | Thiếu `phone_number`/`msisdn`/`customer_id`, số dư không đủ khi gọi `/register`, hoặc gói chọn không hợp lệ (4G chọn 5G / hạ gói). | Hiển thị thông báo từ trường `detail` trong JSON trả về. |
| `401 Unauthorized` | Thiếu header `X-API-Key` khi gọi endpoint bảo vệ. | Kiểm tra cấu hình BFF/Proxy gắn header `X-API-Key`. |
| `403 Forbidden` | Giá trị `X-API-Key` không hợp lệ. | Kiểm tra lại khóa bí mật trên BFF/Proxy. |
| `404 Not Found` | Không tìm thấy số điện thoại hoặc mã khách hàng trong DB. | Báo thuê bao không tồn tại, gợi ý kiểm tra lại số. |
| `422 Unprocessable Entity` | Sai kiểu dữ liệu hoặc sai tên gói cước (`PackageCode`) trong JSON gửi lên. | Kiểm tra lại payload theo Swagger `/docs`. |
| `429 Too Many Requests` | Vượt giới hạn tần suất gọi API (`RATE_LIMIT` / `TRANSACTION_RATE_LIMIT`). | Đợi theo header `Retry-After` và thông báo người dùng thử lại sau. |
| `503 Service Unavailable` | Server chưa cấu hình `API_KEY`, model chưa sẵn sàng hoặc DB gặp lỗi. | Hiển thị trạng thái bảo trì tạm thời. |
