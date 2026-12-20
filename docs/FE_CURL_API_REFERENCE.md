# cURL API Reference cho Frontend (Production)

Tài liệu này dùng API đang deploy tại domain của ứng dụng, không dùng localhost
hay domain Render cũ.

- **Base URL**: `https://chatbotvienthongai.ooguy.com`
- **Swagger UI**: https://chatbotvienthongai.ooguy.com/docs
- **OpenAPI JSON**: https://chatbotvienthongai.ooguy.com/openapi.json

Các lệnh bên dưới dùng cú pháp PowerShell trên Windows (`curl.exe`). Các API
upsell, catalog và health hiện không yêu cầu `X-API-Key`. API tài khoản cần
Bearer token sau khi xác thực OTP.

> **Cảnh báo dữ liệu popup:** Tại thời điểm kiểm tra production, `GET
> /api/v1/packages` trả gói `95K` là `95.000 KIP / 40GB`, nhưng
> `GET /api/v1/upsell/predict?phone=0901000001` trả `current_plan` là
> `100.000 VND / 10GB` và `saving_per_month_vnd: 430000`. Số liệu này không khớp
> catalog (95K lên 120K là tăng 25.000 KIP/tháng, không phải tiết kiệm 430.000).
> FE không nên hiển thị giá trị tiết kiệm hoặc chi tiết gói hiện tại từ endpoint
> popup cho đến khi dữ liệu backend được đồng bộ. Dùng `POST /api/v1/recommend`
> để lấy kết quả gợi ý và `GET /api/v1/packages` để tra chi tiết gói theo mã.

---

## 1. Kiểm tra API đang hoạt động

```powershell
curl.exe -i "https://chatbotvienthongai.ooguy.com/health"
```

`/health` là đường dẫn health check trên production. Không dùng
`/api/v1/health` cho domain này.

## 2. Lấy catalog gói đang hoạt động

```powershell
curl.exe -G "https://chatbotvienthongai.ooguy.com/api/v1/packages" `
  --data-urlencode "status=ACTIVE"
```

Có thể lọc thêm bằng `product_line` hoặc `cycle_group`. Mỗi phần tử trong
`packages` có các trường như `code`, `name`, `price_kip`, `price_display`,
`cycle_days`, `data_limit_gb`, `product_line`, `status`.

Tra thông tin gói `95K` trong PowerShell:

```powershell
$catalog = Invoke-RestMethod `
  -Uri "https://chatbotvienthongai.ooguy.com/api/v1/packages?status=ACTIVE"
$catalog.packages |
  Where-Object { $_.code -eq "95K" } |
  Select-Object code, name, price_kip, price_display, data_limit_gb, cycle_days
```

## 3. API gợi ý gói cho khách hàng (khuyến nghị FE dùng)

Gửi số điện thoại hoặc mã khách hàng; backend tự tra hồ sơ và feature.
`context` là tùy chọn, mặc định `Open_Chat`.

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/recommend" `
  -H "Content-Type: application/json" `
  -d '{"msisdn":"0901000001","context":"Open_Chat"}'
```

Có thể thay `msisdn` bằng `phone_number` hoặc `customer_id`.

Nếu số điện thoại không có trong hồ sơ backend, endpoint vẫn trả HTTP `200` và
tối đa 3 gói phổ thông để tham khảo. Khi đó `customer` là `null`,
`fallback_used` là `true`, `is_personalized` là `false`, `action_type` là
`NONE`, `can_upsell` là `false` và cần xác nhận trước khi đăng ký. FE vẫn nên
hiển thị gói nếu `recommended_package` khác `null`; không hiện nút đăng ký.
Hành vi này có hiệu lực trên production sau khi thay đổi backend được merge và
deploy; bản production hiện tại có thể vẫn trả `404`.

Ví dụ số chưa có trong 100 khách seed:

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/recommend" `
  -H "Content-Type: application/json" `
  -d '{"msisdn":"0999999999","context":"Open_Chat"}'
```

Kết quả mong đợi sau khi deploy: `customer: null`, gợi ý mặc định `50K`, các
lựa chọn thay thế và `requires_confirmation_before_register: true`. Đây là gợi
ý phổ thông, không phải gói upsell đã xác minh cho thuê bao.

Các trường FE thường dùng:

- `customer.current_package`: mã gói hiện tại từ hồ sơ backend.
- `recommendation.current_package`: mã gói được dùng khi tạo gợi ý.
- `recommendation.recommended_package`: gói gợi ý, gồm `package_code`,
  `package_name`, `price_vnd`, `data_gb`, `price_display` và `product_line`.
- `recommendation.alternative_packages`: gói thay thế.
- `recommendation.action_type`, `pipeline_branch`, `chatbot_message`,
  `reasons`: trạng thái và nội dung tư vấn.

Ví dụ response rút gọn:

```json
{
  "customer": {
    "phone_number": "0901000001",
    "current_package": "95K",
    "remaining_balance": 140600.0
  },
  "recommendation": {
    "action_type": "UPSELL",
    "pipeline_branch": "BRANCH_B_AI_UPSELL",
    "current_package": "95K",
    "recommended_package": {
      "package_code": "120K",
      "package_name": "Gói Data Chu kỳ Tháng (30 ngày)",
      "price_vnd": 120000,
      "data_gb": 55.0,
      "price_display": "120,000 KIP / 30 ngày",
      "product_line": "Gói Data Chu kỳ Tháng (30 ngày)"
    },
    "can_upsell": true
  },
  "model_source": "render_recommend_api"
}
```

Response đầy đủ có thể có thêm các trường giải thích và lọc gói. Dùng mã gói
trong response để tra catalog; không đổi mã gói hiện tại sang mã legacy như
`DATA10` để hiển thị.

## 4. API dự đoán dạng popup

Endpoint này nhận số điện thoại qua query string:

```powershell
curl.exe -G "https://chatbotvienthongai.ooguy.com/api/v1/upsell/predict" `
  --data-urlencode "phone=0901000001" `
  --data-urlencode "context=Open_Chat"
```

Response gồm `should_show_popup`, `current_plan`, `recommended_plan`,
`saving_per_month_vnd`, `saving_display`, `reasoning` và metadata pipeline.
Lưu ý cảnh báo ở đầu tài liệu: production hiện trả chi tiết `current_plan` và
`saving_per_month_vnd` không khớp catalog cho khách `0901000001`. Trong lúc chờ
backend sửa endpoint này, FE nên lấy dữ liệu gợi ý từ `/api/v1/recommend` và
đối chiếu tên/giá/dung lượng bằng `/api/v1/packages`.

## 5. Chatbot

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/chat" `
  -H "Content-Type: application/json" `
  -d '{"question":"Tư vấn gói data phù hợp","user_phone":"0901000001"}'
```

`session_id` là tùy chọn; có thể gửi lại `session_id` nhận được để tiếp tục
phiên chat. Response có thể gồm `message`, `suggested_packages`, `action`,
`policy_citations` và `sources`. Khi gọi thay mặt user đã đăng nhập, gửi thêm
`Authorization: Bearer <TOKEN>`.

## 6. Xác thực OTP và hồ sơ tài khoản

### Gửi OTP

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/auth/send-otp" `
  -H "Content-Type: application/json" `
  -d '{"phone_number":"0901000001"}'
```

### Xác minh OTP

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/auth/verify-otp" `
  -H "Content-Type: application/json" `
  -d '{"phone_number":"0901000001","otp_code":"<OTP_NHAN_DUOC>"}'
```

Response thành công chứa `token`. Không ghi token thật vào source code hoặc tài
liệu chia sẻ.

### Lấy hồ sơ đã đăng nhập

```powershell
curl.exe "https://chatbotvienthongai.ooguy.com/api/v1/user/me" `
  -H "Authorization: Bearer <TOKEN>"
```

## 7. Nạp tiền và đăng ký gói cho tài khoản

Các thao tác này dùng Bearer token của user đã đăng nhập.

### Nạp tiền

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/user/topup" `
  -H "Authorization: Bearer <TOKEN>" `
  -H "Content-Type: application/json" `
  -d '{"amount_vnd":50000,"channel":"TopupGateway","note":"Test FE"}'
```

### Đăng ký gói

```powershell
curl.exe -X POST "https://chatbotvienthongai.ooguy.com/api/v1/packages/subscribe" `
  -H "Authorization: Bearer <TOKEN>" `
  -H "Content-Type: application/json" `
  -d '{"package_code":"120K","channel":"Chatbot"}'
```

Không gọi đăng ký tự động chỉ dựa trên gói gợi ý; chỉ gửi request sau khi user
xác nhận.

## 8. Các endpoint cũ không thuộc API production hiện tại

Các đường dẫn sau trong tài liệu cũ không xuất hiện trong OpenAPI của domain
production này: `/api/v1/model-info`, `/api/v1/customers`,
`/api/v1/topup`, `/api/v1/register`, `/api/v1/predict`,
`/api/v1/health`. Dùng các endpoint production được liệt kê ở trên; riêng health
check là `/health`.

## 9. Mã lỗi thường gặp

| HTTP | Ý nghĩa | FE xử lý |
|---|---|---|
| `401` / `403` | Thiếu hoặc token không hợp lệ ở endpoint tài khoản | Yêu cầu đăng nhập lại; không retry liên tục |
| `404` | Không tìm thấy tài nguyên ở endpoint yêu cầu hồ sơ cụ thể | Hiển thị thông báo phù hợp. `POST /api/v1/recommend` không trả 404 chỉ vì thuê bao chưa có hồ sơ; endpoint dùng fallback gói phổ thông. |
| `422` | Body hoặc query sai định dạng | Kiểm tra schema trên `/openapi.json` |
| `5xx` | Lỗi dịch vụ | Hiển thị lỗi tạm thời; ghi nhận request/trace ID nếu response có |

## 10. Mở OpenAPI trong Postman

Import URL:

```text
https://chatbotvienthongai.ooguy.com/openapi.json
```

Đây là OpenAPI của dịch vụ production hiện tại.
