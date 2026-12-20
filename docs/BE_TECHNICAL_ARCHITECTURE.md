# Tài liệu Kỹ thuật Backend: Hệ thống AI Gợi ý Nâng cấp Gói cước Viễn thông (Upsell)

Tài liệu mô tả chi tiết công nghệ, kiến trúc, thuật toán XGBoost, luồng xử lý Pipeline và hệ thống luật nghiệp vụ (Business Rules) của phần Backend trong đề tài NCKH 2026.

---

## 1. Công nghệ & Thư viện sử dụng

| Thành phần | Công nghệ | Phiên bản / Vai trò |
|---|---|---|
| **Ngôn ngữ** | Python | `3.12.10` (cố định tại `.python-version`) |
| **Thuật toán AI** | `xgboost` (`XGBClassifier`) | Mô hình phân loại đa lớp (`multi:softprob`) dự đoán xác suất nâng cấp gói cước. |
| **Xử lý dữ liệu & Đánh giá** | `pandas`, `numpy`, `scikit-learn`, `joblib` | Tiền xử lý dữ liệu, chia tập Train/Val/Test phân tầng, tính Accuracy/Precision/Recall/F1, lưu/nạp model. |
| **Web API Framework** | `fastapi`, `uvicorn`, `pydantic` | Xây dựng REST API bất đồng bộ (`async/await`), validate dữ liệu, sinh tài liệu OpenAPI/Swagger (`/docs`). |
| **Lưu trữ dữ liệu mẫu** | `sqlite3` | Mô phỏng kho đặc trưng tĩnh (Feature Store) và trạng thái real-time (OCS) cho 100 thuê bao mẫu. |

---

## 2. Dữ liệu & Huấn luyện Mô hình AI (`train_model.py`)

### 2.1. Đặc trưng đầu vào (10 Features)
Model hiện được huấn luyện từ `data/telecom_upsell_synthetic_100k.csv` với
10 feature và nhãn `upsell_package` thuộc 7 lớp: `60K`, `75K`, `95K`, `120K`,
`150K`, `5G200`, `5G300`.

1. `current_package_encoded`: Mã hóa thứ tự của gói cước hiện tại.
2. `data_pressure`: Hệ số áp lực sử dụng data so với định mức gói hiện tại.
3. `device_5g_support`: Thiết bị có hỗ trợ 5G hay không (`0` hoặc `1`).
4. `max_data_day`: Lưu lượng sử dụng cao nhất trong một ngày (MB).
5. `price_sensitivity`: Chỉ số nhạy cảm về giá của khách hàng.
6. `topup_avg_amount`: Mức nạp tiền trung bình.
7. `promo_sms_open_rate`: Tỷ lệ mở tin nhắn khuyến mãi (`0.0` – `1.0`).
8. `balance_to_price`: Tỷ lệ số dư tài khoản / giá gói hiện tại.
9. `remaining_balance`: Số dư tài khoản hiện tại.
10. `age`: Độ tuổi khách hàng.

`current_package_encoded` là feature của model; tên `current_package` được dùng
cho giá trị gói đầu vào trước bước mã hóa. `current_price` không phải feature
đầu vào thứ 11 mà là biến trung gian được dùng để tính `balance_to_price` và
so sánh giá trong luật lọc gói.

### 2.2. Tối ưu tốc độ huấn luyện cho dữ liệu lớn
Để xử lý khi dữ liệu tăng lên hàng trăm nghìn hoặc hàng triệu dòng mà không tốn nhiều thời gian:
- **`tree_method="hist"` & `max_bin=256`**: Gom nhóm histogram giúp tăng tốc huấn luyện gấp nhiều lần so với `exact`.
- **Ép kiểu dữ liệu (`float64` $\rightarrow$ `float32`, `int64` $\rightarrow$ `int32`)**: Giảm một nửa bộ nhớ RAM và tăng tốc truy cập cache CPU.
- **Early Stopping (`early_stopping_rounds=25`)**: Dừng sớm khi `mlogloss` trên tập Validation không còn giảm.
- **Học tăng cường (`--incremental`)**: Hỗ trợ `xgb_model=base_booster` để train tiếp trên dữ liệu mới mà không cần train lại từ đầu.
- **Lấy mẫu phân tầng (`--sample-rows`)**: Hỗ trợ thử nghiệm nhanh trên tập con giữ nguyên phân phối lớp.

### 2.3. Kết quả đánh giá thực nghiệm
Chia dữ liệu phân tầng (`stratify=y`): **70% Train / 15% Validation / 15% Test**.
- **Thời gian train + đánh giá**: `1.17 giây`
- **Test Accuracy**: **`87.52%`** (vượt mục tiêu `> 80%` của đề tài)
- **Precision (weighted)**: `0.8750`
- **Recall (weighted)**: `0.8752`
- **F1-Score (weighted)**: `0.8744` (`macro`: `0.8579`)

---

## 3. Luồng hoạt động chi tiết (Pipeline Orchestration)

Luồng xử lý cho thuê bao đã có hồ sơ trong [app/pipeline.py](../app/pipeline.py) được thiết kế theo [Pipeline.txt](../Pipeline.txt):

1. **Tiếp nhận Request (`POST /api/v1/recommend`)**: Nhận `msisdn` (hoặc `phone_number`/`customer_id`) và `context` (VD: `"Open_Chat"`).
2. **Tầng kiểm tra nhanh — Fast Check Layer**:
   - Kiểm tra `is_blacklisted`: Nếu khách hàng từ chối nhận quảng cáo $\rightarrow$ dừng ngay (`FAST_CHECK_STOP`, `action_type: "NONE"`).
   - Kiểm tra `last_registered_at`: Nếu khách hàng vừa đăng ký gói trong vòng **24 giờ** $\rightarrow$ dừng ngay (`FAST_CHECK_STOP`, `action_type: "NONE"`).
3. **Thu thập dữ liệu bất đồng bộ — Async Data Gathering (`asyncio.gather`)**:
   - Đọc song song nhóm đặc trưng tĩnh (tuổi, trung bình nạp tiền, độ nhạy cảm giá...) và thông tin real-time OCS (`remaining_balance`, `remaining_data_mb`, `expiry_days`, `last_topup_at`).
4. **Phân nhánh logic — Logic Branching**:
   - Lọc trước các gói nâng cấp hợp lệ theo **Rule 0, 1, 2, 3, 5** (`get_eligible_upsell_packages`, bao gồm loại trừ `recently_cancelled_packages`).
   - Nếu **không còn gói nâng cấp hợp lệ nào** (VD: đang dùng `DATA100`, hoặc máy 4G đang dùng `DATA50`) $\rightarrow$ dừng sớm (`FAST_CHECK_STOP`, `action_type: "NONE"`), **không yêu cầu nạp tiền và không gọi AI**.
   - Tính `min_upsell_price` từ danh sách gói nâng cấp hợp lệ còn lại (với `DATA100 = 400,000đ` đồng bộ với dữ liệu nghiên cứu).
   - **Nhánh A (`BRANCH_A_LOW_BALANCE`)**: Nếu `remaining_balance < min_upsell_price` $\rightarrow$ **Không gọi mô hình AI**, chuyển sang trả lời theo luật mời **Nạp thẻ / Ứng tiền** (`action_type: "TOPUP_OR_ADVANCE"`).
   - **Nhánh B (`BRANCH_B_AI_UPSELL`)**: Nếu đủ tiền $\rightarrow$ Gộp dữ liệu tĩnh + số dư real-time, tính lại `balance_to_price = remaining_balance / current_price` rồi đưa vào mô hình XGBoost.
5. **Lọc nghiệp vụ, Ánh xạ gói & Giải thích (Business Rules & Enrichment)**:
   - Lọc qua 6 luật nghiệp vụ (Rule 0 – Rule 5), tự động ánh xạ gói cũ ngừng bán sang gói mới gần giống nhất, sinh danh sách lý do (`reasons`) và câu trả lời hoàn chỉnh cho Chatbot (`chatbot_message`).

### 3.1. Fallback khi thuê bao chưa có hồ sơ

`POST /api/v1/recommend` vẫn phục vụ được số điện thoại hoặc mã khách hàng không tìm thấy trong SQLite:

1. Request phải có ít nhất một định danh (`phone_number`, `msisdn` hoặc `customer_id`); thiếu tất cả trả `HTTP 400`.
2. Nếu tra cứu không có hồ sơ, endpoint gọi `predict_upsell_async({"current_package": None})` và trả `HTTP 200`, không trả `404`.
3. `model_service.py` nhận ra chưa có gói hiện tại và chuyển thẳng sang `_generic_fallback`; nhánh này **không chạy dự đoán XGBoost**, không cá nhân hóa và không tạo/cập nhật hồ sơ khách hàng.
4. Fallback lấy gói đang hoạt động trong danh sách phổ thông (`GENERIC_PACKAGE_CODES`), lọc gói chu kỳ 30 ngày và các gói bị loại trừ; sau đó sắp xếp theo giá tăng dần và trả tối đa 3 gói. Gói 5G chỉ được đưa vào nếu feature thiết bị xác nhận hỗ trợ 5G. Khi không có hồ sơ, mặc định không xác nhận hỗ trợ 5G.
5. Với catalog hiện tại, kết quả thường là `50K` làm `recommended_package`, kèm `60K` và `75K` trong `alternative_packages`. Các gói này là dữ liệu tham khảo; giá trị thay đổi theo catalog hoạt động.

Response có `customer: null`, `fallback_used: true`, `is_personalized: false`, `action_type: "NONE"`, `can_upsell: false` và `requires_confirmation_before_register: true`. FE có thể hiển thị các gói tham khảo nhưng không được xem đây là upsell đã xác minh hoặc tự động đăng ký gói. `pipeline_branch` hiện giữ nhãn tương thích `BRANCH_B_AI_UPSELL`; nhãn này không có nghĩa là XGBoost đã được chạy trong fallback.

Contract được định nghĩa tại [app/schemas.py](../app/schemas.py); endpoint ở [app/main.py](../app/main.py); chọn gói mặc định ở [app/model_service.py](../app/model_service.py). Test API bao phủ trường hợp số điện thoại chưa có hồ sơ trong [tests/test_api.py](../tests/test_api.py).

---

## 4. Hệ thống Business Rules & Ánh xạ gói gần giống nhất

Được cài đặt tại [app/business_rules.py](../app/business_rules.py):

### 4.1. Các luật lọc & tối ưu (Rule 0 – Rule 5)
- **Rule 0 (Active Catalog)**: Loại bỏ các gói có `is_active = False` hoặc nằm trong danh sách `deprecated_packages` (gói cũ đã ngừng kinh doanh).
- **Rule 1 (Tương thích 4G/5G)**: Chặn các gói yêu cầu 5G (`requires_5g = True`, như `DATA100`) nếu thiết bị chỉ hỗ trợ 4G (`device_5g_support == 0`).
- **Rule 2 (Nguyên tắc Upsell)**: Loại bỏ mọi gói có giá nhỏ hơn hoặc bằng gói hiện tại.
- **Rule 3 (Chống làm phiền)**: Loại bỏ các gói nằm trong `recently_cancelled_packages` (vừa hủy tháng trước).
- **Rule 4 (Affordability / Balance Fit)**: Đánh dấu `affordable_now = (remaining_balance >= price_vnd)` và chỉ cộng điểm ưu tiên cho các gói có xác suất dự đoán thực từ mô hình (`probability > 0`), tránh gói chưa huấn luyện (`DATA30`, `probability = 0.0`) vượt lên trước dự đoán AI ở nhánh thông thường.
- **Rule 5 (Price Sensitivity Guard)**: Dùng bảng phân cấp nghiệp vụ riêng `BUSINESS_TIER_ORDER` (`DATA5: 1.0`, `DATA10: 2.0`, `DATA20: 3.0`, `DATA30: 3.5`, `DATA50: 4.0`, `DATA100: 5.0`, tách biệt với `PACKAGE_ORDER` của model) để nếu `price_sensitivity >= 1.2` và `data_pressure < 3.0`, chặn nhảy quá 2 bậc mà không làm sai lệch khoảng cách giữa `DATA10` và `DATA50`.

### 4.2. Thuật toán ánh xạ gói cũ sang gói mới gần giống nhất
Khi gói mục tiêu `ideal_target` mà XGBoost dự đoán (từ dữ liệu lịch sử cũ) bị ngừng kinh doanh hoặc bị chặn bởi luật nghiệp vụ, hệ thống duyệt toàn bộ **danh mục gói đang hoạt động hợp lệ** trong `PACKAGE_CATALOG` (bao gồm cả gói mới chưa từng xuất hiện trong tập train như `DATA30`) và tính điểm tương đồng `similarity_score`:

$$\text{distance}(p, p^*) = 0.50 \cdot \frac{|p.\text{price} - p^*.\text{price}|}{p^*.\text{price}} + 0.35 \cdot \frac{|p.\text{data\_gb} - p^*.\text{data\_gb}|}{p^*.\text{data\_gb}} + 0.15 \cdot \mathbb{1}[p.\text{5G} \neq p^*.\text{5G}]$$

Gói có `similarity_score` cao nhất sẽ được chọn làm gói thay thế, giữ nguyên `probability` gốc từ mô hình (`0.0` đối với `DATA30`, không sao chép xác suất gói cũ), đồng thời trả về `matched_from_legacy` và `mapping_note` giải thích minh bạch.

### 4.3. Rule-based Reason Engine (Luật sinh lý do chọn gói)
Hàm `generate_reasons` trong [app/business_rules.py](../app/business_rules.py) đánh giá các luật giải thích có cấu trúc (`ReasonDetail`: `rule_id`, `category`, `title`, `detail`, `priority`) và sắp xếp theo `priority` giảm dần:
- **Nhóm `DATA_USAGE`**: `R_QUOTA_EXHAUSTED` (hết data, `96`), `R_HIGH_DATA_PRESSURE` (`92`), `R_MODERATE_DATA_PRESSURE` (`84`), `R_EXPIRING_SOON` (sắp hết hạn $\le 3$ ngày, `82`), `R_PEAK_DAY_USAGE` (`80`).
- **Nhóm `FINANCIAL`**: `R_RECENT_TOPUP` (vừa nạp tiền trong 30 phút, `98`), `R_SUFFICIENT_BALANCE` (đủ số dư nâng cấp ngay, `88`), `R_TOPUP_CAPACITY` (`75`), `R_PRICE_SENSITIVE_FIT` (mức tăng giá phù hợp người nhạy cảm giá, `72`), và `R_LOW_BALANCE` / `R_TOPUP_REQUIRED` (khi rơi vào Nhánh A).
- **Nhóm `DEVICE_TECH` & `PACKAGE_FIT`**: `R_5G_DEVICE_FIT` (`85`), `R_VALUE_UPGRADE` (so sánh đơn giá VNĐ/GB giảm hơn so với gói cũ, `78`), `R_LEGACY_MAPPING` (`70`), `R_AI_CONFIDENCE` (`65`).
- **Nhóm `BEHAVIOR`**: `R_PROMO_ENGAGEMENT` (`60`).

2 lý do có `priority` cao nhất sẽ được tự động ghép vào `chatbot_message` để Chatbot tư vấn thuyết phục ngay.

---

## 5. Cấu trúc mã nguồn & Kiểm thử

```text
nckh-chatbot\
├── data\
│   ├── telecom_upsell_synthetic_100k.csv # Dữ liệu train (10 features + 1 target)
│   └── seed_customers.json         # Hồ sơ seed cho môi trường demo
├── train_model.py                  # Script huấn luyện & đánh giá XGBoost
├── requirements.txt                # Danh sách thư viện Python
├── artifacts/
│   ├── xgb_upsell_model.joblib     # Model XGBoost + LabelEncoder
│   ├── metadata.json               # Metrics đánh giá & Feature Importances
│   └── customers.db                # SQLite DB mẫu (100 thuê bao)
├── app/
│   ├── main.py                     # FastAPI server & REST endpoints
│   ├── pipeline.py                 # Điều phối luồng Async (Fast Check -> Branch A/B)
│   ├── model_service.py            # Nạp model & chạy suy luận XGBoost
│   ├── business_rules.py           # Rule 0–5, Closest Package Matching & Reason Generator
│   ├── customer_store.py           # Thao tác SQLite (tra cứu, topup, register)
│   ├── package_store.py            # Đọc danh mục gói và thao tác catalog SQLite
│   ├── config.py                   # Danh mục gói cước (PACKAGE_CATALOG) & đường dẫn
│   └── schemas.py                  # Pydantic Request/Response models
├── docs/
│   ├── FE_INTEGRATION_GUIDE.md     # Tài liệu tích hợp cho team Frontend
│   └── BE_TECHNICAL_ARCHITECTURE.md# Tài liệu kỹ thuật chi tiết Backend
└── tests/
    └── test_api.py                 # Bộ kiểm thử End-to-End toàn bộ API & kịch bản
```

### Kiểm thử tự động
Chạy bộ kiểm thử E2E (tự động khởi động server trên DB tạm, kiểm thử Auth `X-API-Key` & fail-closed, CORS, Rate Limit `429`, Root/Health, Branch A/B, Topup, Register, đồng thời, Cooldown 24h, Rule 0–5, Legacy Mapping và kiểm tra log sạch):
```powershell
.\.venv\Scripts\python.exe tests\test_api.py
```

---

## 6. Bảo mật, CORS, Rate Limiting, Xử lý bất đồng bộ & Logging

- **Phân loại API**:
  - *Công khai*: `GET /`, `GET /docs`, `GET /openapi.json`, `GET /api/v1/health` (kiểm tra cả model & kết nối SQLite), `GET /api/v1/model-info`, `GET /api/v1/packages`.
  - *Bảo vệ bằng `X-API-Key`*: `GET /api/v1/customers`, `GET /api/v1/customers/{identifier}`, `POST /api/v1/predict`, `POST /api/v1/recommend`, `POST /api/v1/topup`, `POST /api/v1/register`. Nếu `API_KEY` chưa được thiết lập trên môi trường, server **fail-closed** (`HTTP 503`), không tự động bỏ qua kiểm tra bảo mật.
- **CORS**: Đọc từ `ALLOWED_ORIGINS` (loại bỏ `*`), đặt `allow_credentials=False`, chỉ cho phép `GET, POST, OPTIONS` và các header `Content-Type, X-API-Key, X-Request-ID`.
- **Rate Limiting**: In-memory sliding window (`RATE_LIMIT` mặc định `60/minute` cho `/recommend`, `/predict`; `TRANSACTION_RATE_LIMIT` mặc định `20/minute` cho `/topup`, `/register`), trả `HTTP 429` kèm header `Retry-After`. *Giới hạn*: lưu trong RAM tiến trình nên phù hợp với mô hình 1 worker trên Render Free; khi mở rộng đa worker cần chuyển sang Redis.
- **Bất đồng bộ & Hiệu năng**: SQLite I/O trong `/recommend` và suy luận XGBoost trong `/predict`, `/recommend` được đẩy khỏi event loop bằng `asyncio.to_thread`, giới hạn đồng thời qua `asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)` và cố định `XGBOOST_NTHREAD=2` để kiểm soát RAM trên Render Free.
- **Structured Logging**: Ghi ra `stdout` kèm `X-Request-ID`, `method`, template `path` (ẩn số điện thoại/ID khách hàng trong URL), `status`, `duration_ms`. Không ghi API key, payload nhạy cảm hay stack trace trả về client.
