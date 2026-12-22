# BỐ CỤC CHI TIẾT BÁO CÁO NCKH: XÂY DỰNG MÔ HÌNH MACHINE LEARNING VÀ HỆ THỐNG BACKEND

> **Tài liệu tham chiếu bố cục tổng thể:** [bo_cuc_bao_cao_NCKH_chatbot_goi_cuoc.md](file:///d:/nckh-chatbot/docs/bo_cuc_bao_cao_NCKH_chatbot_goi_cuoc.md)  
> **Phạm vi:** Tài liệu này chi tiết hóa **Chương 4** của bố cục tổng thể thành **2 phần chuyên sâu độc lập** (có thể giữ thành **Chương 4A & Chương 4B** hoặc tách thành **Chương 4 & Chương 5** tùy theo cấu trúc cuối cùng của nhóm):
> - **Chương/Phần I – Xây dựng và Huấn luyện Mô hình Machine Learning** (tương ứng mục `4.1` – `4.6`).
> - **Chương/Phần II – Thiết kế và Triển khai Hệ thống Backend** (tương ứng mục `4.7` – `4.9`).
>
> **Nguyên tắc biên soạn:** Mọi số liệu, công thức, siêu tham số, luật nghiệp vụ và cơ chế kiến trúc dưới đây đều được trích xuất trực tiếp từ mã nguồn thực tế của dự án (`scripts/generate_upsell_dataset.py`, `train_model.py`, `artifacts/metadata.json`, `app/*`, `tests/test_api.py`).

---

# PHẦN I (CHƯƠNG 4A). XÂY DỰNG VÀ HUẤN LUYỆN MÔ HÌNH MACHINE LEARNING DỰ ĐOÁN NÂNG CẤP GÓI CƯỚC

## 4.1. Tổng quan quy trình và Phát biểu bài toán

### 4.1.1. Phát biểu bài toán dưới góc độ học máy
Bài toán gợi ý nâng cấp gói cước viễn thông (Telecom Upsell Recommendation) được mô hình hóa thành bài toán **Phân lớp đa lớp có giám sát (Supervised Multi-class Classification)** trên dữ liệu bảng (Tabular Data):

$$\hat{y} = \arg\max_{c \in \mathcal{C}} P(Y = c \mid \mathbf{x}; \Theta)$$

Trong đó:
- $\mathbf{x} \in \mathbb{R}^{10}$ là véc-tơ đặc trưng mô tả trạng thái sử dụng, năng lực tài chính, thiết bị và nhân khẩu học của thuê bao.
- $\mathcal{C} = \{\text{60K}, \text{75K}, \text{95K}, \text{120K}, \text{150K}, \text{5G200}, \text{5G300}\}$ là tập $K = 7$ lớp gói cước nâng cấp mục tiêu.
- $\Theta$ là tập tham số của mô hình học máy tối ưu hóa phân phối xác suất hậu nghiệm $P(Y = c \mid \mathbf{x})$.

### 4.1.2. Quy trình tổng thể (End-to-End ML Pipeline)
Quy trình triển khai trong mã nguồn gồm 5 giai đoạn khép kín:
1. **Sinh dữ liệu mô phỏng có kiểm soát:** `scripts/generate_upsell_dataset.py` tạo `100.000` bản ghi chuẩn hóa theo đơn vị tiền tệ KIP (`data/telecom_upsell_synthetic_100k.csv`).
2. **Tiền xử lý & tối ưu bộ nhớ:** Ánh xạ thứ bậc gói hiện tại (`PACKAGE_ORDER`), mã hóa nhãn mục tiêu (`LabelEncoder`), ép kiểu `float32`/`int32`.
3. **Phân chia dữ liệu phân tầng (Stratified Split):** Chia tỷ lệ `70% / 15% / 15%` cho Train / Validation / Test.
4. **Huấn luyện & Dừng sớm:** Huấn luyện `XGBClassifier` với thuật toán `hist` và `early_stopping_rounds=25` trên tập Validation.
5. **Đánh giá & Đóng gói tạo tác:** Xuất báo cáo chỉ số (`artifacts/metadata.json`) và đóng gói mô hình (`artifacts/xgb_upsell_model.joblib`) phục vụ Backend.

```mermaid
flowchart LR
    A["Danh mục gói<br/>data/packages.json"] --> B["Sinh dữ liệu 100k mẫu<br/>generate_upsell_dataset.py<br/>(seed=20261220)"]
    B --> C["Tiền xử lý & Ép kiểu<br/>PACKAGE_ORDER + float32/int32<br/>+ LabelEncoder"]
    C --> D["Stratified Split<br/>70% Train (70k)<br/>15% Val (15k)<br/>15% Test (15k)"]
    D --> E["Huấn luyện XGBClassifier<br/>tree_method=hist, max_bin=256<br/>early_stopping=25"]
    E --> F["Đánh giá trên Test Set<br/>Accuracy, Precision, Recall, F1"]
    E --> G["Đóng gói Artifact<br/>xgb_upsell_model.joblib<br/>metadata.json"]
```

---

## 4.2. Thiết kế dữ liệu mô phỏng và Tiền xử lý dữ liệu

### 4.2.1. Đặc tả 10 đặc trưng đầu vào (`FEATURE_COLUMNS`)
Trong `train_model.py` và `scripts/generate_upsell_dataset.py`, mỗi thuê bao được biểu diễn bằng 10 đặc trưng thuộc 4 nhóm:

| Nhóm đặc trưng | Tên biến (`FEATURE_COLUMNS`) | Kiểu dữ liệu (sau ép kiểu) | Cơ chế hình thành / Ý nghĩa viễn thông |
|---|---|---|---|
| **Gói & Thiết bị** | `current_package_encoded` | `int32` | Mã hóa thứ bậc gói hiện tại qua `PACKAGE_ORDER`: `DATA5`→1, `DATA10`→2, `DATA20`→3, `DATA30`→4, `DATA50`→5, `DATA100`→6. |
| **Gói & Thiết bị** | `device_5g_support` | `int32` | Nhị phân `{0, 1}`. Các gói `DATA20/30/50` mặc định là `1`; các gói thấp hơn lấy mẫu Bernoulli ($p = 0.48$). |
| **Áp lực Data** | `data_pressure` | `float32` | Tỷ lệ áp lực sử dụng data so với định mức gói. Lấy mẫu theo 4 tầng (`low`: $[0.35, 0.9]$, `normal`: $[0.9, 1.5]$, `high`: $[1.5, 4.0]$, `very_high`: $[4.0, 10.0]$) nhân nhiễu $\text{LogNormal}(0, 0.12)$. |
| **Áp lực Data** | `max_data_day` | `float32` | Lưu lượng ngày cao điểm (MB/ngày), tỷ lệ thuận với `current_data_gb` và `data_pressure`, chặn trong khoảng $[100.0,\; 40000.0]$. |
| **Tài chính & Giá** | `price_sensitivity` | `float32` | Độ nhạy cảm về giá, mô phỏng từ phân phối $\text{Beta}(2.1, 2.4) \times 1.6$. |
| **Tài chính & Giá** | `topup_avg_amount` | `float32` | Mức nạp tiền trung bình/tháng (KIP), phụ thuộc đồng biến với `data_pressure` và nghịch biến với `price_sensitivity`. |
| **Tài chính & Giá** | `remaining_balance` | `float32` | Số dư tài khoản thực tế (KIP), sinh theo phân phối $\text{LogNormal}(0.15, 0.78)$ nhân giá gói hiện tại. |
| **Tài chính & Giá** | `balance_to_price` | `float32` | Đặc trưng tỷ lệ dẫn xuất: $\text{remaining\_balance} / \text{current\_price}$. |
| **Hành vi & Nhân khẩu** | `promo_sms_open_rate` | `float32` | Tỷ lệ mở tin nhắn khuyến mãi $\in [0, 1]$, tổng hợp từ chỉ số gắn kết số (`digital_affinity` $\sim \text{Beta}(2, 2)$). |
| **Hành vi & Nhân khẩu** | `age` | `int32` | Độ tuổi thuê bao, phân phối tam giác $\text{Triangular}(18, 70, \text{mode}=32)$, chặn $[16, 75]$. |

### 4.2.2. Cơ sở gán nhãn mục tiêu (`_choose_target`) và Tính minh bạch học thuật
Để tạo nhãn `upsell_package` có ý nghĩa kinh tế – viễn thông, hàm `_choose_target` trong `scripts/generate_upsell_dataset.py` mô phỏng quyết định nâng cấp hợp lý của thuê bao theo 3 bước:
1. **Lọc điều kiện tiên quyết:** Chỉ xét các gói có `price_kip > current_price` và thỏa mãn điều kiện 5G (`not requires_5g` hoặc `device_5g_support == 1`).
2. **Ước lượng ngân sách chi trả hàng tháng:**
   $$\text{monthly\_budget} = 0.6 \times \text{topup\_avg\_amount} + 0.4 \times \text{remaining\_balance}$$
3. **Ước lượng nhu cầu lưu lượng hàng tháng (GB):**
   $$\text{estimated\_monthly\_need} = \max\left(1.0,\; 0.7 \times \text{current\_data\_gb} \times \text{data\_pressure} + 0.3 \times \frac{\text{max\_data\_day} \times 30}{1024}\right)$$
   Trong tập các gói đủ khả năng chi trả, hệ thống ưu tiên gói **rẻ nhất đáp ứng đủ nhu cầu** (`data_gb >= estimated_monthly_need`); nếu không có gói nào đáp ứng hết nhu cầu trong ngân sách, chọn gói có **dung lượng lớn nhất** trong ngưỡng chi trả.

> **Lưu ý học thuật (Minh bạch dữ liệu):** Trong báo cáo cần nêu rõ bộ dữ liệu `100.000` mẫu được sinh bằng kịch bản mô phỏng quy tắc (`rule-simulated`) với hạt giống cố định `seed=20261220` nhằm đảm bảo tính tái lập (Reproducibility), không phải nhật ký hành vi thu thập từ mạng lưới vận hành thực tế.

### 4.2.3. Kỹ thuật tiền xử lý và tối ưu tài nguyên
- **Ép kiểu dữ liệu số (`float32`, `int32`):** Giảm 50% dung lượng RAM so với `float64`/`int64` mặc định của Pandas và tương thích trực tiếp với cấu trúc dữ liệu nội bộ của XGBoost.
- **Không cần chuẩn hóa tuyến tính (Feature Scaling):** Do XGBoost là mô hình dựa trên cây quyết định (tree-based), phép chia ngưỡng trên từng thuộc tính bất biến dưới các phép biến đổi đơn điệu, do đó giữ nguyên thang đo gốc (KIP, MB, tuổi) giúp mô hình dễ diễn giải hơn.
- **Chống rò rỉ dữ liệu (Data Leakage Prevention):** Không sử dụng biến mục tiêu hay bất kỳ thống kê toàn cục nào của tập Test trong quá trình biến đổi đặc trưng.

---

## 4.3. Phân chia tập dữ liệu
Trong `train_model.py`, dữ liệu `100.000` dòng được chia thành 3 tập độc lập bằng **lấy mẫu phân tầng (`stratify=y`, `random_state=42`)**:
- **Tập huấn luyện (Train Set):** `70.000` mẫu (`70%`) — dùng để học cấu trúc cây và trọng số lá.
- **Tập thẩm định (Validation Set):** `15.000` mẫu (`15%`) — dùng để giám sát hàm mất mát `mlogloss` và kích hoạt dừng sớm (`early_stopping_rounds=25`).
- **Tập kiểm thử (Test Set):** `15.000` mẫu (`15%`) — hoàn toàn cô lập trong quá trình huấn luyện, chỉ dùng để đo lường hiệu năng tổng quát cuối cùng.

*Lý do dùng Stratified Sampling:* Tỷ lệ các gói cước mục tiêu không đồng đều (ví dụ trong tập Test, `120K` có `3.947` mẫu trong khi `95K` chỉ có `432` mẫu). Lấy mẫu phân tầng đảm bảo các lớp thiểu số xuất hiện đúng tỷ lệ ở cả 3 tập.

---

## 4.4. Lựa chọn thuật toán và Cấu hình huấn luyện mô hình

### 4.4.1. Cơ sở lý thuyết lựa chọn XGBoost
- **Hàm mục tiêu & Tối ưu bậc hai:** XGBoost tối ưu hóa hàm mục tiêu ở bước lặp thứ $t$ bằng khai triển Taylor bậc 2:
  $$\mathcal{L}^{(t)} \approx \sum_{i=1}^{n} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \Omega(f_t)$$
  với $g_i, h_i$ là đạo hàm bậc 1 và bậc 2 của hàm mất mát đa lớp `mlogloss` (Softmax Cross-Entropy), và $\Omega(f_t)$ là thành phần điều chuẩn độ phức tạp cây.
- **Lập luận lựa chọn so với các họ mô hình khác:**
  - *So với Logistic Regression / SVM tuyến tính:* Không nắm bắt được ranh giới quyết định dạng hình hộp/bậc thang sinh ra bởi các điều kiện lồng nhau giữa gói hiện tại, hỗ trợ 5G và ngưỡng ngân sách.
  - *So với Mạng nơ-ron (MLP):* Trên dữ liệu bảng 10 chiều, cây quyết định tăng cường (GBDT) hội tụ nhanh hơn, ít nhạy cảm với nhiễu phân phối lệch (log-normal) và đạt tốc độ suy luận CPU rất cao khi triển khai API.

### 4.4.2. Bảng cấu hình siêu tham số (`train_model.py`)

| Siêu tham số | Giá trị | Vai trò kỹ thuật & Chống quá khớp (Regularization) |
|---|---|---|
| `objective` | `multi:softprob` | Xuất phân phối xác suất cho cả 7 lớp gói cước (cần thiết để Backend xếp hạng & lọc luật). |
| `eval_metric` | `mlogloss` | Đo sai số xác suất đa lớp trên tập Validation. |
| `n_estimators` | `300` | Số lượng vòng lặp boosting tối đa. |
| `max_depth` | `6` | Giới hạn độ sâu cây, kiểm soát mức độ tương tác giữa các đặc trưng. |
| `learning_rate` | `0.08` | Hệ số co (shrinkage), giúp quá trình hội tụ mượt và giảm overfitting. |
| `subsample` | `0.85` | Lấy mẫu ngẫu nhiên 85% số dòng cho mỗi cây (Stochastic Gradient Boosting). |
| `colsample_bytree` | `0.85` | Lấy mẫu ngẫu nhiên 85% số đặc trưng cho mỗi cây. |
| `tree_method` & `max_bin` | `hist`, `256` | Rời rạc hóa đặc trưng liên tục thành 256 bin để tăng tốc huấn luyện và giảm RAM. |
| `early_stopping_rounds` | `25` | Tự động dừng nếu `mlogloss` trên tập Validation không cải thiện sau 25 vòng. |

*Hỗ trợ học tăng cường (Incremental Warm-start):* Tham số dòng lệnh `--incremental` cho phép nạp `base_booster` từ mô hình trước đó (`xgb_model=base_booster`) để huấn luyện tiếp khi có dữ liệu mới cùng tập nhãn.

---

## 4.5. Kết quả thực nghiệm, Đánh giá và Phân tích mô hình

### 4.5.1. Kết quả tổng thể trên tập Test ($N = 15.000$)
Theo số liệu thực nghiệm ghi nhận trong `artifacts/metadata.json` (mô hình dừng tối ưu ở `best_iteration = 299`):

| Chỉ số đánh giá | Giá trị trên tập Test | Ý nghĩa học thuật |
|---|---|---|
| **Accuracy** | **0.9898** (98.98%) | Tỷ lệ dự đoán đúng tuyệt đối trên 15.000 thuê bao kiểm thử. |
| **Precision (Weighted)** | **0.9898** | Độ chính xác trung bình có trọng số theo quy mô từng gói. |
| **Recall (Weighted)** | **0.9898** | Độ phủ trung bình có trọng số. |
| **F1-score (Weighted)** | **0.9898** | Trung bình điều hòa cân bằng giữa Precision và Recall (có trọng số). |
| **F1-score (Macro)** | **0.9788** | Trung bình cộng F1 không trọng số giữa 7 lớp (nhạy với lớp thiểu số). |

### 4.5.2. Phân tích chi tiết hiệu năng theo từng lớp (`classification_report`)

| Lớp gói mục tiêu | Precision | Recall | F1-score | Support (mẫu Test) | Nhận xét |
|---|---|---|---|---:|---|
| `60K` | 0.9963 | 0.9968 | **0.9966** | 3.806 | Lớp đa số lớn thứ 2, ranh giới rõ ràng từ nhóm `DATA5`. |
| `120K` | 0.9949 | 0.9929 | **0.9939** | 3.947 | Lớp lớn nhất, độ ổn định rất cao. |
| `5G200` | 0.9954 | 0.9932 | **0.9943** | 3.513 | Tách biệt tốt nhờ đặc trưng `device_5g_support = 1`. |
| `5G300` | 0.9882 | 0.9928 | **0.9905** | 1.524 | Hiệu năng cao ở phân khúc gói 5G cao cấp. |
| `150K` | 0.9745 | 0.9767 | **0.9756** | 860 | Độ chính xác tốt dù số mẫu trung bình. |
| `75K` | 0.9671 | 0.9619 | **0.9645** | 918 | Có sự giao thoa nhẹ ở biên ngân sách giữa `60K` và `95K`. |
| `95K` | 0.9253 | 0.9468 | **0.9359** | 432 | Lớp thiểu số nhất (2.88% tập Test), lý giải độ lệch giữa Macro F1 (0.9788) và Weighted F1 (0.9898). |

### 4.5.3. Phân tích độ quan trọng đặc trưng (`feature_importances`)
Thứ hạng mức độ đóng góp vào quyết định chia nhánh của mô hình XGBoost:
1. `current_package_encoded`: **0.7285** (72.85%)
2. `device_5g_support`: **0.0792** (7.92%)
3. `topup_avg_amount`: **0.0529** (5.29%)
4. `max_data_day`: **0.0413** (4.13%)
5. `data_pressure`: **0.0406** (4.06%)
6. `remaining_balance`: **0.0275** (2.75%)
7. `balance_to_price`: **0.0266** (2.66%)
8. `price_sensitivity`: **0.0015** (0.15%)
9. `promo_sms_open_rate`: **0.0010** (0.10%)
10. `age`: **0.0010** (0.10%)

**Diễn giải logic viễn thông:** Hai đặc trưng `current_package_encoded` và `device_5g_support` chiếm hơn **80.7%** tổng trọng số vì chúng đóng vai trò định hình không gian gói nâng cấp hợp lệ (giá phải cao hơn gói hiện tại và tương thích 4G/5G). Sau khi khoanh vùng được phân khúc, các biến tài chính (`topup_avg_amount`, `remaining_balance`, `balance_to_price`) và lưu lượng (`max_data_day`, `data_pressure`) quyết định bậc gói tối ưu.

### 4.5.4. Thảo luận giới hạn khoa học (Threats to Validity)
- Mức Accuracy `98.98%` phản ánh khả năng xấp xỉ hàm quyết định từ dữ liệu mô phỏng quy tắc (`_choose_target`) của XGBoost, không đồng nghĩa tỷ lệ chuyển đổi thực tế ngoài thị trường đạt 98.98%.
- Trong vận hành thực tế, hành vi khách hàng chịu ảnh hưởng của yếu tố nhiễu tâm lý và cạnh tranh; do đó mô hình cần được hiệu chuẩn lại bằng dữ liệu phản hồi thực (A/B testing) và kết hợp **tầng Luật nghiệp vụ ở Backend** để đảm bảo an toàn khi tư vấn.

### Sơ đồ và Biểu đồ cần đưa vào Phần I
1. **Hình 4.1 (Mermaid ở mục 4.1.2):** Sơ đồ khối quy trình sinh dữ liệu, huấn luyện và đóng gói mô hình.
2. **Hình 4.2 (Biểu đồ Matplotlib/Seaborn từ `metadata.json`):** Biểu đồ cột phân bố số lượng mẫu (`support`) của 7 lớp gói cước trên tập Test để minh chứng tính mất cân bằng lớp.
3. **Hình 4.3 (Biểu đồ cột ngang từ `metadata.json`):** Biểu đồ độ quan trọng của 10 đặc trưng (`feature_importances`).
4. **Hình 4.4 (Biểu đồ cột nhóm từ `metadata.json`):** So sánh Precision, Recall, F1-score của từng gói cước (`60K` đến `5G300`).

---

# PHẦN II (CHƯƠNG 4B). THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG BACKEND TÍCH HỢP AI VÀ LUẬT NGHIỆP VỤ

## 4.6. Kiến trúc tổng thể Backend và Quản lý tài nguyên

### 4.6.1. Kiến trúc phân tầng (Layered Architecture)
Hệ thống Backend được xây dựng bằng **FastAPI** (Python ASGI bất đồng bộ), tổ chức theo nguyên lý tách biệt trách nhiệm (Separation of Concerns):
- **Tầng Giao tiếp & Bảo mật (`app/main.py`, `app/security.py`, `app/schemas.py`):** Tiếp nhận HTTP request, kiểm tra `X-API-Key`, giới hạn tần suất (Rate Limiting), gắn `X-Request-ID`, kiểm định dữ liệu vào/ra bằng Pydantic.
- **Tầng Điều phối (`app/pipeline.py`):** Thực thi luồng xử lý lai (Hybrid Orchestrator) kết hợp kiểm tra nhanh, thu thập dữ liệu song song và phân nhánh quyết định.
- **Tầng Suy luận AI (`app/model_service.py`):** Nạp mô hình XGBoost, chuẩn hóa/điền khuyết đặc trưng, kiểm soát đồng thời khi suy luận.
- **Tầng Luật nghiệp vụ & Giải thích (`app/business_rules.py`):** Áp dụng 5 luật lọc cứng, xếp hạng theo số dư, ánh xạ danh mục gói và sinh lý do tư vấn (Explainable AI).
- **Tầng Lưu trữ (`app/customer_store.py`, `app/package_store.py`):** Quản lý CSDL SQLite (thuê bao và danh mục 48 gói cước thực tế).

```mermaid
flowchart TB
    Client["Chatbot / Frontend Client"] -->|"HTTPS + X-API-Key"| Sec["Tầng Bảo mật & Middleware<br/>verify_api_key, RateLimiter,<br/>CORS, X-Request-ID"]
    Sec --> Router["FastAPI Router<br/>(app/main.py)"]
    Router --> Pipeline["Pipeline Orchestrator<br/>(app/pipeline.py)"]
    Router --> StoreTx["Giao dịch Nguyên tử<br/>topup / register<br/>(BEGIN IMMEDIATE)"]
    Pipeline --> StoreRead["Đọc song song Async<br/>Static Features + Real-time OCS"]
    Pipeline --> ModelSvc["UpsellModelService<br/>(Semaphore + to_thread)"]
    ModelSvc --> Rules["Business Rules & Reason Engine<br/>(Rules 0,1,2,3,4,5 + XAI)"]
    StoreRead --> DB[("SQLite (WAL Mode)<br/>customers + 48 packages")]
    StoreTx --> DB
```

### 4.6.2. Quản lý vòng đời (`lifespan`) và Kiểm soát suy luận CPU
- **Nạp tài nguyên một lần khi khởi động (`lifespan` trong `app/main.py`):** Khởi tạo bảng `customers` và `packages`, đồng thời nạp `xgb_upsell_model.joblib` vào bộ nhớ RAM ngay lúc khởi chạy server, loại bỏ hoàn toàn độ trễ đọc đĩa cho từng request.
- **Chống nghẽn Event Loop & Kiểm soát tài nguyên:** Suy luận XGBoost là tác vụ nặng CPU (CPU-bound). Để không làm treo các kết nối bất đồng bộ của FastAPI, hàm `predict_upsell_async` bọc tác vụ suy luận trong `asyncio.to_thread(...)` kết hợp `asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)` (mặc định `2`) và giới hạn luồng nội bộ XGBoost (`XGBOOST_NTHREAD=2`).

---

## 4.7. Thiết kế Luồng điều phối lai (Hybrid AI + Rule-based Pipeline)

Trong `app/pipeline.py`, điểm cuối `/api/v1/recommend` không gọi thẳng mô hình AI cho mọi yêu cầu mà đi qua **3 giai đoạn sàng lọc và phân nhánh** nhằm tối ưu chi phí tính toán và trải nghiệm người dùng:

1. **Giai đoạn 1.1 – Tầng kiểm tra nhanh (Fast Check Layer):**
   - Kiểm tra cờ `is_blacklisted` (khách hàng từ chối quảng cáo) và `registered_within_24h(last_registered_at)` (`app/time_utils.py`).
   - Nếu vi phạm, dừng ngay tại nhánh `FAST_CHECK_STOP` với độ phức tạp $O(1)$, không tốn chi phí suy luận AI.
2. **Giai đoạn 2 – Thu thập dữ liệu bất đồng bộ (Async Data Gathering):**
   - Sử dụng `asyncio.gather(_fetch_static_features, _fetch_realtime_ocs)` để truy vấn đồng thời hồ sơ tĩnh (mô phỏng Redis Feature Store) và thông số thời gian thực (mô phỏng hệ thống OCS: `remaining_balance`, `remaining_data_mb`, `expiry_days`, `last_topup_at`).
3. **Giai đoạn 3 – Phân nhánh logic (Logic Branching):**
   - **Kiểm tra khả năng nâng cấp (Stage 3.0):** Lọc danh sách gói hợp lệ theo giá, 5G và lịch sử hủy. Nếu tập rỗng, dừng ở `FAST_CHECK_STOP`.
   - **Nhánh A (`BRANCH_A_LOW_BALANCE`):** Nếu `remaining_balance < min_upsell_price` (không đủ tiền đăng ký dù chỉ gói nâng cấp rẻ nhất), hệ thống **không gọi mô hình XGBoost**, trả về `action_type = "TOPUP_OR_ADVANCE"` kèm thông báo chính xác số tiền thiếu (`shortfall = min_upsell_price - balance`).
   - **Nhánh B (`BRANCH_B_AI_UPSELL`):** Khi số dư đạt ngưỡng tối thiểu, hệ thống hợp nhất đặc trưng tĩnh + động, tính lại `balance_to_price`, và gọi `model_service.predict_upsell_async`.

```mermaid
flowchart TD
    Start(["POST /api/v1/recommend"]) --> FC{"Giai đoạn 1.1: Fast Check<br/>Blacklist hoặc ĐK < 24h?"}
    FC -->|"Có"| Stop1["FAST_CHECK_STOP<br/>action_type = NONE"]
    FC -->|"Không"| Gather["Giai đoạn 2: Async Gather<br/>Static Features + Real-time OCS"]
    Gather --> Elig{"Giai đoạn 3.0:<br/>Còn gói hợp lệ?"}
    Elig -->|"Không"| Stop2["FAST_CHECK_STOP<br/>Gói hiện tại đã tối ưu"]
    Elig -->|"Có"| Bal{"Giai đoạn 3:<br/>balance >= min_upsell_price?"}
    Bal -->|"Không (Nhánh A)"| BranchA["BRANCH_A_LOW_BALANCE<br/>action_type = TOPUP_OR_ADVANCE<br/>(Không gọi AI)"]
    Bal -->|"Có (Nhánh B)"| BranchB["BRANCH_B_AI_UPSELL<br/>XGBoost predict_proba"]
    BranchB --> Rules["Áp dụng Luật 0, 1, 2, 3, 5<br/>+ Xếp hạng theo số dư (Luật 4)"]
    Rules --> XAI["Reason Engine (generate_reasons)<br/>Trả về JSON + chatbot_message"]
```

---

## 4.8. Hệ thống Luật nghiệp vụ, Ánh xạ danh mục và Giải thích gợi ý (XAI)

### 4.8.1. Hệ thống 5 luật lọc cứng (`_check_rules`) và Luật xếp hạng số dư
Sau khi XGBoost trả về phân phối xác suất cho các lớp, `app/business_rules.py` và `app/model_service.py` áp dụng cơ chế hậu kiểm chặt chẽ:
- **Rule 0 (Trạng thái kinh doanh):** Loại các gói có `is_active = False` hoặc nằm trong `deprecated_packages`.
- **Rule 1 (Tương thích phần cứng 5G):** Loại gói `requires_5g = True` nếu `device_5g_support == 0`.
- **Rule 2 (Nguyên tắc nâng cấp):** Chỉ giữ các gói có giá cao hơn gói hiện tại (`price > current_price`).
- **Rule 3 (Tránh lặp gói vừa hủy):** Loại các gói xuất hiện trong `recently_cancelled_packages`.
- **Rule 5 (Bảo vệ khách hàng nhạy cảm giá):** Nếu `price_sensitivity >= 1.2` và `data_pressure < 3.0`, chặn các gói có bước nhảy bậc `tier_jump > 2.0` (theo thang `BUSINESS_TIER_ORDER` trong `app/config.py`).
- **Rule 4 (Xếp hạng có xét số dư khả dụng):** Cộng thêm trọng số ưu tiên `+0.15` vào điểm xếp hạng đối với các gói mà `remaining_balance >= price` (`affordable_now = True`) để ưu tiên phương án khách hàng có thể bấm đăng ký ngay.

### 4.8.2. Ánh xạ mô hình sang danh mục 48 gói thực tế và Cơ chế Fallback
- **Ánh xạ hai chiều (`app/package_store.py`):** CSDL thực tế chứa 48 gói cước (`data/packages.json`). Khi thuê bao dùng gói nằm ngoài 6 bậc cơ sở, `legacy_tier_for_package` quy đổi sang bậc tương đương để đưa vào XGBoost; ở chiều ngược lại, `map_legacy_package_to_real` ánh xạ kết quả gợi ý về gói đang hoạt động gần nhất.
- **Độ đo tương đồng gói (`_compute_package_similarity`):** Khi gói lý tưởng từ mô hình bị ngừng kinh doanh hoặc vi phạm luật cứng, hệ thống tìm gói thay thế tối ưu theo công thức khoảng cách:
  $$\text{distance} = 0.50 \cdot \min\left(\frac{|\Delta \text{price}|}{P_{\text{target}}}, 2\right) + 0.35 \cdot \min\left(\frac{|\Delta \text{data}|}{D_{\text{target}}}, 2\right) + 0.15 \cdot \mathbb{I}(\text{5G}_{\text{cand}} \neq \text{5G}_{\text{target}})$$
  $$\text{similarity} = \max\left(0,\; 1 - \frac{\text{distance}}{1.5}\right)$$
- **Cơ chế Fallback đa tầng (Fail-safe):** Nếu thiếu đặc trưng đầu vào, `_normalize_features` tự động điền giá trị trung tính (`NEUTRAL_FEATURE_DEFAULTS`); nếu không xác định được gói hiện tại, `_generic_fallback` trả về tối đa 3 gói tháng phổ thông (`GENERIC_PACKAGE_CODES`) kèm cờ `requires_confirmation_before_register = True` để Chatbot hỏi xác nhận lại khách hàng.

### 4.8.3. Bộ sinh lý do có cấu trúc (`generate_reasons` – Explainable AI)
Để tránh tình trạng "hộp đen" (Black-box AI) khi tư vấn, `generate_reasons` đánh giá 5 nhóm quy tắc (`DATA_USAGE`, `FINANCIAL`, `DEVICE_TECH`, `BEHAVIOR`, `PACKAGE_FIT`) và sắp xếp theo độ ưu tiên giảm dần (`priority` từ 60 đến 100), tiêu biểu:
- `R_RECENT_TOPUP` (priority 98): Khách hàng vừa nạp tiền trong 30 phút gần nhất.
- `R_QUOTA_EXHAUSTED` (priority 96): Lưu lượng data còn lại bằng 0 MB.
- `R_HIGH_DATA_PRESSURE` (priority 92): `data_pressure >= 2.0`.
- `R_SUFFICIENT_BALANCE` (priority 88): Số dư hiện tại đủ nâng cấp ngay.
- `R_5G_DEVICE_FIT` (priority 85): Thiết bị hỗ trợ 5G phù hợp gói tốc độ cao.
Hai lý do có `priority` cao nhất được ghép tự động vào `chatbot_message` để Chatbot truyền đạt thuyết phục tới người dùng.

---

## 4.9. Thiết kế API, Lưu trữ giao dịch nguyên tử, Bảo mật và Kiểm thử

### 4.9.1. Đặc tả các API Endpoints (`app/main.py` & `app/schemas.py`)

| Nhóm | Method & Endpoint | Xác thực & Rate Limit | Chức năng chính |
|---|---|---|---|
| **System** | `GET /` & `GET /api/v1/health` | Công khai | Kiểm tra trạng thái sống, xác nhận mô hình AI và SQLite sẵn sàng (`200` / `503`). |
| **System** | `GET /api/v1/model-info` | Công khai | Trả về siêu dữ liệu huấn luyện từ `artifacts/metadata.json`. |
| **Catalog** | `GET /api/v1/packages` | Công khai | Liệt kê danh mục 48 gói cước (có cache trong RAM). |
| **Catalog** | `PATCH /api/v1/packages/{code}/status` | `X-API-Key` | Bật/tắt trạng thái kinh doanh (`is_active`) của gói cước để kiểm thử Rule 0. |
| **Customers** | `GET /api/v1/customers` & `/{identifier}` | `X-API-Key` | Tra cứu hồ sơ thuê bao theo `customer_id` (`KH...`) hoặc `phone_number`. |
| **AI & Recommend** | `POST /api/v1/predict` | `X-API-Key` + `60/min` | Dự đoán trực tiếp từ bộ 10 đặc trưng đầu vào (`CustomerFeaturesRequest`). |
| **AI & Recommend** | `POST /api/v1/recommend` | `X-API-Key` + `60/min` | Chạy toàn bộ Hybrid Pipeline theo `phone_number`/`msisdn`/`customer_id`. |
| **Transactions** | `POST /api/v1/topup` | `X-API-Key` + `20/min` | Nạp tiền giả lập vào tài khoản OCS (chuyển đổi kịch bản Nhánh A $\rightarrow$ Nhánh B). |
| **Transactions** | `POST /api/v1/register` | `X-API-Key` + `20/min` | Đăng ký nâng cấp gói cước thực tế và trừ số dư nguyên tử. |

### 4.9.2. Lưu trữ SQLite và Đảm bảo giao dịch nguyên tử (Atomic Transactions)
- **Tối ưu truy xuất đồng thời:** `app/customer_store.py` bật chế độ `PRAGMA journal_mode = WAL` (Write-Ahead Logging) và `busy_timeout`, kết hợp bộ nhớ đệm `_CATALOG_CACHE` có khóa `threading.RLock` trong `app/package_store.py`.
- **Chống tranh chấp dữ liệu (Race Condition) khi đăng ký/nạp tiền:** Cả `topup_customer` và `register_package` đều mở giao dịch mức khóa ghi ngay lập tức (`BEGIN IMMEDIATE ... COMMIT/ROLLBACK`), kiểm tra lại toàn bộ điều kiện nghiệp vụ (không blacklist, không đăng ký trong 24h, tương thích 5G, giá cao hơn, không nằm trong danh sách vừa hủy, đủ số dư) bên trong transaction trước khi trừ tiền.
- **Cập nhật trạng thái sau nâng cấp:** Khi đăng ký thành công, hệ thống tự động đặt `expiry_days = 30`, cập nhật `remaining_data_mb`, `balance_to_price`, và hiệu chỉnh lại áp lực data mới:
  $$\text{new\_data\_pressure} = \text{data\_pressure} \times \frac{\text{prev\_data\_gb}}{\text{new\_data\_gb}}$$

```mermaid
sequenceDiagram
    participant C as Client / Chatbot
    participant API as FastAPI (/api/v1/register)
    participant DB as SQLite (WAL + BEGIN IMMEDIATE)

    C->>API: POST /register (X-API-Key, target_package)
    API->>DB: BEGIN IMMEDIATE (Khóa ghi độc quyền)
    DB-->>API: Đọc thông tin gói & hồ sơ khách hàng
    API->>API: Kiểm tra: Active, Not Blacklisted, >24h,<br/>5G Fit, Giá cao hơn, Không vừa hủy, Đủ số dư
    alt Vi phạm điều kiện
        API->>DB: ROLLBACK
        API-->>C: HTTP 400 Bad Request
    else Hợp lệ
        API->>DB: UPDATE remaining_balance, current_package,<br/>data_pressure, last_registered_at
        API->>DB: COMMIT
        API-->>C: HTTP 200 OK (RegisterPackageResponse)
    end
```

### 4.9.3. Bảo mật API và Nhật ký hệ thống (`app/security.py`, `app/main.py`)
- **Xác thực Fail-closed:** Header `X-API-Key` bắt buộc đối với các API nhạy cảm; nếu server chưa cấu hình `API_KEY` sẽ trả về `503` (từ chối phục vụ an toàn), và dùng `hmac.compare_digest` để chống tấn công dò khóa theo thời gian (Timing Attack).
- **Rate Limiting cửa sổ trượt:** `InMemoryRateLimiter` (thread-safe với `threading.Lock`) giới hạn `60 requests/phút` cho suy luận AI và `20 requests/phút` cho giao dịch tài chính theo IP nguồn (`X-Forwarded-For` / `client.host`), trả về HTTP `429` kèm header `Retry-After`.
- **An toàn nhật ký (Log Hygiene):** Middleware gắn mã truy vết `X-Request-ID` và dùng `_safe_log_path` để chuẩn hóa đường dẫn `/api/v1/customers/{identifier}`, tránh ghi lộ số điện thoại hoặc mã khách hàng vào log hệ thống.

### 4.9.4. Kiểm thử hệ thống Backend (`tests/test_api.py`)
Hệ thống được kiểm thử đầu-cuối (End-to-End) trên CSDL SQLite cô lập (`DB_PATH` tạm thời để không ảnh hưởng dữ liệu vận hành), bao phủ các kịch bản trọng tâm:
- **Bảo mật & Hạ tầng:** Thiếu/sai `X-API-Key`, cấu hình fail-closed khi thiếu `API_KEY`, kiểm tra `CORS` (chấp nhận origin hợp lệ, chặn origin lạ), vượt ngưỡng `Rate Limiting` (HTTP `429`), `Cold Start`, `Restart Persistence` và vệ sinh log.
- **Luồng Pipeline & Luật nghiệp vụ:** Kiểm chứng `FAST_CHECK_STOP` (Blacklist, đăng ký $< 24\text{h}$), `BRANCH_A_LOW_BALANCE` (gợi ý nạp tiền), `BRANCH_B_AI_UPSELL` (lọc gói 5G cho máy 4G, lọc gói vừa hủy, chặn nhảy bậc khi nhạy cảm giá, ánh xạ gói ngừng kinh doanh).
- **Kiểm thử đồng thời (Concurrency Test):** Dùng `ThreadPoolExecutor` gửi đồng thời nhiều yêu cầu `POST /api/v1/register` trên cùng một thuê bao để chứng minh khóa `BEGIN IMMEDIATE` ngăn chặn triệt để tình trạng trừ tiền hai lần (double-spending).
