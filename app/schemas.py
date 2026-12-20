"""Pydantic schemas for FastAPI request/response contracts."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

PackageCode = str


class CustomerFeaturesRequest(BaseModel):
    current_package: Optional[PackageCode] = Field(default=None, example="95K")
    data_pressure: Optional[float] = Field(default=None, ge=0.0, example=2.54)
    device_5g_support: Optional[int] = Field(default=None, ge=0, le=1, example=1)
    max_data_day: Optional[float] = Field(default=None, ge=0.0, example=3812.7)
    price_sensitivity: Optional[float] = Field(default=None, ge=0.0, example=0.47)
    topup_avg_amount: Optional[float] = Field(default=None, ge=0.0, example=150000.0)
    promo_sms_open_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0, example=0.55)
    balance_to_price: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Nếu bỏ trống sẽ tự động tính = remaining_balance / giá gói hiện tại.",
        example=1.2,
    )
    remaining_balance: Optional[float] = Field(default=None, ge=0.0, example=120000.0)
    age: Optional[int] = Field(default=None, ge=10, le=120, example=28)
    recently_cancelled_packages: Optional[list[PackageCode]] = Field(
        default=None,
        description="Danh sách gói khách hàng vừa hủy tháng trước (Rule 3).",
        example=[],
    )
    deprecated_packages: Optional[list[PackageCode]] = Field(
        default=None,
        description="Tùy chọn: đánh dấu các gói cũ đã ngừng kinh doanh để test ánh xạ gói gần nhất.",
        example=[],
    )


class PhoneRecommendRequest(BaseModel):
    phone_number: Optional[str] = Field(
        default=None,
        description="Số điện thoại khách hàng (VD: 0901000001).",
        example="0901000001",
    )
    msisdn: Optional[str] = Field(
        default=None,
        description="Alias cho phone_number theo chuẩn viễn thông (MSISDN).",
        example=None,
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Mã khách hàng (VD: KH0001). Có thể truyền phone_number/msisdn hoặc customer_id.",
        example=None,
    )
    context: str = Field(
        default="Open_Chat",
        description="Ngữ cảnh gọi API từ App/Chatbot (VD: Open_Chat, After_Topup).",
        example="Open_Chat",
    )


class PackageCandidate(BaseModel):
    package_code: str
    package_name: str
    price_vnd: int
    data_gb: float
    requires_5g: bool
    probability: float
    similarity_score: Optional[float] = None
    matched_from_legacy: Optional[str] = None
    affordable_now: bool = True
    description: str
    is_active: Optional[bool] = None
    cycle_days: Optional[int] = None
    price_display: Optional[str] = None
    product_line: Optional[str] = None


class FilteredOutReason(BaseModel):
    package_code: str
    probability: float
    rule_violated: str


class ReasonDetail(BaseModel):
    rule_id: str
    category: Literal["DATA_USAGE", "FINANCIAL", "DEVICE_TECH", "BEHAVIOR", "PACKAGE_FIT"]
    title: str
    detail: str
    priority: int


class UpsellRecommendationResponse(BaseModel):
    action_type: Literal["UPSELL", "TOPUP_OR_ADVANCE", "NONE"] = "UPSELL"
    pipeline_branch: Literal[
        "FAST_CHECK_STOP",
        "BRANCH_A_LOW_BALANCE",
        "BRANCH_B_AI_UPSELL",
    ] = "BRANCH_B_AI_UPSELL"
    fast_check_reason: Optional[str] = None
    current_package: Optional[str] = None
    recommended_package: Optional[PackageCandidate] = None
    alternative_packages: list[PackageCandidate] = Field(default_factory=list)
    filtered_out: list[FilteredOutReason] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    reason_details: list[ReasonDetail] = Field(default_factory=list)
    mapping_note: Optional[str] = None
    chatbot_message: str
    can_upsell: bool
    is_personalized: bool = True
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    requires_confirmation_before_register: bool = False


class CustomerProfile(BaseModel):
    customer_id: str
    phone_number: str
    full_name: str
    current_package: Optional[str] = None
    data_pressure: Optional[float] = None
    device_5g_support: Optional[int] = None
    max_data_day: Optional[float] = None
    price_sensitivity: Optional[float] = None
    topup_avg_amount: Optional[float] = None
    promo_sms_open_rate: Optional[float] = None
    balance_to_price: Optional[float] = None
    remaining_balance: Optional[float] = None
    age: Optional[int] = None
    recently_cancelled_packages: list[str] = Field(default_factory=list)
    is_blacklisted: bool = False
    last_registered_at: Optional[str] = None
    remaining_data_mb: Optional[float] = None
    expiry_days: Optional[int] = None
    last_topup_at: Optional[str] = None


class CustomerRecommendResponse(BaseModel):
    context: str = "Open_Chat"
    customer: Optional[CustomerProfile] = None
    recommendation: UpsellRecommendationResponse


class RegisterPackageRequest(BaseModel):
    phone_number: Optional[str] = Field(default=None, example="0901000001")
    msisdn: Optional[str] = Field(default=None, example=None)
    customer_id: Optional[str] = Field(default=None, example=None)
    target_package: PackageCode = Field(..., example="120K")


class RegisterPackageResponse(BaseModel):
    success: bool
    message: str
    customer_id: str
    phone_number: str
    previous_package: str
    new_package: str
    price_vnd: int
    remaining_balance: float


class TopupRequest(BaseModel):
    phone_number: Optional[str] = Field(default=None, example="0901000001")
    msisdn: Optional[str] = Field(default=None, example=None)
    customer_id: Optional[str] = Field(default=None, example=None)
    amount_vnd: float = Field(..., gt=0, example=150000)


class TopupResponse(BaseModel):
    success: bool
    message: str
    customer_id: str
    phone_number: str
    previous_balance: float
    new_balance: float
    last_topup_at: str


class PackageStatusRequest(BaseModel):
    is_active: bool = Field(..., description="True để kích hoạt, False để ngừng sử dụng gói.")
