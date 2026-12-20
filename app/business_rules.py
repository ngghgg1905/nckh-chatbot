"""Business Rules Filtering, Closest Active Package Matching & Reason Generation."""

from datetime import datetime, timezone
from typing import Any, Optional

from app.config import BUSINESS_TIER_ORDER, PACKAGE_CATALOG


def _compute_package_similarity(
    candidate: dict[str, Any],
    target: dict[str, Any],
) -> float:
    """Compute similarity in [0, 1] between an active candidate package and an ideal target package."""
    price_diff_ratio = abs(candidate["price_vnd"] - target["price_vnd"]) / max(
        target["price_vnd"], 1
    )
    data_diff_ratio = abs(candidate["data_gb"] - target["data_gb"]) / max(
        target["data_gb"], 1
    )
    tech_mismatch = 1.0 if candidate["requires_5g"] != target["requires_5g"] else 0.0

    distance = (
        0.50 * min(price_diff_ratio, 2.0)
        + 0.35 * min(data_diff_ratio, 2.0)
        + 0.15 * tech_mismatch
    )
    similarity = max(0.0, 1.0 - distance / 1.5)
    return round(float(similarity), 4)


def _check_rules(
    pkg_code: str,
    pkg_info: dict[str, Any],
    current_package: str,
    current_price: int,
    device_5g_support: int,
    price_sensitivity: float,
    data_pressure: float,
    cancelled_set: set[str],
    deprecated_set: set[str],
) -> Optional[str]:
    """Return violated rule description, or None if the package is eligible."""
    if not pkg_info.get("is_active", True) or pkg_code in deprecated_set:
        return f"Rule 0: Gói {pkg_code} đã ngừng kinh doanh (không còn trong danh mục hiện hành)."

    if pkg_info["price_vnd"] <= current_price:
        return (
            f"Rule 2: Giá gói ({pkg_info['price_vnd']:,}đ) không cao hơn "
            f"gói hiện tại {current_package} ({current_price:,}đ)."
        )

    if pkg_info["requires_5g"] and device_5g_support == 0:
        return "Rule 1: Thiết bị chỉ hỗ trợ 4G, không gợi ý gói 5G."

    if pkg_code in cancelled_set:
        return "Rule 3: Khách hàng vừa hủy gói cước này trong tháng trước."

    # Rule 5: Price sensitivity guard (avoid huge tier jumps for price-sensitive users)
    tier_jump = BUSINESS_TIER_ORDER.get(pkg_code, 0.0) - BUSINESS_TIER_ORDER.get(
        current_package, 0.0
    )
    if price_sensitivity >= 1.2 and tier_jump > 2.0 and data_pressure < 3.0:
        return (
            f"Rule 5: Khách hàng nhạy cảm về giá (chỉ số {price_sensitivity:.2f}), "
            f"tránh nhảy quá {tier_jump:g} bậc gói."
        )

    return None


def get_eligible_upsell_packages(
    current_package: str,
    device_5g_support: int,
    recently_cancelled_packages: Optional[list[str]] = None,
    price_sensitivity: float = 0.5,
    data_pressure: float = 1.0,
    deprecated_packages: Optional[list[str]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (eligible_packages, filtered_out_higher_packages) according to Rules 0, 1, 2, 3, 5."""
    current_price = PACKAGE_CATALOG[current_package]["price_vnd"]
    cancelled_set = set(recently_cancelled_packages or [])
    deprecated_set = set(deprecated_packages or [])

    eligible: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []

    for pkg_code, pkg_info in PACKAGE_CATALOG.items():
        violated = _check_rules(
            pkg_code=pkg_code,
            pkg_info=pkg_info,
            current_package=current_package,
            current_price=current_price,
            device_5g_support=device_5g_support,
            price_sensitivity=price_sensitivity,
            data_pressure=data_pressure,
            cancelled_set=cancelled_set,
            deprecated_set=deprecated_set,
        )
        if violated:
            if pkg_info["price_vnd"] > current_price:
                filtered_out.append(
                    {
                        "package_code": pkg_code,
                        "probability": 0.0,
                        "rule_violated": violated,
                    }
                )
            continue
        eligible.append(pkg_info)

    return eligible, filtered_out


def apply_business_rules(
    probabilities: dict[str, float],
    current_package: str,
    device_5g_support: int,
    recently_cancelled_packages: list[str],
    remaining_balance: float = 0.0,
    price_sensitivity: float = 0.5,
    data_pressure: float = 1.0,
    deprecated_packages: Optional[list[str]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Optional[str]]:
    """Filter predictions using hard business rules and map deprecated/blocked targets
    to the closest eligible active package in PACKAGE_CATALOG.
    """
    current_price = PACKAGE_CATALOG[current_package]["price_vnd"]
    cancelled_set = set(recently_cancelled_packages or [])
    deprecated_set = set(deprecated_packages or [])

    sorted_model_preds = sorted(
        probabilities.items(), key=lambda item: item[1], reverse=True
    )

    ideal_target_code: Optional[str] = None
    for pkg_code, _prob in sorted_model_preds:
        pkg_info = PACKAGE_CATALOG.get(pkg_code)
        if pkg_info and pkg_info["price_vnd"] > current_price:
            ideal_target_code = pkg_code
            break
    if ideal_target_code is None and sorted_model_preds:
        ideal_target_code = sorted_model_preds[0][0]

    ideal_target_info = (
        PACKAGE_CATALOG.get(ideal_target_code) if ideal_target_code else None
    )

    valid_candidates: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []

    for pkg_code, pkg_info in PACKAGE_CATALOG.items():
        prob = float(probabilities.get(pkg_code, 0.0))
        violated = _check_rules(
            pkg_code=pkg_code,
            pkg_info=pkg_info,
            current_package=current_package,
            current_price=current_price,
            device_5g_support=device_5g_support,
            price_sensitivity=price_sensitivity,
            data_pressure=data_pressure,
            cancelled_set=cancelled_set,
            deprecated_set=deprecated_set,
        )
        if violated:
            if prob > 0.001 or pkg_info["price_vnd"] > current_price:
                filtered_out.append(
                    {
                        "package_code": pkg_code,
                        "probability": round(prob, 4),
                        "rule_violated": violated,
                    }
                )
            continue

        similarity = (
            _compute_package_similarity(pkg_info, ideal_target_info)
            if ideal_target_info
            else None
        )
        affordable_now = remaining_balance >= pkg_info["price_vnd"]
        valid_candidates.append(
            {
                "package_code": pkg_code,
                "package_name": pkg_info["name"],
                "price_vnd": pkg_info["price_vnd"],
                "data_gb": pkg_info["data_gb"],
                "requires_5g": pkg_info["requires_5g"],
                "probability": round(prob, 4),
                "similarity_score": similarity,
                "matched_from_legacy": None,
                "affordable_now": affordable_now,
                "description": pkg_info["description"],
            }
        )

    mapping_note: Optional[str] = None
    ideal_was_filtered = ideal_target_code is not None and not any(
        c["package_code"] == ideal_target_code for c in valid_candidates
    )

    if valid_candidates and ideal_was_filtered and ideal_target_code is not None:
        # Closest active package matching + affordability preference
        valid_candidates.sort(
            key=lambda c: (
                c["similarity_score"] or 0.0,
                1 if c["affordable_now"] else 0,
                c["probability"],
            ),
            reverse=True,
        )
        best = valid_candidates[0]
        best["matched_from_legacy"] = ideal_target_code
        sim_pct = (best["similarity_score"] or 0.0) * 100
        mapping_note = (
            f"Gói gợi ý gốc từ mô hình ({ideal_target_code}) không còn khả dụng "
            f"hoặc không thỏa điều kiện nghiệp vụ; hệ thống tự động ánh xạ sang gói "
            f"đang hoạt động gần giống nhất: {best['package_name']} "
            f"(độ tương đồng {sim_pct:.1f}%)."
        )
    else:
        # Rule 4: Balance-aware ranking when user has affordable options.
        # Only boost packages predicted by the model (probability > 0) so unmodeled
        # catalog packages (e.g., DATA30 with probability=0.0) do not outrank real
        # AI predictions outside of legacy/blocked fallback mapping.
        has_affordable = any(
            c["affordable_now"] and c["probability"] > 0.0 for c in valid_candidates
        )
        if has_affordable:
            valid_candidates.sort(
                key=lambda c: (
                    1 if c["probability"] > 0.0 else 0,
                    c["probability"] + (0.15 if (c["affordable_now"] and c["probability"] > 0.0) else 0.0),
                    c["similarity_score"] or 0.0,
                ),
                reverse=True,
            )
        else:
            valid_candidates.sort(
                key=lambda c: (
                    1 if c["probability"] > 0.0 else 0,
                    c["probability"],
                    c["similarity_score"] or 0.0,
                ),
                reverse=True,
            )

    filtered_out.sort(key=lambda item: item["probability"], reverse=True)
    return valid_candidates, filtered_out, mapping_note


def _is_recent_iso(iso_ts: Optional[str], minutes: int = 30) -> bool:
    if not iso_ts:
        return False
    try:
        dt = datetime.fromisoformat(iso_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        diff_sec = (datetime.now(timezone.utc) - dt).total_seconds()
        return 0 <= diff_sec <= minutes * 60
    except ValueError:
        return False


def generate_reasons(
    features: dict[str, Any],
    recommended: dict[str, Any] | None,
    mapping_note: Optional[str] = None,
    current_package_info: Optional[dict[str, Any]] = None,
) -> tuple[list[str], list[dict[str, Any]], str]:
    """Rule-based Reason Engine: evaluate structured rules to explain WHY a package
    was chosen, sorted by priority, and build a persuasive Chatbot message.
    """
    if recommended is None:
        msg = "Hiện tại gói cước bạn đang sử dụng đã tối ưu với thiết bị và nhu cầu của bạn."
        detail_item = {
            "rule_id": "R_NO_UPSELL",
            "category": "PACKAGE_FIT",
            "title": "Gói hiện tại đã tối ưu",
            "detail": "Hiện chưa có gói cước nâng cấp phù hợp theo các điều kiện nghiệp vụ.",
            "priority": 100,
        }
        return ([detail_item["detail"]], [detail_item], msg)

    reason_details: list[dict[str, Any]] = []

    def add_rule(
        rule_id: str,
        category: str,
        title: str,
        detail: str,
        priority: int,
    ) -> None:
        reason_details.append(
            {
                "rule_id": rule_id,
                "category": category,
                "title": title,
                "detail": detail,
                "priority": priority,
            }
        )

    current_pkg_code = features["current_package"]
    current_pkg = (
        current_package_info
        if current_package_info is not None
        else PACKAGE_CATALOG[current_pkg_code]
    )
    missing_features = set(features.get("missing_features", []))
    data_pressure = float(features["data_pressure"])
    max_data_day = float(features["max_data_day"])
    remaining_balance = float(features["remaining_balance"])
    topup_avg = float(features["topup_avg_amount"])
    price_sensitivity = float(features["price_sensitivity"])
    device_5g = int(features["device_5g_support"])
    promo_rate = float(features["promo_sms_open_rate"])
    remaining_data_mb = float(features.get("remaining_data_mb", -1))
    expiry_days = features.get("expiry_days")
    just_topped_up = _is_recent_iso(features.get("last_topup_at"), minutes=30)

    rec_price = int(recommended["price_vnd"])
    rec_gb = int(recommended["data_gb"])
    cur_price = int(current_pkg["price_vnd"])
    cur_gb = int(current_pkg["data_gb"])

    # 1. Context / Real-time triggers
    if just_topped_up:
        add_rule(
            "R_RECENT_TOPUP",
            "FINANCIAL",
            "Vừa nạp tiền thành công",
            "Bạn vừa nạp tiền thành công vào tài khoản.",
            priority=98,
        )

    if remaining_data_mb == 0 and "remaining_data_mb" not in missing_features:
        add_rule(
            "R_QUOTA_EXHAUSTED",
            "DATA_USAGE",
            "Đã hết data tốc độ cao",
            "Gói hiện tại của bạn đã hết lưu lượng data tốc độ cao.",
            priority=96,
        )

    if (
        expiry_days is not None
        and "expiry_days" not in missing_features
        and int(expiry_days) <= 3
    ):
        add_rule(
            "R_EXPIRING_SOON",
            "DATA_USAGE",
            "Gói cước sắp hết hạn",
            f"Gói {current_pkg_code} chỉ còn {int(expiry_days)} ngày sử dụng, nâng cấp ngay để không bị gián đoạn.",
            priority=82,
        )

    # 2. Data usage pressure & peak consumption rules
    if "data_pressure" not in missing_features and data_pressure >= 2.0:
        add_rule(
            "R_HIGH_DATA_PRESSURE",
            "DATA_USAGE",
            "Áp lực sử dụng data rất cao",
            f"Áp lực sử dụng data cao (gấp {data_pressure:.1f} lần định mức gói hiện tại).",
            priority=92,
        )
    elif "data_pressure" not in missing_features and data_pressure >= 1.0:
        add_rule(
            "R_MODERATE_DATA_PRESSURE",
            "DATA_USAGE",
            "Thường xuyên vượt định mức",
            f"Lưu lượng sử dụng thường xuyên vượt ngưỡng gói hiện tại ({data_pressure:.1f}x).",
            priority=84,
        )

    if "max_data_day" not in missing_features and max_data_day >= 2000:
        add_rule(
            "R_PEAK_DAY_USAGE",
            "DATA_USAGE",
            "Ngày cao điểm dùng nhiều data",
            f"Ngày dùng cao điểm lên tới {max_data_day / 1024:.1f} GB/ngày.",
            priority=80,
        )

    # 3. Financial & Affordability rules
    if (
        "remaining_balance" not in missing_features
        and remaining_balance >= rec_price
    ):
        add_rule(
            "R_SUFFICIENT_BALANCE",
            "FINANCIAL",
            "Đủ số dư nâng cấp ngay",
            f"Số dư tài khoản hiện tại ({remaining_balance:,.0f}đ) đủ để nâng cấp ngay.",
            priority=88,
        )
    elif (
        "topup_avg_amount" not in missing_features
        and topup_avg >= rec_price * 0.7
    ):
        add_rule(
            "R_TOPUP_CAPACITY",
            "FINANCIAL",
            "Phù hợp thói quen nạp tiền",
            f"Mức nạp trung bình ({topup_avg:,.0f}đ/tháng) phù hợp với giá gói {rec_price:,}đ.",
            priority=75,
        )

    if (
        "price_sensitivity" not in missing_features
        and price_sensitivity >= 1.0
        and (rec_price - cur_price) <= 100_000
    ):
        add_rule(
            "R_PRICE_SENSITIVE_FIT",
            "FINANCIAL",
            "Mức tăng chi phí hợp lý",
            f"Chi phí chỉ tăng thêm {rec_price - cur_price:,}đ/tháng, phù hợp với nhu cầu tối ưu ngân sách của bạn.",
            priority=72,
        )

    # 4. Package value & Device technology rules
    cur_cost_per_gb = cur_price / max(cur_gb, 1)
    rec_cost_per_gb = rec_price / max(rec_gb, 1)
    if rec_cost_per_gb < cur_cost_per_gb:
        data_mult = rec_gb / max(cur_gb, 1)
        add_rule(
            "R_VALUE_UPGRADE",
            "PACKAGE_FIT",
            "Đơn giá data tiết kiệm hơn",
            (
                f"Dung lượng tăng {data_mult:.1f}x ({cur_gb}GB lên {rec_gb}GB) với đơn giá "
                f"rẻ hơn ({rec_cost_per_gb:,.0f}đ/GB so với {cur_cost_per_gb:,.0f}đ/GB)."
            ),
            priority=78,
        )

    if device_5g == 1 and recommended["requires_5g"]:
        add_rule(
            "R_5G_DEVICE_FIT",
            "DEVICE_TECH",
            "Tận dụng thiết bị 5G",
            "Thiết bị của bạn hỗ trợ 5G, tận dụng tối đa tốc độ gói mới.",
            priority=85,
        )

    # 5. Behavior & Legacy Mapping rules
    if "promo_sms_open_rate" not in missing_features and promo_rate >= 0.4:
        add_rule(
            "R_PROMO_ENGAGEMENT",
            "BEHAVIOR",
            "Quan tâm ưu đãi gói cước",
            "Bạn thường xuyên quan tâm các chương trình ưu đãi gói cước.",
            priority=60,
        )

    if mapping_note:
        add_rule(
            "R_LEGACY_MAPPING",
            "PACKAGE_FIT",
            "Ánh xạ từ gói cũ gần nhất",
            mapping_note,
            priority=70,
        )

    if not reason_details:
        add_rule(
            "R_AI_CONFIDENCE",
            "PACKAGE_FIT",
            "Độ phù hợp AI cao",
            f"Mô hình AI dự đoán mức độ phù hợp đạt {recommended['probability'] * 100:.1f}%.",
            priority=65,
        )

    reason_details.sort(key=lambda item: item["priority"], reverse=True)
    reasons = [item["detail"] for item in reason_details]

    top_reasons_text = " ".join(reasons[:2])
    prefix = "Bạn vừa nạp tiền! " if just_topped_up else "Dựa trên thói quen sử dụng của bạn, "
    chatbot_message = (
        f"{prefix}hệ thống gợi ý nâng cấp từ {current_pkg_code} lên "
        f"{recommended['package_name']} ({rec_gb}GB/tháng - "
        f"{rec_price:,}đ). Lý do: {top_reasons_text} "
        f"Bạn có muốn đăng ký ngay không?"
    )
    return reasons, reason_details, chatbot_message
