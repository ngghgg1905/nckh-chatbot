"""Async Backend Orchestrator implementing Pipeline.txt."""

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

from app.business_rules import get_eligible_upsell_packages
from app.config import PACKAGE_CATALOG
from app.model_service import UpsellModelService


def _registered_within_24h(last_registered_at: Optional[str]) -> bool:
    if not last_registered_at:
        return False
    try:
        dt = datetime.fromisoformat(last_registered_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        hours = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
        return 0.0 <= hours < 24.0
    except ValueError:
        return False


async def _fetch_static_features(customer: dict[str, Any]) -> dict[str, Any]:
    """Simulate async Redis Feature Store lookup."""
    await asyncio.sleep(0)
    return {
        "age": customer["age"],
        "topup_avg_amount": customer["topup_avg_amount"],
        "price_sensitivity": customer["price_sensitivity"],
        "promo_sms_open_rate": customer["promo_sms_open_rate"],
        "device_5g_support": customer["device_5g_support"],
        "max_data_day": customer["max_data_day"],
        "data_pressure": customer["data_pressure"],
        "current_package": customer["current_package"],
        "recently_cancelled_packages": customer.get("recently_cancelled_packages", []),
    }


async def _fetch_realtime_ocs(customer: dict[str, Any]) -> dict[str, Any]:
    """Simulate async OCS / Core System real-time balance & data lookup."""
    await asyncio.sleep(0)
    return {
        "remaining_balance": float(customer["remaining_balance"]),
        "remaining_data_mb": float(customer.get("remaining_data_mb", 0.0)),
        "expiry_days": int(customer.get("expiry_days", 5)),
        "last_topup_at": customer.get("last_topup_at"),
    }


def _get_min_upsell_price(current_package: str, device_5g_support: int) -> Optional[int]:
    current_price = PACKAGE_CATALOG[current_package]["price_vnd"]
    eligible_prices = [
        pkg["price_vnd"]
        for pkg in PACKAGE_CATALOG.values()
        if pkg.get("is_active", True)
        and pkg["price_vnd"] > current_price
        and not (pkg["requires_5g"] and device_5g_support == 0)
    ]
    return min(eligible_prices) if eligible_prices else None


async def run_recommendation_pipeline(
    customer: dict[str, Any],
    model_service: UpsellModelService,
    context: str = "Open_Chat",
) -> dict[str, Any]:
    """Execute the full Pipeline.txt flow:
    1.1 Fast Check Layer -> 2. Async Data Gathering -> 3. Logic Branching -> 4/5. AI + Rules.
    """
    current_pkg = customer["current_package"]

    # Stage (1.1): Fast Check Layer
    if customer.get("is_blacklisted"):
        return {
            "action_type": "NONE",
            "pipeline_branch": "FAST_CHECK_STOP",
            "fast_check_reason": "Khách hàng nằm trong danh sách từ chối nhận quảng cáo (Blacklist).",
            "current_package": current_pkg,
            "recommended_package": None,
            "alternative_packages": [],
            "filtered_out": [],
            "reasons": [],
            "reason_details": [],
            "mapping_note": None,
            "chatbot_message": "",
            "can_upsell": False,
        }

    if _registered_within_24h(customer.get("last_registered_at")):
        return {
            "action_type": "NONE",
            "pipeline_branch": "FAST_CHECK_STOP",
            "fast_check_reason": "Khách hàng vừa đăng ký gói cước trong vòng 24 giờ qua.",
            "current_package": current_pkg,
            "recommended_package": None,
            "alternative_packages": [],
            "filtered_out": [],
            "reasons": [],
            "reason_details": [],
            "mapping_note": None,
            "chatbot_message": "",
            "can_upsell": False,
        }

    # Stage (2): Async Data Gathering (Static Redis + Real-time OCS)
    static_features, realtime_ocs = await asyncio.gather(
        _fetch_static_features(customer),
        _fetch_realtime_ocs(customer),
    )

    balance = realtime_ocs["remaining_balance"]
    eligible_packages, pre_filtered_out = get_eligible_upsell_packages(
        current_package=current_pkg,
        device_5g_support=int(static_features["device_5g_support"]),
        recently_cancelled_packages=static_features.get("recently_cancelled_packages", []),
        price_sensitivity=float(static_features["price_sensitivity"]),
        data_pressure=float(static_features["data_pressure"]),
    )

    # Stage (3.0): No eligible upsell package exists -> do NOT ask for top-up & do NOT call AI
    if not eligible_packages:
        return {
            "action_type": "NONE",
            "pipeline_branch": "FAST_CHECK_STOP",
            "fast_check_reason": (
                "Không còn gói cước nâng cấp hợp lệ theo điều kiện thiết bị và quy tắc nghiệp vụ."
            ),
            "current_package": current_pkg,
            "recommended_package": None,
            "alternative_packages": [],
            "filtered_out": pre_filtered_out,
            "reasons": [
                "Hiện chưa có gói cước nâng cấp phù hợp theo điều kiện thiết bị và quy tắc nghiệp vụ."
            ],
            "reason_details": [
                {
                    "rule_id": "R_NO_UPSELL",
                    "category": "PACKAGE_FIT",
                    "title": "Gói hiện tại đã tối ưu",
                    "detail": (
                        "Hiện chưa có gói cước nâng cấp phù hợp theo điều kiện thiết bị và quy tắc nghiệp vụ."
                    ),
                    "priority": 100,
                }
            ],
            "mapping_note": None,
            "chatbot_message": (
                "Hiện tại gói cước bạn đang sử dụng đã tối ưu với thiết bị và nhu cầu của bạn."
            ),
            "can_upsell": False,
        }

    min_upsell_price = min(pkg["price_vnd"] for pkg in eligible_packages)

    # Stage (3): Logic Branching
    if balance < min_upsell_price:
        # NHÁNH A: "HẾT TIỀN" -> Do NOT call AI Model; Rule-based Top-up / Advance prompt
        shortfall = min_upsell_price - balance
        return {
            "action_type": "TOPUP_OR_ADVANCE",
            "pipeline_branch": "BRANCH_A_LOW_BALANCE",
            "fast_check_reason": None,
            "current_package": current_pkg,
            "recommended_package": None,
            "alternative_packages": [],
            "filtered_out": [],
            "reasons": [
                f"Số dư hiện tại ({balance:,.0f}đ) chưa đủ mức tối thiểu để nâng cấp gói ({min_upsell_price:,}đ).",
                f"Cần nạp thêm tối thiểu {shortfall:,.0f}đ để đủ điều kiện nâng cấp.",
            ],
            "reason_details": [
                {
                    "rule_id": "R_LOW_BALANCE",
                    "category": "FINANCIAL",
                    "title": "Số dư chưa đủ nâng cấp",
                    "detail": f"Số dư hiện tại ({balance:,.0f}đ) chưa đủ mức tối thiểu để nâng cấp gói ({min_upsell_price:,}đ).",
                    "priority": 100,
                },
                {
                    "rule_id": "R_TOPUP_REQUIRED",
                    "category": "FINANCIAL",
                    "title": "Cần nạp thêm tiền",
                    "detail": f"Cần nạp thêm tối thiểu {shortfall:,.0f}đ để đủ điều kiện nâng cấp.",
                    "priority": 90,
                },
            ],
            "mapping_note": None,
            "chatbot_message": (
                f"Số dư tài khoản của bạn hiện còn {balance:,.0f}đ, chưa đủ để nâng cấp "
                f"gói cước (tối thiểu {min_upsell_price:,}đ). Bạn có muốn nạp thẻ hoặc "
                f"ứng tiền ngay để tiếp tục dùng data tốc độ cao không?"
            ),
            "can_upsell": False,
        }

    # NHÁNH B: "ĐỦ TIỀN" -> Merge Static + Real-time Balance & Run AI Inference
    current_price = PACKAGE_CATALOG[current_pkg]["price_vnd"]
    merged_features = {
        **static_features,
        **realtime_ocs,
        "balance_to_price": balance / current_price,
        "context": context,
    }
    return await model_service.predict_upsell_async(merged_features)
