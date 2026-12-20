"""XGBoost model loading and inference service."""

import asyncio
import json
from typing import Any

import joblib
import numpy as np

from app.business_rules import apply_business_rules, generate_reasons
from app.config import (
    MAX_CONCURRENT_INFERENCE,
    METADATA_PATH,
    MODEL_PATH,
    PACKAGE_CATALOG,
    XGBOOST_NTHREAD,
)
from app.package_store import (
    get_package,
    legacy_tier_for_package,
    list_packages,
    map_legacy_package_to_real,
)

NEUTRAL_FEATURE_DEFAULTS = {
    "data_pressure": 1.0,
    "device_5g_support": 0,
    "max_data_day": 0.0,
    "price_sensitivity": 0.8,
    "topup_avg_amount": 0.0,
    "promo_sms_open_rate": 0.0,
    "remaining_balance": 0.0,
    "age": 30,
}

GENERIC_PACKAGE_CODES = {
    "50K", "60K", "75K", "95K", "120K", "150K",
    "5G150", "5G200", "5G300",
}


class UpsellModelService:
    """Wraps the trained XGBoost model and business rules pipeline."""

    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run train_model.py first."
            )
        bundle = joblib.load(MODEL_PATH)
        self.model = bundle["model"]
        self.label_encoder = bundle["label_encoder"]
        self.feature_columns: list[str] = bundle["feature_columns"]
        self.package_order: dict[str, int] = bundle["package_order"]

        # Limit in-memory XGBoost inference threads for predictable RAM/CPU on Render Free
        if hasattr(self.model, "set_params"):
            self.model.set_params(n_jobs=XGBOOST_NTHREAD)
        if hasattr(self.model, "get_booster"):
            self.model.get_booster().set_param("nthread", XGBOOST_NTHREAD)

        self.max_concurrent_inference = MAX_CONCURRENT_INFERENCE
        self._inference_semaphore: asyncio.Semaphore | None = None

        self.metadata: dict[str, Any] = {}
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._inference_semaphore is None:
            self._inference_semaphore = asyncio.Semaphore(self.max_concurrent_inference)
        return self._inference_semaphore

    def _normalize_features(
        self,
        features: dict[str, Any],
        current_package: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], list[str]]:
        normalized = dict(features)
        missing: list[str] = []
        for field, default in NEUTRAL_FEATURE_DEFAULTS.items():
            if normalized.get(field) is None:
                normalized[field] = default
                missing.append(field)

        if normalized["device_5g_support"] not in (0, 1):
            normalized["device_5g_support"] = 0
            missing.append("device_5g_support")

        if normalized.get("recently_cancelled_packages") is None:
            normalized["recently_cancelled_packages"] = []
            missing.append("recently_cancelled_packages")
        if normalized.get("deprecated_packages") is None:
            normalized["deprecated_packages"] = []

        if normalized.get("remaining_data_mb") is None:
            normalized["remaining_data_mb"] = -1.0
        if normalized.get("last_topup_at") is None:
            normalized["last_topup_at"] = None

        current_code = normalized.get("current_package")
        legacy_package = PACKAGE_CATALOG.get(current_code)
        current_price = (
            int(current_package["price_kip"])
            if current_package
            else int(legacy_package["price_vnd"])
        )
        if normalized.get("balance_to_price") is None:
            normalized["balance_to_price"] = (
                float(normalized["remaining_balance"]) / current_price
            )
        normalized["missing_features"] = sorted(set(missing))
        return normalized, normalized["missing_features"]

    def _fallback_metadata(
        self,
        result: dict[str, Any],
        missing_features: list[str],
        fallback_reason: str | None = None,
    ) -> dict[str, Any]:
        if not missing_features and not fallback_reason:
            return result

        labels = {
            "data_pressure": "áp lực sử dụng data",
            "device_5g_support": "khả năng hỗ trợ 5G",
            "max_data_day": "mức dùng data cao nhất/ngày",
            "price_sensitivity": "độ nhạy giá",
            "topup_avg_amount": "mức nạp trung bình",
            "promo_sms_open_rate": "tỷ lệ quan tâm khuyến mãi",
            "remaining_balance": "số dư",
            "age": "độ tuổi",
            "recently_cancelled_packages": "lịch sử gói vừa hủy",
            "deprecated_packages": "danh sách gói không muốn gợi ý",
        }
        missing_text = ", ".join(labels.get(name, name) for name in missing_features)
        reason = fallback_reason
        if missing_text:
            default_note = (
                f"Thiếu {missing_text}; hệ thống dùng giá trị trung tính nên "
                "gợi ý chỉ mang tính tham khảo."
            )
            reason = f"{default_note} {fallback_reason or ''}".strip()

        result["is_personalized"] = False
        result["fallback_used"] = True
        result["fallback_reason"] = reason
        result["requires_confirmation_before_register"] = any(
            field in missing_features
            for field in (
                "current_package",
                "device_5g_support",
                "remaining_balance",
                "recently_cancelled_packages",
            )
        )
        result.setdefault("reasons", []).insert(0, reason)
        result.setdefault("reason_details", []).insert(
            0,
            {
                "rule_id": "R_FEATURE_FALLBACK",
                "category": "PACKAGE_FIT",
                "title": "Gợi ý dựa trên dữ liệu mặc định",
                "detail": reason,
                "priority": 99,
            },
        )
        message = result.get("chatbot_message", "")
        result["chatbot_message"] = f"Lưu ý: {reason} {message}".strip()
        return result

    def _generic_fallback(self, features: dict[str, Any]) -> dict[str, Any]:
        device_5g = features.get("device_5g_support")
        device_5g = int(device_5g) if device_5g in (0, 1) else 0
        cancelled = set(features.get("recently_cancelled_packages") or [])
        deprecated = set(features.get("deprecated_packages") or [])
        balance_value = features.get("remaining_balance")
        remaining_balance = float(balance_value) if balance_value is not None else 0.0

        packages = [
            package
            for package in list_packages(active_only=True)
            if package["code"] in GENERIC_PACKAGE_CODES
            and package["cycle_days"] == 30
            and package["code"] not in cancelled
            and package["code"] not in deprecated
            and (device_5g == 1 or not package["requires_5g"])
        ]
        packages.sort(key=lambda package: (package["price_kip"], -package["data_gb"]))
        candidates = [
            {
                "package_code": package["code"],
                "package_name": package["name"],
                "price_vnd": int(package["price_kip"]),
                "data_gb": float(package["data_gb"]),
                "requires_5g": package["requires_5g"],
                "probability": 0.0,
                "similarity_score": None,
                "matched_from_legacy": None,
                "affordable_now": remaining_balance >= package["price_kip"],
                "description": package["description"],
            }
            for package in packages[:3]
        ]
        package_summary = ", ".join(
            f"{package['package_name']} ({package['package_code']}, "
            f"{package['data_gb']:g}GB, {package['price_vnd']:,.0f}đ)"
            for package in candidates
        )
        reason = (
            "Chưa xác định được gói hiện tại nên chưa thể xác nhận đây là gói nâng cấp. "
            "Đang hiển thị tối đa 3 gói data tháng phổ thông; cần xác nhận gói hiện tại "
            "và thông tin thiết bị trước khi đăng ký."
        )
        if package_summary:
            reason += f" Gợi ý mặc định tham khảo: {package_summary}."
        if not candidates:
            reason += " Hiện không có gói data tháng đang hoạt động phù hợp để hiển thị."

        result = {
            "action_type": "NONE",
            "pipeline_branch": "BRANCH_B_AI_UPSELL",
            "fast_check_reason": None,
            "current_package": None,
            "recommended_package": candidates[0] if candidates else None,
            "alternative_packages": candidates[1:],
            "filtered_out": [],
            "reasons": [reason],
            "reason_details": [{
                "rule_id": "R_GENERIC_FALLBACK",
                "category": "PACKAGE_FIT",
                "title": "Gợi ý phổ thông, chưa cá nhân hóa",
                "detail": reason,
                "priority": 100,
            }],
            "mapping_note": None,
            "chatbot_message": reason,
            "can_upsell": False,
            "is_personalized": False,
            "fallback_used": True,
            "fallback_reason": reason,
            "requires_confirmation_before_register": True,
        }
        return result

    async def predict_upsell_async(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run CPU-bound XGBoost inference in a worker thread with bounded concurrency."""
        async with self._get_semaphore():
            return await asyncio.to_thread(self.predict_upsell, features)

    def predict_upsell(self, features: dict[str, Any]) -> dict[str, Any]:
        original_current_pkg = features.get("current_package")
        current_package_info = (
            get_package(original_current_pkg)
            if isinstance(original_current_pkg, str) and original_current_pkg.strip()
            else None
        )
        if (
            current_package_info is None
            and original_current_pkg not in PACKAGE_CATALOG
        ):
            generic_features = {**features, "current_package": None}
            return self._generic_fallback(generic_features)

        current_pkg = legacy_tier_for_package(original_current_pkg)
        features, missing_features = self._normalize_features(
            features,
            current_package_info,
        )
        balance_to_price = float(features["balance_to_price"])

        row = {
            "current_package_encoded": self.package_order[current_pkg],
            "data_pressure": float(features["data_pressure"]),
            "device_5g_support": int(features["device_5g_support"]),
            "max_data_day": float(features["max_data_day"]),
            "price_sensitivity": float(features["price_sensitivity"]),
            "topup_avg_amount": float(features["topup_avg_amount"]),
            "promo_sms_open_rate": float(features["promo_sms_open_rate"]),
            "balance_to_price": float(balance_to_price),
            "remaining_balance": float(features["remaining_balance"]),
            "age": int(features["age"]),
        }

        X_input = np.asarray(
            [[row[column] for column in self.feature_columns]],
            dtype=np.float32,
        )
        probs_array = self.model.predict_proba(X_input)[0]
        probabilities = {
            str(cls_name): float(prob)
            for cls_name, prob in zip(self.label_encoder.classes_, probs_array)
        }

        if not set(probabilities).issubset(PACKAGE_CATALOG):
            return self._predict_real_catalog(
                features=features,
                current_tier=current_pkg,
                probabilities=probabilities,
                balance_to_price=float(balance_to_price),
            )

        valid_candidates, filtered_out, mapping_note = apply_business_rules(
            probabilities=probabilities,
            current_package=current_pkg,
            device_5g_support=int(features["device_5g_support"]),
            recently_cancelled_packages=features.get("recently_cancelled_packages", []),
            remaining_balance=float(features["remaining_balance"]),
            price_sensitivity=float(features["price_sensitivity"]),
            data_pressure=float(features["data_pressure"]),
            deprecated_packages=features.get("deprecated_packages", []),
        )

        real_candidates: list[dict[str, Any]] = []
        seen_real_codes: set[str] = set()
        for candidate in valid_candidates:
            real = map_legacy_package_to_real(
                candidate["package_code"],
                original_current_pkg,
            )
            if real and real["code"] not in seen_real_codes:
                seen_real_codes.add(real["code"])
                real_candidates.append(
                    {
                        "package_code": real["code"],
                        "package_name": real["name"],
                        "price_vnd": real["price_kip"],
                        "data_gb": real["data_gb"],
                        "requires_5g": real["requires_5g"],
                        "probability": candidate["probability"],
                        "similarity_score": candidate["similarity_score"],
                        "matched_from_legacy": candidate["package_code"],
                        "affordable_now": float(features["remaining_balance"]) >= real["price_kip"],
                        "description": real["description"],
                        "is_active": real["is_active"],
                        "cycle_days": real["cycle_days"],
                        "price_display": real["price_display"],
                        "product_line": real["product_line"],
                    }
                )

        recommended = real_candidates[0] if real_candidates else None
        alternatives = real_candidates[1:] if len(real_candidates) > 1 else []

        enriched_features = {
            **features,
            "current_package": original_current_pkg,
            "balance_to_price": balance_to_price,
        }
        reasons, reason_details, chatbot_message = generate_reasons(
            enriched_features,
            recommended,
            mapping_note=mapping_note,
            current_package_info=current_package_info,
        )

        result = {
            "action_type": "UPSELL" if recommended is not None else "NONE",
            "pipeline_branch": "BRANCH_B_AI_UPSELL",
            "fast_check_reason": None,
            "current_package": original_current_pkg,
            "recommended_package": recommended,
            "alternative_packages": alternatives,
            "filtered_out": filtered_out,
            "reasons": reasons,
            "reason_details": reason_details,
            "mapping_note": mapping_note,
            "chatbot_message": chatbot_message,
            "can_upsell": recommended is not None,
        }
        confirmation_required = any(
            field in missing_features
            for field in (
                "remaining_balance",
                "device_5g_support",
                "recently_cancelled_packages",
            )
        )
        reason = (
            "Cần xác nhận số dư, thiết bị hoặc lịch sử hủy gói trước khi đăng ký."
            if confirmation_required
            else None
        )
        return self._fallback_metadata(result, missing_features, reason)

    def _predict_real_catalog(
        self,
        features: dict[str, Any],
        current_tier: str,
        probabilities: dict[str, float],
        balance_to_price: float,
    ) -> dict[str, Any]:
        current_code = str(features["current_package"])
        current_package = get_package(current_code)
        current_price = (
            int(current_package["price_kip"])
            if current_package
            else PACKAGE_CATALOG[current_tier]["price_vnd"]
        )
        cancelled = set(features.get("recently_cancelled_packages", []))
        deprecated = set(features.get("deprecated_packages", []))
        device_5g = int(features["device_5g_support"])
        price_sensitivity = float(features["price_sensitivity"])
        data_pressure = float(features["data_pressure"])
        balance = float(features["remaining_balance"])
        catalog = {package["code"]: package for package in list_packages()}
        candidates: list[dict[str, Any]] = []
        filtered_out: list[dict[str, Any]] = []

        for code, probability in probabilities.items():
            package = catalog.get(code)
            violated: str | None = None
            if package is None:
                violated = "Rule 0: Gói không có trong danh mục hiện hành."
            elif not package["is_active"] or code in deprecated:
                violated = f"Rule 0: Gói {code} đã ngừng kinh doanh."
            elif package["price_kip"] <= current_price:
                violated = "Rule 2: Giá gói không cao hơn gói hiện tại."
            elif package["requires_5g"] and device_5g == 0:
                violated = "Rule 1: Thiết bị chỉ hỗ trợ 4G, không gợi ý gói 5G."
            elif code in cancelled:
                violated = "Rule 3: Khách hàng vừa hủy gói cước này."
            else:
                target_tier = legacy_tier_for_package(code)
                tier_jump = (
                    self.package_order.get(target_tier, 0)
                    - self.package_order.get(current_tier, 0)
                )
                if price_sensitivity >= 1.2 and tier_jump > 2 and data_pressure < 3.0:
                    violated = "Rule 5: Tránh nhảy quá nhiều bậc với khách nhạy cảm về giá."

            if violated:
                filtered_out.append({
                    "package_code": code,
                    "probability": round(probability, 4),
                    "rule_violated": violated,
                })
                continue

            affordable = balance >= package["price_kip"]
            candidates.append({
                "package_code": code,
                "package_name": package["name"],
                "price_vnd": int(package["price_kip"]),
                "data_gb": float(package["data_gb"]),
                "requires_5g": package["requires_5g"],
                "probability": round(probability, 4),
                "similarity_score": None,
                "matched_from_legacy": None,
                "affordable_now": affordable,
                "description": package["description"],
                "is_active": package["is_active"],
                "cycle_days": package["cycle_days"],
                "price_display": package["price_display"],
                "product_line": package["product_line"],
            })

        candidates.sort(
            key=lambda item: (
                item["probability"] + (0.15 if item["affordable_now"] else 0.0),
                item["probability"],
            ),
            reverse=True,
        )
        fallback_reason = None
        if not candidates:
            fallback_candidates = []
            for package in catalog.values():
                if (
                    package["code"] not in GENERIC_PACKAGE_CODES
                    or not package["is_active"]
                    or package["cycle_days"] != 30
                    or package["price_kip"] <= current_price
                    or package["code"] in cancelled
                    or package["code"] in deprecated
                    or (package["requires_5g"] and device_5g == 0)
                ):
                    continue
                target_tier = legacy_tier_for_package(package["code"])
                tier_jump = (
                    self.package_order.get(target_tier, 0)
                    - self.package_order.get(current_tier, 0)
                )
                if price_sensitivity >= 1.2 and tier_jump > 2.0 and data_pressure < 3.0:
                    continue
                fallback_candidates.append(package)

            fallback_candidates.sort(
                key=lambda package: (package["price_kip"], -package["data_gb"])
            )
            for package in fallback_candidates[:3]:
                candidates.append({
                    "package_code": package["code"],
                    "package_name": package["name"],
                    "price_vnd": int(package["price_kip"]),
                    "data_gb": float(package["data_gb"]),
                    "requires_5g": package["requires_5g"],
                    "probability": 0.0,
                    "similarity_score": None,
                    "matched_from_legacy": None,
                    "affordable_now": balance >= package["price_kip"],
                    "description": package["description"],
                    "is_active": package["is_active"],
                    "cycle_days": package["cycle_days"],
                    "price_display": package["price_display"],
                    "product_line": package["product_line"],
                })
            if fallback_candidates:
                fallback_reason = (
                    "Mô hình không có gói dự đoán hợp lệ; đã dùng luật dự phòng để "
                    "chọn các gói tháng đang hoạt động, tương thích thiết bị và có "
                    "giá cao hơn gói hiện tại."
                )

        filtered_out.sort(key=lambda item: item["probability"], reverse=True)
        recommended = candidates[0] if candidates else None
        alternatives = candidates[1:]
        reason_features = {
            **features,
            "current_package": current_code if current_package else current_tier,
            "balance_to_price": balance_to_price,
        }
        reasons, reason_details, chatbot_message = generate_reasons(
            reason_features,
            recommended,
            current_package_info=current_package,
        )
        result = {
            "action_type": "UPSELL" if recommended else "NONE",
            "pipeline_branch": "BRANCH_B_AI_UPSELL",
            "fast_check_reason": None,
            "current_package": current_code,
            "recommended_package": recommended,
            "alternative_packages": alternatives,
            "filtered_out": filtered_out,
            "reasons": reasons,
            "reason_details": reason_details,
            "mapping_note": None,
            "chatbot_message": chatbot_message,
            "can_upsell": recommended is not None,
        }
        missing_features = features.get("missing_features", [])
        requires_confirmation = any(
            field in missing_features
            for field in (
                "remaining_balance",
                "device_5g_support",
                "recently_cancelled_packages",
            )
        )
        confirmation_reason = (
            "Cần xác nhận số dư, thiết bị hoặc lịch sử hủy gói trước khi đăng ký."
            if requires_confirmation
            else None
        )
        combined_fallback_reason = " ".join(
            reason for reason in (fallback_reason, confirmation_reason) if reason
        ) or None
        return self._fallback_metadata(
            result,
            missing_features,
            combined_fallback_reason,
        )
