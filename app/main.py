"""FastAPI application for Telecom Upsell AI Recommendation & Chatbot Backend."""

import asyncio
from contextlib import asynccontextmanager
import time
import uuid

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import (
    APP_ENV,
    MAX_CONCURRENT_INFERENCE,
    XGBOOST_NTHREAD,
    get_allowed_origins,
)
from app.customer_store import (
    check_db_health,
    get_customer,
    init_customer_db,
    list_customers,
    register_package,
    topup_customer,
)
from app.logging_config import setup_logging
from app.model_service import UpsellModelService
from app.package_store import list_packages, set_package_status
from app.pipeline import run_recommendation_pipeline
from app.schemas import (
    CustomerFeaturesRequest,
    CustomerProfile,
    CustomerRecommendResponse,
    PhoneRecommendRequest,
    RegisterPackageRequest,
    RegisterPackageResponse,
    TopupRequest,
    TopupResponse,
    UpsellRecommendationResponse,
    PackageStatusRequest,
)
from app.security import limit_inference, limit_transaction, verify_api_key

logger = setup_logging()
model_service: UpsellModelService | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model_service
    logger.info("Starting Telecom Upsell AI API (env=%s)", APP_ENV)
    total_customers = await asyncio.to_thread(init_customer_db)
    package_count = len(await asyncio.to_thread(list_packages))
    logger.info("Package catalog initialized successfully (packages=%d)", package_count)
    logger.info("Database initialized successfully (customers=%d)", total_customers)
    model_service = await asyncio.to_thread(UpsellModelService)
    logger.info(
        "XGBoost model loaded (classes=%d, nthread=%d, max_concurrent_inference=%d)",
        len(model_service.metadata.get("classes", [])),
        XGBOOST_NTHREAD,
        MAX_CONCURRENT_INFERENCE,
    )
    yield
    logger.info("Shutting down Telecom Upsell AI API")


app = FastAPI(
    title="Telecom Upsell AI API",
    description=(
        "Backend API sử dụng mô hình XGBoost + Business Rules Filtering để gợi ý "
        "nâng cấp gói cước viễn thông (Upsell) cho Chatbot / Frontend."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
)


def _safe_log_path(request: Request) -> str:
    route = request.scope.get("route")
    if route is not None and getattr(route, "path", None):
        return str(route.path)
    raw_path = request.url.path
    if raw_path.startswith("/api/v1/customers/"):
        return "/api/v1/customers/{identifier}"
    return raw_path


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        logger.error(
            "request_id=%s method=%s path=%s status=500 duration_ms=%.2f error_type=%s",
            request_id,
            request.method,
            _safe_log_path(request),
            duration_ms,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Đã xảy ra lỗi hệ thống nội bộ. Vui lòng thử lại sau.",
                "request_id": request_id,
            },
            headers={"X-Request-ID": request_id},
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
        request_id,
        request.method,
        _safe_log_path(request),
        response.status_code,
        duration_ms,
    )
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])
    logger.error(
        "request_id=%s unhandled_exception=%s path=%s",
        request_id,
        type(exc).__name__,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Đã xảy ra lỗi hệ thống nội bộ. Vui lòng thử lại sau.",
            "request_id": request_id,
        },
        headers={"X-Request-ID": request_id},
    )


def _get_service() -> UpsellModelService:
    if model_service is None:
        raise HTTPException(status_code=503, detail="AI model is not loaded yet.")
    return model_service


@app.get("/", tags=["System"])
def root_info():
    return {
        "service": "Telecom Upsell AI API",
        "version": app.version,
        "status": "ok" if model_service is not None else "starting",
        "docs_url": "/docs",
        "health_url": "/api/v1/health",
    }


@app.get("/api/v1/health", tags=["System"])
async def health_check():
    model_loaded = model_service is not None
    database_ok = await asyncio.to_thread(check_db_health)
    if not model_loaded or not database_ok:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "model_loaded": model_loaded,
                "database_ok": database_ok,
            },
        )
    return {
        "status": "ok",
        "model_loaded": True,
        "database_ok": True,
        "classes": model_service.metadata.get("classes", []),
    }


@app.get("/api/v1/model-info", tags=["System"])
def get_model_info():
    svc = _get_service()
    return svc.metadata


@app.get("/api/v1/packages", tags=["Catalog"])
def get_packages():
    return {"packages": list_packages()}


@app.patch(
    "/api/v1/packages/{code}/status",
    tags=["Catalog"],
    dependencies=[Depends(verify_api_key)],
)
def update_package_status(code: str, payload: PackageStatusRequest):
    package = set_package_status(code=code, is_active=payload.is_active)
    if not package:
        raise HTTPException(status_code=404, detail="Không tìm thấy gói cước.")
    return package


@app.get(
    "/api/v1/customers",
    response_model=list[CustomerProfile],
    tags=["Customers"],
    dependencies=[Depends(verify_api_key)],
)
def get_customers(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    return list_customers(limit=limit, offset=offset)


@app.get(
    "/api/v1/customers/{identifier}",
    response_model=CustomerProfile,
    tags=["Customers"],
    dependencies=[Depends(verify_api_key)],
)
def get_customer_detail(identifier: str):
    customer = (
        get_customer(customer_id=identifier)
        if identifier.upper().startswith("KH")
        else get_customer(phone_number=identifier)
    )
    if not customer:
        raise HTTPException(status_code=404, detail="Không tìm thấy khách hàng.")
    return customer


@app.post(
    "/api/v1/predict",
    response_model=UpsellRecommendationResponse,
    tags=["Recommendation"],
    summary="Dự đoán gói Upsell trực tiếp từ bộ 10 features",
    dependencies=[Depends(verify_api_key), Depends(limit_inference)],
)
async def predict_from_features(payload: CustomerFeaturesRequest):
    svc = _get_service()
    return await svc.predict_upsell_async(payload.model_dump())


@app.post(
    "/api/v1/recommend",
    response_model=CustomerRecommendResponse,
    tags=["Recommendation"],
    summary="Gợi ý gói Upsell theo số điện thoại/MSISDN hoặc mã khách hàng (theo Pipeline.txt)",
    dependencies=[Depends(verify_api_key), Depends(limit_inference)],
)
async def recommend_by_customer(payload: PhoneRecommendRequest):
    phone = payload.phone_number or payload.msisdn
    if not phone and not payload.customer_id:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng cung cấp phone_number, msisdn hoặc customer_id.",
        )

    customer = await asyncio.to_thread(
        get_customer,
        phone_number=phone,
        customer_id=payload.customer_id,
    )
    svc = _get_service()
    if not customer:
        recommendation = await svc.predict_upsell_async({"current_package": None})
        return {
            "context": payload.context,
            "customer": None,
            "recommendation": recommendation,
        }

    recommendation = await run_recommendation_pipeline(
        customer=customer,
        model_service=svc,
        context=payload.context,
    )
    return {
        "context": payload.context,
        "customer": customer,
        "recommendation": recommendation,
    }


@app.post(
    "/api/v1/topup",
    response_model=TopupResponse,
    tags=["Transactions"],
    summary="Nạp tiền giả lập vào tài khoản OCS (test kịch bản Nhánh A -> Nhánh B)",
    dependencies=[Depends(verify_api_key), Depends(limit_transaction)],
)
def topup_account(payload: TopupRequest):
    phone = payload.phone_number or payload.msisdn
    if not phone and not payload.customer_id:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng cung cấp phone_number, msisdn hoặc customer_id.",
        )

    try:
        return topup_customer(
            amount_vnd=payload.amount_vnd,
            phone_number=phone,
            customer_id=payload.customer_id,
        )
    except ValueError as exc:
        logger.warning("Topup rejected: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/api/v1/register",
    response_model=RegisterPackageResponse,
    tags=["Transactions"],
    summary="Đăng ký nâng cấp gói cước (nút 'Đăng ký ngay' trên Chatbot/FE)",
    dependencies=[Depends(verify_api_key), Depends(limit_transaction)],
)
def register_upsell_package(payload: RegisterPackageRequest):
    phone = payload.phone_number or payload.msisdn
    if not phone and not payload.customer_id:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng cung cấp phone_number, msisdn hoặc customer_id.",
        )

    try:
        return register_package(
            target_package=payload.target_package,
            phone_number=phone,
            customer_id=payload.customer_id,
        )
    except ValueError as exc:
        logger.warning("Register rejected: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
