"""End-to-end API verification script for Telecom Upsell AI Backend.

Runs against an isolated temporary SQLite database via DB_PATH so the active
runtime database (artifacts/customers.db) is never modified during testing.
Covers: Auth (X-API-Key & fail-closed), CORS, Rate Limiting, Root & Health,
Business Rules, Recommendation Pipeline, Concurrent Registration, Log Hygiene,
Cold Start, Restart Persistence, and Manual Reset.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import urllib.error
import urllib.request

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.schemas import PackageCandidate
from app.security import InMemoryRateLimiter
from app import package_store

RUNTIME_DB = BASE_DIR / "artifacts" / "customers.db"
PORT = 8009
BASE_URL = f"http://127.0.0.1:{PORT}"
TEST_API_KEY = "test-nckh-secret-key-9f3c7a"
ALLOWED_ORIGIN = "http://localhost:5173"
DISALLOWED_ORIGIN = "https://unauthorized.example.com"


def request_raw(
    method: str,
    path: str,
    body: dict | None = None,
    *,
    api_key: str | None = TEST_API_KEY,
    extra_headers: dict[str, str] | None = None,
):
    url = f"{BASE_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers: dict[str, str] = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if api_key is not None:
        headers["X-API-Key"] = api_key
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ct = resp.headers.get("Content-Type", "")
            parsed = json.loads(raw) if "application/json" in ct else raw
            return resp.status, parsed, dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = raw
        return err.code, parsed, dict(err.headers.items())


def request_json(
    method: str,
    path: str,
    body: dict | None = None,
    *,
    api_key: str | None = TEST_API_KEY,
):
    status, parsed, _ = request_raw(method, path, body, api_key=api_key)
    return status, parsed


def wait_for_server(proc: subprocess.Popen):
    for _ in range(40):
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            status, data = request_json("GET", "/api/v1/health", api_key=None)
            if status == 200 and isinstance(data, dict) and data.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("Server did not become healthy in time.")


def start_server(
    temp_db_path: Path,
    log_path: Path,
    *,
    api_key: str | None = TEST_API_KEY,
    app_env: str = "development",
    rate_limit: str = "500/minute",
    tx_rate_limit: str = "100/minute",
) -> tuple[subprocess.Popen, object]:
    env = os.environ.copy()
    env["DB_PATH"] = str(temp_db_path)
    env["APP_ENV"] = app_env
    env["ALLOWED_ORIGINS"] = f"{ALLOWED_ORIGIN},http://localhost:3000"
    env["RATE_LIMIT"] = rate_limit
    env["TRANSACTION_RATE_LIMIT"] = tx_rate_limit
    env["MAX_CONCURRENT_INFERENCE"] = "2"
    env["XGBOOST_NTHREAD"] = "2"
    if api_key is None:
        env.pop("API_KEY", None)
    else:
        env["API_KEY"] = api_key
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        cwd=str(BASE_DIR),
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
    )
    return proc, lf


def stop_server(proc: subprocess.Popen, lf) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    lf.close()


def run_api_and_scenario_tests():
    with tempfile.TemporaryDirectory(prefix="nckh_catalog_test_") as tmpdir:
        catalog_db = Path(tmpdir) / "catalog.db"
        assert package_store.init_package_db(catalog_db) == 48
        with patch(
            "app.package_store.init_package_db",
            side_effect=AssertionError("Catalog initialization repeated on read"),
        ):
            assert len(package_store.list_packages(db_path=catalog_db)) == 48
            assert package_store.get_package("50K", db_path=catalog_db) is not None

    candidate = PackageCandidate(
        package_code="FRACTIONAL",
        package_name="Fractional data package",
        price_vnd=10_000,
        data_gb=4.5,
        requires_5g=False,
        probability=0.5,
        description="",
        is_active=True,
        cycle_days=30,
        price_display="10.000đ",
        product_line="DATA",
    )
    assert candidate.data_gb == 4.5
    assert candidate.model_dump()["product_line"] == "DATA"

    limiter = InMemoryRateLimiter(limit=2, window_seconds=1)
    with patch("app.security.time.monotonic", side_effect=[100.0, 100.5, 102.0]):
        assert limiter.check("old-client") == (True, 0)
        assert limiter.check("old-client") == (True, 0)
        assert limiter.check("new-client") == (True, 0)
    assert "old-client" not in limiter._hits

    # 0. Root, Swagger UI, OpenAPI (public, no API key required)
    st, root, hdrs = request_raw("GET", "/", api_key=None)
    assert st == 200 and root["service"] == "Telecom Upsell AI API" and root["docs_url"] == "/docs", root
    assert "X-Request-ID" in {k: v for k, v in hdrs.items()} or "x-request-id" in {k.lower(): v for k, v in hdrs.items()}

    status, docs_html = request_json("GET", "/docs", api_key=None)
    assert status == 200 and "Swagger UI" in str(docs_html), "Swagger UI failed"

    status, openapi = request_json("GET", "/openapi.json", api_key=None)
    assert status == 200 and len(openapi.get("paths", {})) == 11, openapi

    # 1. Public system & catalog endpoints (no API key required)
    status, health = request_json("GET", "/api/v1/health", api_key=None)
    assert status == 200 and health["model_loaded"] is True and health["database_ok"] is True, health

    status, model_info = request_json("GET", "/api/v1/model-info", api_key=None)
    assert status == 200 and model_info["metrics_test"]["accuracy"] > 0.80, model_info

    status, pkgs = request_json("GET", "/api/v1/packages", api_key=None)
    assert status == 200 and len(pkgs["packages"]) == 48, pkgs
    pkg_map = {p["code"]: p for p in pkgs["packages"]}
    assert "5G300" in pkg_map and pkg_map["5G300"]["is_active"] is True

    status, disabled_package, _ = request_raw(
        "PATCH",
        "/api/v1/packages/50K/status",
        {"is_active": False},
    )
    assert status == 200 and disabled_package["is_active"] is False
    status, refreshed_packages = request_json("GET", "/api/v1/packages", api_key=None)
    refreshed_map = {p["code"]: p for p in refreshed_packages["packages"]}
    assert status == 200 and refreshed_map["50K"]["is_active"] is False
    status, enabled_package, _ = request_raw(
        "PATCH",
        "/api/v1/packages/50K/status",
        {"is_active": True},
    )
    assert status == 200 and enabled_package["is_active"] is True

    # 1b. Auth tests on protected endpoints (missing -> 401, wrong -> 403, valid -> 200)
    st_no_key, _ = request_json("GET", "/api/v1/customers", api_key=None)
    st_bad_key, _ = request_json("GET", "/api/v1/customers", api_key="wrong-key")
    st_no_rec, _ = request_json("POST", "/api/v1/recommend", {"msisdn": "0901000005"}, api_key=None)
    st_bad_reg, _ = request_json("POST", "/api/v1/register", {"msisdn": "0901000005", "target_package": "DATA20"}, api_key="wrong-key")
    assert st_no_key == 401 and st_bad_key == 403 and st_no_rec == 401 and st_bad_reg == 403

    # 1c. CORS tests (allowed vs disallowed origin)
    st_ok_cors, _, h_ok = request_raw("GET", "/api/v1/health", api_key=None, extra_headers={"Origin": ALLOWED_ORIGIN})
    h_ok_l = {k.lower(): v for k, v in h_ok.items()}
    assert st_ok_cors == 200 and h_ok_l.get("access-control-allow-origin") == ALLOWED_ORIGIN, h_ok_l
    assert h_ok_l.get("access-control-allow-credentials") != "true", h_ok_l

    st_bad_cors, _, h_bad = request_raw("GET", "/api/v1/health", api_key=None, extra_headers={"Origin": DISALLOWED_ORIGIN})
    h_bad_l = {k.lower(): v for k, v in h_bad.items()}
    assert st_bad_cors == 200 and "access-control-allow-origin" not in h_bad_l, h_bad_l

    st_patch_cors, _, h_patch = request_raw(
        "OPTIONS",
        "/api/v1/packages/50K/status",
        api_key=None,
        extra_headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    h_patch_l = {k.lower(): v for k, v in h_patch.items()}
    assert st_patch_cors == 200 and "PATCH" in h_patch_l.get(
        "access-control-allow-methods", ""
    ), h_patch_l

    # 2. Customers list & detail (auto-seeded 100 clean records)
    status, customers = request_json("GET", "/api/v1/customers?limit=100")
    assert status == 200 and len(customers) == 100, f"Expected 100 customers, got {len(customers)}"

    status, detail_id = request_json("GET", "/api/v1/customers/KH0005")
    status_ph, detail_ph = request_json("GET", "/api/v1/customers/0901000005")
    status_404, _ = request_json("GET", "/api/v1/customers/0999999999")
    assert status == 200 and status_ph == 200 and detail_id["customer_id"] == detail_ph["customer_id"]
    assert status_404 == 404

    # 3. Dedicated clean seed scenarios via POST /api/v1/recommend
    st, rec_5g = request_json("POST", "/api/v1/recommend", {"msisdn": "0901000005", "context": "Open_Chat"})
    assert st == 200 and rec_5g["recommendation"]["pipeline_branch"] == "BRANCH_B_AI_UPSELL", rec_5g
    assert rec_5g["recommendation"]["can_upsell"] is True, rec_5g

    st, rec_seed = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0001", "context": "Open_Chat"})
    assert st == 200 and rec_seed["customer"]["current_package"] == "95K", rec_seed
    assert not any("DATA30" in reason for reason in rec_seed["recommendation"]["reasons"]), rec_seed
    value_reason = next(
        detail["detail"]
        for detail in rec_seed["recommendation"]["reason_details"]
        if detail["rule_id"] == "R_VALUE_UPGRADE"
    )
    assert "40GB lên" in value_reason, rec_seed

    st, rec_4g = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0092", "context": "Open_Chat"})
    assert st == 200 and rec_4g["recommendation"]["pipeline_branch"] == "BRANCH_B_AI_UPSELL", rec_4g
    assert rec_4g["recommendation"]["recommended_package"]["requires_5g"] is False, rec_4g

    st, rec_50_5g = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0093", "context": "Open_Chat"})
    assert st == 200 and rec_50_5g["recommendation"]["recommended_package"]["requires_5g"] is True, rec_50_5g
    assert rec_50_5g["recommendation"]["recommended_package"]["package_code"] in {"5G200", "5G300"}, rec_50_5g

    st, rec_4g_max = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0094", "context": "Open_Chat"})
    assert st == 200 and rec_4g_max["recommendation"]["pipeline_branch"] == "FAST_CHECK_STOP", rec_4g_max
    assert rec_4g_max["recommendation"]["action_type"] == "NONE", rec_4g_max

    st, rec_bl = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0095", "context": "Open_Chat"})
    assert st == 200 and rec_bl["recommendation"]["pipeline_branch"] == "FAST_CHECK_STOP", rec_bl
    assert "Blacklist" in (rec_bl["recommendation"]["fast_check_reason"] or ""), rec_bl

    st, rec_r3 = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0097", "context": "Open_Chat"})
    assert st == 200 and rec_r3["recommendation"]["recommended_package"]["package_code"] != "150K", rec_r3
    assert any(
        x["package_code"] == "150K" and "Rule 3" in x["rule_violated"]
        for x in rec_r3["recommendation"]["filtered_out"]
    ), rec_r3

    st, rec_cd = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0099", "context": "Open_Chat"})
    assert st == 200 and rec_cd["recommendation"]["pipeline_branch"] == "FAST_CHECK_STOP", rec_cd

    st, rec_top = request_json("POST", "/api/v1/recommend", {"customer_id": "KH0100", "context": "Open_Chat"})
    assert st == 200 and rec_top["recommendation"]["pipeline_branch"] == "FAST_CHECK_STOP", rec_top

    st_400, _ = request_json("POST", "/api/v1/recommend", {})
    st_unknown, rec_unknown = request_json(
        "POST",
        "/api/v1/recommend",
        {"phone_number": "0999999999"},
    )
    unknown_recommendation = rec_unknown["recommendation"]
    assert st_400 == 400
    assert st_unknown == 200 and rec_unknown["customer"] is None
    assert unknown_recommendation["fallback_used"] is True
    assert unknown_recommendation["is_personalized"] is False
    assert unknown_recommendation["action_type"] == "NONE"
    assert unknown_recommendation["can_upsell"] is False
    assert unknown_recommendation["recommended_package"]["package_code"] == "50K"
    assert len(unknown_recommendation["alternative_packages"]) == 2
    assert unknown_recommendation["requires_confirmation_before_register"] is True

    # 4. Branch A (KH0054) -> Topup -> Branch B -> Register -> 24h Cooldown
    lb_phone = "0901000054"
    st, rec_a = request_json("POST", "/api/v1/recommend", {"msisdn": lb_phone, "context": "Open_Chat"})
    assert st == 200 and rec_a["recommendation"]["pipeline_branch"] == "BRANCH_A_LOW_BALANCE", rec_a
    orig_pressure = rec_a["customer"]["data_pressure"]
    original_package = rec_a["customer"]["current_package"]

    st, topup_res = request_json("POST", "/api/v1/topup", {"msisdn": lb_phone, "amount_vnd": 500000})
    assert st == 200 and topup_res["success"] is True, topup_res

    st_t422, _ = request_json("POST", "/api/v1/topup", {"msisdn": lb_phone, "amount_vnd": -1000})
    st_t400, _ = request_json("POST", "/api/v1/topup", {"msisdn": "0999999999", "amount_vnd": 50000})
    assert st_t422 == 422 and st_t400 == 400

    st, rec_b = request_json("POST", "/api/v1/recommend", {"msisdn": lb_phone, "context": "After_Topup"})
    assert st == 200 and rec_b["recommendation"]["pipeline_branch"] == "BRANCH_B_AI_UPSELL", rec_b
    assert "Bạn vừa nạp tiền!" in rec_b["recommendation"]["chatbot_message"], rec_b

    target_pkg = rec_b["recommendation"]["recommended_package"]["package_code"]
    st, reg_ok = request_json("POST", "/api/v1/register", {"msisdn": lb_phone, "target_package": target_pkg})
    assert st == 200 and reg_ok["success"] is True and reg_ok["new_package"] == target_pkg, reg_ok

    st, kh54_after = request_json("GET", f"/api/v1/customers/{lb_phone}")
    expected_pressure = round(
        orig_pressure
        * (pkg_map[original_package]["data_gb"] / pkg_map[target_pkg]["data_gb"]),
        4,
    )
    assert st == 200 and abs(kh54_after["data_pressure"] - expected_pressure) < 1e-4

    st, rec_stop = request_json("POST", "/api/v1/recommend", {"msisdn": lb_phone, "context": "Open_Chat"})
    assert st == 200 and rec_stop["recommendation"]["pipeline_branch"] == "FAST_CHECK_STOP", rec_stop

    # 4b. Register an active 5G package from the new catalog (KH0093)
    st, reg_5g = request_json("POST", "/api/v1/register", {"customer_id": "KH0093", "target_package": "5G300"})
    assert st == 200 and reg_5g["price_vnd"] == 300_000 and reg_5g["remaining_balance"] == 150_000.0

    # 4c. Register guardrails
    st_down, _ = request_json("POST", "/api/v1/register", {"msisdn": lb_phone, "target_package": "DATA5"})
    st_4g5g, _ = request_json("POST", "/api/v1/register", {"customer_id": "KH0094", "target_package": "5G300"})
    st_low, _ = request_json("POST", "/api/v1/register", {"customer_id": "KH0052", "target_package": "60K"})
    st_cancel, e_cancel = request_json("POST", "/api/v1/register", {"customer_id": "KH0097", "target_package": "150K"})
    st_bl, e_bl = request_json("POST", "/api/v1/register", {"customer_id": "KH0095", "target_package": "DATA20"})
    st_cd, e_cd = request_json("POST", "/api/v1/register", {"customer_id": "KH0099", "target_package": "DATA50"})
    assert st_down == 400 and st_4g5g == 400 and st_low == 400
    assert st_cancel == 400 and "Rule 3" in e_cancel.get("detail", "")
    assert st_bl == 400 and "Blacklist" in e_bl.get("detail", "")
    assert st_cd == 400 and "24" in e_cd.get("detail", "")

    # 4d. Concurrent /register on KH0024 (5 simultaneous -> 1 OK, 4 rejected)
    st_c24, kh24_before = request_json("GET", "/api/v1/customers/KH0024")
    assert st_c24 == 200 and kh24_before["current_package"] == "95K"

    def _attempt_register(_idx: int):
        return request_json("POST", "/api/v1/register", {"customer_id": "KH0024", "target_package": "150K"})

    with ThreadPoolExecutor(max_workers=5) as pool:
        concurrent_results = list(pool.map(_attempt_register, range(5)))

    assert sum(1 for c, _ in concurrent_results if c == 200) == 1
    assert sum(1 for c, _ in concurrent_results if c == 400) == 4
    _, kh24_after = request_json("GET", "/api/v1/customers/KH0024")
    assert kh24_after["remaining_balance"] == kh24_before["remaining_balance"] - 150000

    # 5. Direct /api/v1/predict + Business Rules + Legacy Mapping + validation
    base_feat = {
        "current_package": "DATA10",
        "data_pressure": 2.5,
        "device_5g_support": 1,
        "max_data_day": 3500.0,
        "price_sensitivity": 0.4,
        "topup_avg_amount": 200000.0,
        "promo_sms_open_rate": 0.5,
        "remaining_balance": 200000.0,
        "age": 26,
    }
    st, pred_ok = request_json("POST", "/api/v1/predict", base_feat)
    assert st == 200 and pred_ok["can_upsell"] is True
    predicted_package = pred_ok["recommended_package"]
    assert isinstance(predicted_package["data_gb"], float)
    assert all(
        field in predicted_package
        for field in ("is_active", "cycle_days", "price_display", "product_line")
    )

    st, pred_missing_features = request_json(
        "POST",
        "/api/v1/predict",
        {"current_package": "95K"},
    )
    assert st == 200 and pred_missing_features["recommended_package"] is not None
    assert pred_missing_features["fallback_used"] is True
    assert pred_missing_features["requires_confirmation_before_register"] is True
    assert not any(
        detail["rule_id"] in {
            "R_HIGH_DATA_PRESSURE",
            "R_MODERATE_DATA_PRESSURE",
            "R_PEAK_DAY_USAGE",
            "R_SUFFICIENT_BALANCE",
            "R_PROMO_ENGAGEMENT",
        }
        for detail in pred_missing_features["reason_details"]
    )

    st, pred_generic = request_json("POST", "/api/v1/predict", {})
    assert st == 200 and pred_generic["current_package"] is None, pred_generic
    assert pred_generic["recommended_package"]["package_code"] == "50K"
    assert len(pred_generic["alternative_packages"]) == 2
    assert pred_generic["can_upsell"] is False
    assert pred_generic["requires_confirmation_before_register"] is True
    assert "50K" in pred_generic["chatbot_message"]
    assert pred_generic["recommended_package"]["package_name"] in pred_generic["chatbot_message"]
    assert all(not package["requires_5g"] for package in [
        pred_generic["recommended_package"],
        *pred_generic["alternative_packages"],
    ])

    st, pred_r1 = request_json("POST", "/api/v1/predict", {**base_feat, "current_package": "DATA50", "device_5g_support": 0, "remaining_balance": 450000.0})
    assert st == 200 and pred_r1["can_upsell"] is False

    st, pred_r3 = request_json("POST", "/api/v1/predict", {**base_feat, "recently_cancelled_packages": ["150K"]})
    assert st == 200 and pred_r3["recommended_package"]["package_code"] != "150K"
    assert any(
        item["package_code"] == "150K" and "Rule 3" in item["rule_violated"]
        for item in pred_r3["filtered_out"]
    )

    st, pred_r0 = request_json("POST", "/api/v1/predict", {**base_feat, "deprecated_packages": ["120K"]})
    rec_r0 = pred_r0["recommended_package"]
    assert st == 200 and rec_r0["package_code"] != "120K"
    assert any(
        item["package_code"] == "120K" and "Rule 0" in item["rule_violated"]
        for item in pred_r0["filtered_out"]
    )
    assert pkg_map[rec_r0["package_code"]]["is_active"] is True

    st, pred_r5_d10 = request_json("POST", "/api/v1/predict", {**base_feat, "price_sensitivity": 1.5, "data_pressure": 2.0})
    r5_d10_blocked = [x["package_code"] for x in pred_r5_d10["filtered_out"] if "Rule 5" in x["rule_violated"]]
    assert st == 200 and "5G200" in r5_d10_blocked and "120K" not in r5_d10_blocked

    st, pred_r5_d5 = request_json("POST", "/api/v1/predict", {**base_feat, "current_package": "DATA5", "price_sensitivity": 1.5, "data_pressure": 2.0})
    r5_d5_blocked = [x["package_code"] for x in pred_r5_d5["filtered_out"] if "Rule 5" in x["rule_violated"]]
    assert st == 200 and "5G200" in r5_d5_blocked and "5G300" in r5_d5_blocked

    st_unknown, pred_unknown = request_json(
        "POST",
        "/api/v1/predict",
        {**base_feat, "current_package": "INVALID"},
    )
    assert st_unknown == 200 and pred_unknown["current_package"] is None
    assert pred_unknown["requires_confirmation_before_register"] is True


def main():
    runtime_md5_before = (
        hashlib.md5(RUNTIME_DB.read_bytes()).hexdigest() if RUNTIME_DB.exists() else None
    )

    with tempfile.TemporaryDirectory(prefix="nckh_test_db_") as tmpdir:
        tmp = Path(tmpdir)
        temp_db = tmp / "test_customers.db"

        # Phase 1: Cold start + Full API/Auth/CORS/Concurrency tests + Log hygiene
        log1 = tmp / "server1.log"
        proc, lf = start_server(temp_db, log1)
        try:
            wait_for_server(proc)
            assert temp_db.exists()
            run_api_and_scenario_tests()
        finally:
            stop_server(proc, lf)

        log1_text = log1.read_text(encoding="utf-8", errors="replace")
        app_log_lines = [line for line in log1_text.splitlines() if "nckh_upsell" in line]
        app_log_text = "\n".join(app_log_lines)
        assert TEST_API_KEY not in log1_text, "API key leaked into server logs!"
        assert "0901000005" not in app_log_text, "Customer phone leaked into app logs!"
        assert "0901000054" not in app_log_text, "Customer phone leaked into app logs!"
        assert "request_id=" in app_log_text, "Request ID missing from structured logs!"

        # Phase 2: Restart with existing DB (preserves data, no duplicate seed)
        proc2, lf2 = start_server(temp_db, tmp / "server2.log")
        try:
            wait_for_server(proc2)
            st, custs = request_json("GET", "/api/v1/customers?limit=100")
            assert st == 200 and len(custs) == 100
            st, kh54 = request_json("GET", "/api/v1/customers/0901000054")
            assert st == 200 and kh54["current_package"] != "DATA5" and kh54["last_registered_at"] is not None
        finally:
            stop_server(proc2, lf2)

        # Phase 3: Manual reset CLI restores temp DB cleanly
        reset_res = subprocess.run(
            [sys.executable, str(BASE_DIR / "scripts" / "reset_demo_db.py"), "--db-path", str(temp_db)],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "100 clean demo customers" in reset_res.stdout

        # Phase 4: Rate limiting (HTTP 429) & Production fail-closed auth (HTTP 503 when API_KEY missing)
        proc4, lf4 = start_server(temp_db, tmp / "server4.log", rate_limit="3/minute", tx_rate_limit="2/minute")
        try:
            wait_for_server(proc4)
            codes = [
                request_json("POST", "/api/v1/recommend", {"msisdn": "0901000005"})[0]
                for _ in range(4)
            ]
            assert codes[:3] == [200, 200, 200] and codes[3] == 429, f"Expected 429 on 4th recommend: {codes}"

            tx_codes = [
                request_json("POST", "/api/v1/topup", {"msisdn": "0901000054", "amount_vnd": 10000})[0]
                for _ in range(3)
            ]
            assert tx_codes[:2] == [200, 200] and tx_codes[2] == 429, f"Expected 429 on 3rd topup: {tx_codes}"
        finally:
            stop_server(proc4, lf4)

        proc5, lf5 = start_server(temp_db, tmp / "server5.log", api_key=None, app_env="production")
        try:
            wait_for_server(proc5)
            st_fail_closed, _ = request_json("GET", "/api/v1/customers", api_key="anything")
            assert st_fail_closed == 503, f"Expected fail-closed 503 when API_KEY unset in production, got {st_fail_closed}"
        finally:
            stop_server(proc5, lf5)

    runtime_md5_after = (
        hashlib.md5(RUNTIME_DB.read_bytes()).hexdigest() if RUNTIME_DB.exists() else None
    )
    assert runtime_md5_before == runtime_md5_after, "Runtime DB was modified by automated tests!"

    print("ALL ISOLATED SECURITY, CORS, RATE-LIMIT, CONCURRENCY, AND E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
