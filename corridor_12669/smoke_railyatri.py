"""
corridor_12669/smoke_railyatri.py
================================
Minimal standalone Render-to-RailYatri connectivity smoke probe (Step 0).
Zero DB, zero PyTorch/XGBoost, and zero RailRadar dependencies so it can be
deployed in seconds on Render before building the rest of the cloud stack.

Usage (CLI):
    python -m corridor_12669.smoke_railyatri
    python -m corridor_12669.smoke_railyatri --trains 12669 12615 --start-day 1

Usage (WSGI / Render Web Service):
    gunicorn corridor_12669.smoke_railyatri:app --bind 0.0.0.0:$PORT
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

from bs4 import BeautifulSoup
from flask import Flask, jsonify, request
import requests

from corridor_12669.tz_utils import format_ist_iso, now_ist

RAILYATRI_URL_TEMPLATE = "https://www.railyatri.in/live-train-status/{train_number}?start_day={start_day}"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_BLOCK_SIGNATURES = (
    "cf-browser-verification",
    "just a moment",
    "attention required",
    "cloudflare",
    "access denied",
    "captcha",
    "verify you are human",
)


def _detect_block_reason(status_code: int, body_text: str) -> Optional[str]:
    """Identify HTTP throttling, WAF blocks, or bot-challenge pages."""
    if status_code == 429:
        return "http_429_rate_limited"
    if status_code == 403:
        return "http_403_forbidden"
    if status_code >= 500:
        return f"http_{status_code}_upstream_error"
    if status_code != 200:
        return f"http_{status_code}"

    lower_head = (body_text or "")[:8000].lower()
    for marker in _BLOCK_SIGNATURES:
        if marker in lower_head and "__next_data__" not in lower_head:
            return f"challenge_{marker.replace(' ', '_')}"
    return None


def probe_railyatri_once(
    train_number: str,
    start_day: int = 0,
    timeout_sec: float = 15.0,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """
    Perform a single RailYatri GET request and return structured diagnostics.
    Never uses RailRadar fallback and never raises on HTTP/network/parse errors.
    """
    tn = str(train_number).strip()
    url = RAILYATRI_URL_TEMPLATE.format(train_number=tn, start_day=int(start_day))
    client = session or requests
    t0 = time.monotonic()

    result: Dict[str, Any] = {
        "train_number": tn,
        "start_day": int(start_day),
        "url": url,
        "checked_at_ist": format_ist_iso(),
        "ok": False,
        "classification": "unknown",
        "http_status": None,
        "elapsed_ms": None,
        "is_run_day": None,
        "run_days": None,
        "train_start_date": None,
        "prev_stops_count": 0,
        "upcoming_stops_count": 0,
        "current_station_code": None,
        "error": None,
    }

    try:
        resp = client.get(url, headers=DEFAULT_HEADERS, timeout=timeout_sec)
        result["http_status"] = int(resp.status_code)
    except requests.Timeout as exc:
        result["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        result["classification"] = "timeout"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    except requests.RequestException as exc:
        result["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        result["classification"] = "network_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    result["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
    body = resp.text or ""
    block_reason = _detect_block_reason(resp.status_code, body)
    if block_reason:
        result["classification"] = "blocked_http" if resp.status_code in (403, 429) or block_reason.startswith("challenge_") else "http_error"
        result["error"] = block_reason
        return result

    soup = BeautifulSoup(body, "html.parser")
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        result["classification"] = "parse_error_no_next_data"
        result["error"] = "Missing __NEXT_DATA__ script tag in HTTP 200 HTML"
        return result

    try:
        page_data = json.loads(script.string)
    except json.JSONDecodeError as exc:
        result["classification"] = "parse_error_invalid_json"
        result["error"] = f"JSONDecodeError: {exc}"
        return result

    lts = page_data.get("props", {}).get("pageProps", {}).get("ltsData", {})
    if not lts or not lts.get("success"):
        result["classification"] = "parse_error_lts_unsuccessful"
        result["error"] = f"ltsData missing or success={lts.get('success') if isinstance(lts, dict) else None}"
        return result

    prev_stops = [s for s in lts.get("previous_stations", []) if s.get("station_code")]
    up_stops = [s for s in lts.get("upcoming_stations", []) if s.get("station_code")]
    is_run_day = lts.get("is_run_day")

    result["ok"] = True
    result["is_run_day"] = is_run_day
    result["run_days"] = lts.get("run_days")
    result["train_start_date"] = lts.get("train_start_date")
    result["prev_stops_count"] = len(prev_stops)
    result["upcoming_stops_count"] = len(up_stops)
    result["current_station_code"] = lts.get("current_station_code")
    result["classification"] = "ok_non_operating" if is_run_day is False else "ok_operating"
    return result


def run_smoke_suite(
    trains: Sequence[str] = ("12669", "12615"),
    start_day: Optional[int] = None,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """Run probes across requested trains and summarize host environment + reachability."""
    results: List[Dict[str, Any]] = []
    for idx, tn in enumerate(trains):
        if idx > 0:
            time.sleep(0.4)
        # Default 12615 to start_day=1 so an active mid-run stop array is exercised alongside 12669 (start_day=0).
        sd = int(start_day) if start_day is not None else (1 if str(tn).strip() == "12615" else 0)
        results.append(probe_railyatri_once(tn, start_day=sd, timeout_sec=timeout_sec))

    ok_count = sum(1 for r in results if r["ok"])
    blocked_count = sum(1 for r in results if r["classification"] == "blocked_http")
    return {
        "service": "rail_sync_12669_smoke",
        "checked_at_ist": format_ist_iso(),
        "render_region": os.getenv("RENDER_REGION") or os.getenv("RENDER_INSTANCE_ID") or "local",
        "overall_reachable": ok_count == len(results) and len(results) > 0,
        "ok_count": ok_count,
        "total_probes": len(results),
        "blocked_count": blocked_count,
        "results": results,
    }


def create_smoke_app() -> Flask:
    """Create minimal Flask app for Render connectivity verification."""
    flask_app = Flask(__name__)

    @flask_app.get("/health")
    def health():
        return jsonify({"status": "ok", "checked_at_ist": format_ist_iso(now_ist())})

    @flask_app.get("/")
    @flask_app.get("/smoke/railyatri")
    def smoke_railyatri():
        raw_trains = request.args.get("trains", "12669,12615")
        trains = [t.strip() for t in raw_trains.split(",") if t.strip()][:5]
        if not trains:
            trains = ["12669", "12615"]
        raw_sd = request.args.get("start_day")
        start_day: Optional[int] = None
        if raw_sd is not None and raw_sd != "":
            try:
                start_day = max(0, min(3, int(raw_sd)))
            except ValueError:
                start_day = 0
        payload = run_smoke_suite(trains=trains, start_day=start_day)
        status_code = 200 if payload["overall_reachable"] else 502
        return jsonify(payload), status_code

    return flask_app


app = create_smoke_app()


def main() -> int:
    parser = argparse.ArgumentParser(description="Render-to-RailYatri Step 0 smoke probe")
    parser.add_argument("--trains", nargs="+", default=["12669", "12615"], help="Train numbers to probe")
    parser.add_argument("--start-day", type=int, default=None, help="RailYatri start_day override (0..3)")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds")
    args = parser.parse_args()

    report = run_smoke_suite(trains=args.trains, start_day=args.start_day, timeout_sec=args.timeout)
    print(json.dumps(report, indent=2))
    return 0 if report["overall_reachable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
