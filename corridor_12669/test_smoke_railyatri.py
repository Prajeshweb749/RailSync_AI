"""Unit tests for Step 0 Render-to-RailYatri smoke probe and IST utilities."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import unittest

from corridor_12669.smoke_railyatri import create_smoke_app, probe_railyatri_once
from corridor_12669.tz_utils import format_ist_iso, to_ist


class _FakeResp:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


class _FakeSession:
    def __init__(self, resp_or_exc) -> None:
        self._item = resp_or_exc

    def get(self, url, headers=None, timeout=None):
        if isinstance(self._item, Exception):
            raise self._item
        return self._item


def _make_next_html(lts_data: dict) -> str:
    payload = {"props": {"pageProps": {"ltsData": lts_data}}}
    return f'<html><body><script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script></body></html>'


class SmokeProbeTests(unittest.TestCase):
    def test_ist_conversion_from_utc(self) -> None:
        utc_dt = datetime(2026, 12, 18, 18, 45, 0, tzinfo=timezone.utc)
        ist_dt = to_ist(utc_dt)
        self.assertEqual(ist_dt.strftime("%Y-%m-%d %H:%M"), "2026-12-19 00:15")
        self.assertTrue(format_ist_iso(utc_dt).endswith("+05:30"))

    def test_ok_operating_parse(self) -> None:
        html = _make_next_html(
            {
                "success": True,
                "is_run_day": True,
                "run_days": "MON,TUE,WED,THU,FRI,SAT,SUN",
                "train_start_date": "2026-12-18",
                "current_station_code": "NGP",
                "previous_stations": [{"station_code": "MAS"}, {"station_code": "BZA"}],
                "upcoming_stations": [{"station_code": "BPL"}],
            }
        )
        res = probe_railyatri_once("12615", session=_FakeSession(_FakeResp(200, html)))
        self.assertTrue(res["ok"])
        self.assertEqual(res["classification"], "ok_operating")
        self.assertEqual(res["prev_stops_count"], 2)
        self.assertEqual(res["upcoming_stops_count"], 1)

    def test_ok_non_operating_parse(self) -> None:
        html = _make_next_html(
            {
                "success": True,
                "is_run_day": False,
                "run_days": "MON,SAT",
                "train_start_date": "2026-12-18",
            }
        )
        res = probe_railyatri_once("12669", session=_FakeSession(_FakeResp(200, html)))
        self.assertTrue(res["ok"])
        self.assertEqual(res["classification"], "ok_non_operating")
        self.assertIs(res["is_run_day"], False)

    def test_blocked_403_and_challenge(self) -> None:
        res_403 = probe_railyatri_once("12669", session=_FakeSession(_FakeResp(403, "Forbidden")))
        self.assertFalse(res_403["ok"])
        self.assertEqual(res_403["classification"], "blocked_http")
        self.assertEqual(res_403["error"], "http_403_forbidden")

        cf_html = "<html><title>Just a moment...</title><body>cf-browser-verification</body></html>"
        res_cf = probe_railyatri_once("12669", session=_FakeSession(_FakeResp(200, cf_html)))
        self.assertFalse(res_cf["ok"])
        self.assertEqual(res_cf["classification"], "blocked_http")

    def test_missing_next_data(self) -> None:
        res = probe_railyatri_once("12669", session=_FakeSession(_FakeResp(200, "<html><body>Empty</body></html>")))
        self.assertFalse(res["ok"])
        self.assertEqual(res["classification"], "parse_error_no_next_data")

    def test_flask_health_route(self) -> None:
        app = create_smoke_app()
        client = app.test_client()
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("+05:30", body["checked_at_ist"])


if __name__ == "__main__":
    unittest.main()
