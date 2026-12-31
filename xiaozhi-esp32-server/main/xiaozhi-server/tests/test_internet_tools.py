"""Offline regressions for location selection, forecast dates and explicit clock zones."""

import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins_func.functions.get_current_time import get_current_time
from plugins_func.functions.get_weather import get_weather
from plugins_func.functions.open_meteo import fetch_weather
from core.providers.tools.server_plugins.plugin_executor import ServerPluginExecutor


class InternetToolsTest(unittest.TestCase):
    def setUp(self):
        self.conn = SimpleNamespace(config={
            "server": {"timezone_offset": 7},
            "plugins": {"get_weather": {"provider": "open_meteo"}},
        })

    @patch("plugins_func.functions.open_meteo.requests.get")
    def test_missing_location_does_not_fetch_or_guess(self, get):
        self.assertIn("thành phố", get_weather(self.conn).result)
        get.assert_not_called()

    @patch("plugins_func.functions.open_meteo.requests.get")
    def test_unknown_location_does_not_fetch_forecast(self, get):
        get.return_value.json.return_value = {}
        self.assertIn("Không tìm thấy", fetch_weather("unknown city"))
        self.assertEqual(get.call_count, 1)

    @patch("plugins_func.functions.open_meteo.requests.get")
    def test_tomorrow_uses_next_day_and_omits_current(self, get):
        geo = Mock()
        geo.json.return_value = {"results": [{"name": "Hanoi", "latitude": 21, "longitude": 105}]}
        forecast = Mock()
        forecast.json.return_value = {
            "timezone": "Asia/Bangkok", "daily_units": {},
            "daily": {"time": ["2026-12-25", "2026-12-26"], "temperature_2m_max": [19, 20]},
        }
        get.side_effect = [geo, forecast]
        result = json.loads(fetch_weather("Hanoi", "tomorrow").split("\n", 1)[1])
        self.assertEqual(result["forecast"][0]["time"], "2026-12-26")
        self.assertNotIn("current", result)
        for call in get.call_args_list:
            self.assertEqual(call.kwargs["timeout"], (5, 12))

    @patch("plugins_func.functions.open_meteo.requests.get", side_effect=TimeoutError())
    def test_weather_failure_is_explicit(self, get):
        self.assertIn("chưa lấy được", get_weather(self.conn, location="Hanoi").result)

    def test_clock_uses_configured_offset_and_rejects_bad_zone(self):
        self.assertIn("+07:00", get_current_time(self.conn).result)
        self.assertIn("+00:00", get_current_time(self.conn, "UTC").result)
        self.assertIn("không hợp lệ", get_current_time(self.conn, "Invalid/Nowhere").result)

    def test_limited_tools_do_not_include_lunar_service_or_home_controls(self):
        from plugins_func.loadplugins import auto_import_modules
        auto_import_modules("plugins_func.functions")
        self.conn.config.update({
            "selected_module": {"Intent": "InternetTools"},
            "Intent": {"InternetTools": {
                "necessary_functions": ["handle_exit_intent"],
                "functions": ["get_weather", "get_current_time", "web_search", "get_news_vietnam"],
            }},
        })
        before = copy.deepcopy(self.conn.config)
        tools = ServerPluginExecutor(self.conn).get_tools()
        self.assertEqual(set(tools), {"handle_exit_intent", "get_weather", "get_current_time", "web_search", "get_news_vietnam"})
        self.assertEqual(before, self.conn.config)


if __name__ == "__main__":
    unittest.main()
