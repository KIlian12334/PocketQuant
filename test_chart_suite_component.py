import re
import unittest

from chart_suite_component import build_chart_suite_html


def _payload():
    return {
        "strategyId": "Chart test",
        "priceName": "BTC-USD close",
        "direction": "long",
        "candles": [
            {"time": 1_700_000_000, "open": 100, "high": 104, "low": 99, "close": 103},
            {"time": 1_700_003_600, "open": 103, "high": 106, "low": 101, "close": 105},
        ],
        "markers": [],
        "trades": [
            {
                "id": 1,
                "direction": "long",
                "entryTime": 1_700_000_000,
                "exitTime": 1_700_003_600,
                "entryPrice": 103,
                "exitPrice": 105,
                "pnl": 2,
                "pnlPct": 1.94,
                "winner": True,
                "color": "#15803d",
                "exitReason": "test",
                "bars": 1,
            }
        ],
        "priceOverlays": [],
        "indicators": [
            {
                "name": "RSI 14",
                "panel": "rsi",
                "color": "#2563eb",
                "data": [{"time": 1_700_003_600, "value": 55}],
            }
        ],
    }


class ChartSuiteComponentTests(unittest.TestCase):
    def test_chart_suite_is_one_bounded_workspace_without_global_wheel_trap(self):
        html = build_chart_suite_html(_payload(), "run:1")

        self.assertIn('id="suite-run_1"', html)
        self.assertIn("height: 700px", html)
        self.assertIn("overflow: hidden", html)
        self.assertNotIn('root.addEventListener("wheel"', html)
        self.assertNotIn("event.stopPropagation()", html)
        self.assertIn("overscroll-behavior: contain", html)  # inspector only
        self.assertIn(".chart-empty[hidden]", html)

    def test_chart_suite_uses_single_trade_layer_and_one_way_indicator_navigation(self):
        html = build_chart_suite_html(_payload(), "test")

        self.assertIn('class="trade-layer"', html)
        self.assertIn("drawTradeLayer", html)
        self.assertNotIn("tradeLifelines", html)
        self.assertIn("subscribeVisibleLogicalRangeChange", html)
        self.assertNotIn("indicatorChart.timeScale().subscribe", html)
        self.assertIn("alignIndicatorData", html)

    def test_chart_drawings_are_market_anchored_and_payload_cannot_close_script(self):
        payload = _payload()
        payload["strategyId"] = "bad </script><script>alert(1)</script>"
        html = build_chart_suite_html(payload, "safe")

        self.assertIn("coordinateToLogical", html)
        self.assertIn("coordinateToPrice", html)
        self.assertIn("logicalToCoordinate", html)
        self.assertIn("priceToCoordinate", html)
        self.assertIn("bad <\\/script><script>alert(1)<\\/script>", html)
        self.assertEqual(len(re.findall(r"</script>", html, flags=re.IGNORECASE)), 2)


if __name__ == "__main__":
    unittest.main()
