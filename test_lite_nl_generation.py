import json

import pytest

from advice_safety import InvestmentAdviceSafetyError
from lite_nl_generation import LiteScriptCompilationError, request_litescript
from litescript_system_prompt import (
    LITESCRIPT_NL_SYSTEM_PROMPT,
    _EVENT_SOURCE,
    _MINIMAL_SOURCE,
    _MULTI_ASSET_SOURCE,
    _ORDERED_EVENT_SOURCE,
    _TYPED_COMPOSITION_SOURCE,
)
from quant_script import compile_litescript
from price_action_features import FEATURE_REGISTRY


VALID_SOURCE = """btc = asset(BTCUSD, 1h)
rsi14 = rsi(btc, 14)
oversold = rsi14 < 30
entry = oversold
direction = long
execution = close(btc)
stop_loss = 4%
max_trades_per_setup = 1"""


class FakeBacktester:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request_strategy_from_llm(
        self,
        prompt,
        system_prompt,
        model_name=None,
        reasoning_effort=None,
    ):
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "model": model_name,
                "reasoning": reasoning_effort,
            }
        )
        return self.responses.pop(0)


def test_lite_nl_returns_source_and_existing_compiler_output():
    backtester = FakeBacktester([json.dumps({"litescript": VALID_SOURCE})])

    result = request_litescript(backtester, "build an RSI test", "gpt-5", "low")

    assert result["litescript"] == VALID_SOURCE
    assert result["generated_strategy_json"]["entry_if"]
    assert result["generated_strategy_json"]["execution_price_col"] == "1h_BTC-USD_close"
    assert len(backtester.calls) == 1


def test_lite_nl_uses_compiler_error_for_one_full_source_repair():
    backtester = FakeBacktester(
        [
            json.dumps({"litescript": "entry = unknown_name"}),
            json.dumps({"litescript": VALID_SOURCE}),
        ]
    )

    result = request_litescript(backtester, "build an RSI test", "gpt-5", "minimal")

    assert result["litescript"] == VALID_SOURCE
    assert len(backtester.calls) == 2
    assert "Compiler error:" in backtester.calls[1]["prompt"]
    assert "complete" in backtester.calls[1]["prompt"].lower()


def test_lite_nl_retains_the_second_rejected_source_for_troubleshooting():
    final_source = "entry = still_not_a_condition"
    backtester = FakeBacktester(
        [
            json.dumps({"litescript": "entry = first_invalid_value"}),
            json.dumps({"litescript": final_source}),
        ]
    )

    with pytest.raises(LiteScriptCompilationError) as captured:
        request_litescript(backtester, "build a structure test", "gpt-5", "low")

    assert captured.value.litescript == final_source
    assert "Expected a comparison" in str(captured.value)


def test_lite_nl_propagates_structured_compliance_refusal():
    backtester = FakeBacktester([json.dumps({"request_blocked": True})])

    with pytest.raises(InvestmentAdviceSafetyError):
        request_litescript(backtester, "tell me what to buy", "gpt-5", "minimal")


def test_lite_nl_system_prompt_exposes_every_registered_feature():
    for feature_name in FEATURE_REGISTRY:
        assert f"- {feature_name}:" in LITESCRIPT_NL_SYSTEM_PROMPT
    assert '"litescript"' in LITESCRIPT_NL_SYSTEM_PROMPT
    assert "existing" in LITESCRIPT_NL_SYSTEM_PROMPT.lower()


def test_lite_nl_system_prompt_is_a_complete_typed_language_contract():
    required_contracts = (
        "TYPE SYSTEM",
        "TYPE COMPOSITION RULES",
        "EVENT AND MEMORY CONTRACT",
        "RUNTIME AND PORTFOLIO CONTRACT",
        "CAUSALITY",
        "MANDATORY PRE-OUTPUT CHECK",
        "Every program must contain at least one entry condition",
        "Never pass an Enum/Symbol where a numerical input is required",
        "maximum_duration` is only a deadline",
        "same EventPulse as both",
        "default `event_value=1` matches EventPulse",
        "FUNCTION-FAMILY TYPE MAP",
        "HOW TO COMPOSE A STRATEGY",
        "ALIGNED ROWS, TIMEFRAMES, AND HISTORY",
        "`price = close()` and `execution = close()` are valid",
        "`price = close` and",
        "one daily offset is 96 aligned",
        "`fit_trendline` consumes",
        "`fit_curve` and `fit_trend_channel` are different",
        "Condition is not numerical",
        "EventPulse storage is exactly `1`",
        "Ordered observations from different candles must be chained",
        "pulses are merged without arithmetic",
        "freeze it with",
        "`minimum` and",
        "`maximum` in `linear_transform` are scalar bounds",
        "`abs()` is not available",
    )
    for contract in required_contracts:
        assert contract in LITESCRIPT_NL_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "source",
    [
        _MINIMAL_SOURCE,
        _MULTI_ASSET_SOURCE,
        _EVENT_SOURCE,
        _TYPED_COMPOSITION_SOURCE,
        _ORDERED_EVENT_SOURCE,
    ],
)
def test_every_complete_system_prompt_example_compiles(source):
    strategy = compile_litescript(source, validate=True)
    assert strategy["entry_if"]
    assert strategy["execution_price_col"]
