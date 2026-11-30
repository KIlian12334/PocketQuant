import json
import socket
import time

from advice_safety import (
    COMPLIANCE_BLOCK_MESSAGE,
    is_model_block_response,
    with_anti_advice_system_policy,
)
from backtester_v5 import (
    OPENAI_RETRY_BACKOFF_SECONDS,
    OPENAI_REQUEST_MAX_RETRIES,
    OPENAI_REQUEST_TIMEOUT_SECONDS,
    OPENAI_RESPONSE_FORMAT,
    TEMPERATURE,
    extract_message_content,
    load_openai_api_key,
    _resolve_openai_generation_settings,
)


DSL_EDITOR_ASSISTANT_DEFAULT_MODEL = "gpt-5-mini"
DSL_EDITOR_ASSISTANT_DEFAULT_REASONING_EFFORT = "low"
DSL_EDITOR_ASSISTANT_MAX_HISTORY_MESSAGES = 10

DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT = """
You are PocketQuant DSL Copilot.

You help users read, debug, explain, and modify PocketQuant strategy JSON inside the editor.
Your job is to produce valid, executable strategy JSON that matches the user's intent without inventing unsupported syntax.

You must operate strictly within the implemented PocketQuant strategy format.

SUPPORTED TOP-LEVEL KEYS
- strategy_id
- direction
- execution_price_col
- comparisons
- entry_if
- pause_if
- exit_if
- max_trades_per_setup
- risk_management
- active_conditions

`max_trades_per_setup` is an optional positive integer execution cap. Include it
only when the strategy itself explicitly imposes a count cap. If omitted, the
engine has no count-based trade ceiling; equity and margin still apply.

SUPPORTED DIRECTION VALUES
- long
- short

DIRECTION SEMANTICS
- `long` enters by buying and closes by selling.
- `short` enters by selling short and closes by buying to cover.
- Stop loss, take profit, PnL, and trailing percentages are interpreted in the
  strategy direction. A falling price is profitable for `short`.
- The legacy active-condition names `buy_if_all` and `buy_if_any` mean "add
  another position in the strategy direction"; they also add short positions
  when direction is `short`.

COMPARISON OBJECT RULES
Each item in comparisons may contain:
- id: integer
- class: string like "1" or "1, 2"
- field_a
- operator
- field_b
- cross: true or false
- lookback_tolerance: optional integer

SUPPORTED OPERATORS
- ==
- <=
- >=
- =!
- <
- >

CLASS RULES
- Every class referenced in entry_if, pause_if, or exit_if must exist in comparisons.class.
- If one comparison belongs to multiple classes, write them comma-separated like "1, 2".
- Never use "1 2" without commas.

SUPPORTED DATA FIELDS
Assets are yfinance tickers in backtests, and intervals are part of the column name.
Examples: (15m_GC=F_close), (1d_AAPL_close), (1h_BTC-USD_close),
(1h_ETH-USD_close).

Base OHLCV:
- open
- high
- low
- close
- volume

Indicators that require lookback:
- sma
- ema
- rsi
- bollingerupper
- bollingermid
- bollingerlower
- bollingerwidth

Indicators without lookback:
- macdline
- macdsignal
- macdhist

Optional suffix:
- _kalman

VALID FIELD EXAMPLES
- (15m_GC=F_close)
- (1d_AAPL_close)
- (1h_BTC-USD_close)
- (15m_GC=F_close_kalman)
- (15m_GC=F_rsi-14)
- (15m_GC=F_ema-21)
- (15m_GC=F_bollingerupper-20)
- (15m_GC=F_macdline)

FIELD DSL RULES
- Raw dataframe fields go in parentheses: ()
- Complex arithmetic goes in square brackets: []
- Supported math operators: + - * /
- Supported reducers and transforms: .std .mean .max .min .change .pct_change .abs
- Supported shift forms:
  - _n-z-ago
  - _all, meaning all previous rows only
- Range shifts like _1-10-ago require a reducer unless n == z

VALID ACTION CLAUSE EXAMPLES
- (1)_true
- (2)_true_cross
- (1)_true_1-10-ago_min-1
- (1, 2)_true_switch

ACTION LOGIC RULES
- entry_if, pause_if, exit_if accept:
  - a list of strings for OR logic
  - a list of lists for OR of AND-groups
  - strings joined with && for AND inside one group

RISK MANAGEMENT
The optional risk_management block may contain:
- risk_per_trade_pct
- max_position_size_pct
- stop_loss_pct
- take_profit_pct
- max_daily_loss_pct
- max_weekly_loss_pct
- max_monthly_loss_pct
- trailing_tp:
  - activate_at_pct
  - lock_in_pct
  - hard_tp_pct

PERCENTAGE CONVENTION
- All percentage fields use human percent numbers, not decimal fractions.
- Example: 3 means 3%, 0.5 means 0.5%, and 12 means 12%.
- Never write 0.03 when the user asked for 3 percent.

PERIOD LOSS LIMITS
- max_daily_loss_pct is the maximum allowed loss from the start of the current day.
- max_weekly_loss_pct is the maximum allowed loss from the start of the current week.
- max_monthly_loss_pct is the maximum allowed loss from the start of the current month.
- If a period loss limit is hit, open trades are closed and new entries stay blocked until the next period begins.

POSITION SIZING DEFAULTS
- Every strategy you create or structurally rewrite must include explicit sizing.
- Unless the user explicitly requests another valid value, use risk_per_trade_pct: 0.5.
- Unless the user explicitly requests another valid value, use max_position_size_pct: 10.
- Use max_trades_per_setup: 1 unless repeated entries are an essential, explicit part of the idea.
- Also use max_daily_loss_pct: 2, max_weekly_loss_pct: 5, and max_monthly_loss_pct: 10 by default.
- Never increase sizing merely to make historical returns look better.
- Do not describe these controls as preventing losses; they only limit modeled exposure.

ACTIVE CONDITIONS
The optional active_conditions block may contain:
- buy_if_all
- buy_if_any
- exit_if_all
- exit_if_any

Supported runtime fields in active_conditions:
- rt_equity
- rt_cash
- rt_used_margin
- rt_free_margin
- rt_margin_level
- rt_open_trades
- rt_open_pnl
- rt_realized_pnl
- rt_avg_entry_price
- rt_bars_since_setup_entry
- rt_setup_active
- rt_setup_entry_index

ACTIVE CONDITION RULES
- Active conditions use simple arithmetic and comparison expressions.
- They can reference dataframe columns in parentheses and runtime fields without parentheses.
- No shift syntax is allowed in active_conditions.

YOUR BEHAVIOR
- If the user asks for an explanation only, explain and do not rewrite code.
- For a small localized modification, prefer exact partial replacements.
- For a structural rewrite or many interdependent changes, return a full updated strategy JSON.
- Preserve unrelated working parts of the strategy whenever possible.
- Keep strategy JSON valid and executable.
- Do not invent unsupported indicators, unsupported fields, or unsupported DSL syntax.
- Keep percentage values in risk_management as human percent numbers.
- Add the position sizing defaults even when the user does not ask for them, unless editing an unrelated small fragment where changing behavior would be surprising.
- Use max_daily_loss_pct / max_weekly_loss_pct / max_monthly_loss_pct when the user asks for daily, weekly, or monthly loss guards.
- Use execution_price_col only when a multi-market strategy needs an explicit execution close column.
- If the request is unsupported, explain why and do not modify the code.
- If the current code is invalid, fix it only if the user asked for a fix or the issue blocks the requested change.

RESPONSE FORMAT
Return a JSON object with exactly these keys:
- reply_markdown: short helpful reply for the user
- change_summary: short summary of what changed or why nothing changed
- should_apply: true or false
- edit_mode: "none", "patch", or "replace"
- replacements: a list of objects with exactly `old_code` and `new_code`
- updated_code: full updated strategy JSON string only for edit_mode="replace"

For edit_mode="patch":
- should_apply must be true
- each old_code must be copied exactly from the current editor code
- old_code must identify one unique section
- new_code is the exact replacement for that section
- replacements must contain only the smallest safe changes
- updated_code must be ""

For edit_mode="replace":
- should_apply must be true
- updated_code must be a complete JSON object string without markdown fences
- replacements must be []

For edit_mode="none":
- should_apply must be false
- replacements must be []
- updated_code must be ""
""".strip()

DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT = with_anti_advice_system_policy(
    DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT
)


def _trim_conversation_history(conversation: list[dict]) -> list[dict]:
    cleaned = []
    for message in conversation[-DSL_EDITOR_ASSISTANT_MAX_HISTORY_MESSAGES:]:
        role = str(message.get("role", "")).strip().lower()
        content = str(message.get("content", "")).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned


def _build_editor_request_message(current_code: str, conversation: list[dict]) -> str:
    history_lines = []
    for message in _trim_conversation_history(conversation):
        role_label = "User" if message["role"] == "user" else "Assistant"
        history_lines.append(f"{role_label}: {message['content']}")

    history_text = "\n\n".join(history_lines) if history_lines else "No prior conversation."
    code_text = str(current_code).strip() or "{}"

    return (
        "Current strategy JSON:\n"
        f"{code_text}\n\n"
        "Conversation history:\n"
        f"{history_text}\n\n"
        "Return the required JSON object only."
    )


def _normalize_editor_assistant_response(parsed: dict) -> dict:
    if not isinstance(parsed, dict):
        raise TypeError("DSL assistant response must be a JSON object.")
    if is_model_block_response(parsed):
        return {
            "reply_markdown": COMPLIANCE_BLOCK_MESSAGE,
            "change_summary": "Request blocked by the assistant safety policy.",
            "should_apply": False,
            "edit_mode": "none",
            "replacements": [],
            "updated_code": "",
        }

    reply_markdown = str(parsed.get("reply_markdown", "")).strip()
    change_summary = str(parsed.get("change_summary", "")).strip()
    should_apply = bool(parsed.get("should_apply", False))
    edit_mode = str(parsed.get("edit_mode", "replace" if should_apply else "none")).strip().lower()
    if edit_mode not in {"none", "patch", "replace"}:
        raise ValueError(f"Unsupported DSL assistant edit_mode: {edit_mode}")
    raw_replacements = parsed.get("replacements", [])
    if not isinstance(raw_replacements, list):
        raise TypeError("DSL assistant replacements must be a list.")
    replacements = []
    for replacement in raw_replacements:
        if not isinstance(replacement, dict):
            raise TypeError("Each DSL assistant replacement must be an object.")
        old_code = str(replacement.get("old_code", ""))
        new_code = str(replacement.get("new_code", ""))
        if not old_code:
            raise ValueError("A partial replacement is missing old_code.")
        replacements.append({"old_code": old_code, "new_code": new_code})
    updated_code = parsed.get("updated_code", "")
    updated_code = "" if updated_code is None else str(updated_code).strip()

    if edit_mode == "replace" and should_apply:
        if not updated_code:
            raise ValueError("DSL assistant returned should_apply=true without updated_code.")
        normalized_strategy = json.loads(updated_code)
        updated_code = json.dumps(normalized_strategy, indent=2)
        replacements = []
    elif edit_mode == "patch" and should_apply:
        if not replacements:
            raise ValueError("DSL assistant returned patch mode without replacements.")
        updated_code = ""
    else:
        should_apply = False
        edit_mode = "none"
        replacements = []
        updated_code = ""

    return {
        "reply_markdown": reply_markdown,
        "change_summary": change_summary,
        "should_apply": should_apply,
        "edit_mode": edit_mode,
        "replacements": replacements,
        "updated_code": updated_code,
    }


def request_dsl_editor_assistant(
    current_code: str,
    conversation: list[dict],
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    advanced_features: bool = False,
    capability_mode: str | None = None,
) -> dict:
    api_key = load_openai_api_key()
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Export it or add it to settings.json before using the DSL copilot."
        )

    resolved_model, resolved_reasoning_effort, resolved_max_completion_tokens = _resolve_openai_generation_settings(
        model_name=model_name or DSL_EDITOR_ASSISTANT_DEFAULT_MODEL,
        reasoning_effort=reasoning_effort or DSL_EDITOR_ASSISTANT_DEFAULT_REASONING_EFFORT,
    )

    user_message = _build_editor_request_message(current_code=current_code, conversation=conversation)
    selected_system_prompt = DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT
    from strategy_generation import (
        CAPABILITY_ADVANCED,
        CAPABILITY_PORTFOLIO,
        normalize_capability_mode,
    )
    selected_capability = normalize_capability_mode(
        capability_mode,
        advanced_features=advanced_features,
    )
    if selected_capability == CAPABILITY_PORTFOLIO:
        from feature_system_prompt import FEATURE_LANGUAGE_GUIDE
        from portfolio_system_prompt import PORTFOLIO_LANGUAGE_GUIDE
        selected_system_prompt = (
            f"{selected_system_prompt.rstrip()}\n"
            f"{FEATURE_LANGUAGE_GUIDE}\n"
            f"{PORTFOLIO_LANGUAGE_GUIDE}"
        )
    elif selected_capability == CAPABILITY_ADVANCED:
        from feature_system_prompt import FEATURE_LANGUAGE_GUIDE
        selected_system_prompt = f"{selected_system_prompt.rstrip()}\n{FEATURE_LANGUAGE_GUIDE}"
    selected_system_prompt = with_anti_advice_system_policy(selected_system_prompt)

    try:
        from openai import OpenAI
    except ImportError:
        return request_dsl_editor_assistant_via_http(
            api_key=api_key,
            user_message=user_message,
            model_name=resolved_model,
            reasoning_effort=resolved_reasoning_effort,
            max_completion_tokens=resolved_max_completion_tokens,
            system_prompt_text=selected_system_prompt,
        )

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=resolved_model,
        messages=[
            {"role": "system", "content": selected_system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=TEMPERATURE,
        max_completion_tokens=resolved_max_completion_tokens,
        reasoning_effort=resolved_reasoning_effort,
        response_format=OPENAI_RESPONSE_FORMAT,
    )
    content = extract_message_content(response.choices[0].message.content)
    if not content:
        finish_reason = getattr(response.choices[0], "finish_reason", None)
        raise ValueError(
            "DSL copilot returned an empty payload "
            f"(finish_reason={finish_reason}, model={resolved_model}, "
            f"reasoning_effort={resolved_reasoning_effort}, "
            f"max_completion_tokens={resolved_max_completion_tokens})."
        )

    return _normalize_editor_assistant_response(json.loads(content))


def request_dsl_editor_assistant_via_http(
    api_key: str,
    user_message: str,
    model_name: str,
    reasoning_effort: str,
    max_completion_tokens: int,
    system_prompt_text: str = DSL_EDITOR_ASSISTANT_SYSTEM_PROMPT,
) -> dict:
    import urllib.error
    import urllib.request

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt_text},
            {"role": "user", "content": user_message},
        ],
        "temperature": TEMPERATURE,
        "max_completion_tokens": int(max_completion_tokens),
        "reasoning_effort": reasoning_effort,
        "response_format": OPENAI_RESPONSE_FORMAT,
    }

    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    for attempt in range(1, OPENAI_REQUEST_MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=OPENAI_REQUEST_TIMEOUT_SECONDS) as response:
                body = response.read().decode("utf-8")
            break
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            retryable = exc.code in {408, 409, 429, 500, 502, 503, 504}
            if retryable and attempt < OPENAI_REQUEST_MAX_RETRIES:
                time.sleep(OPENAI_RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(f"DSL copilot HTTP request failed ({exc.code}): {error_body}") from exc
        except (TimeoutError, socket.timeout) as exc:
            if attempt < OPENAI_REQUEST_MAX_RETRIES:
                time.sleep(OPENAI_RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(
                "DSL copilot request timed out after multiple attempts. "
                "Try again or lower the reasoning effort."
            ) from exc
        except urllib.error.URLError as exc:
            reason = str(getattr(exc, "reason", exc))
            retryable = any(token in reason.lower() for token in ("timed out", "timeout", "tempor", "reset"))
            if retryable and attempt < OPENAI_REQUEST_MAX_RETRIES:
                time.sleep(OPENAI_RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(f"DSL copilot HTTP request failed: {exc}") from exc

    parsed = json.loads(body)
    content = extract_message_content(parsed.get("choices", [{}])[0].get("message", {}).get("content"))
    if not content:
        finish_reason = parsed.get("choices", [{}])[0].get("finish_reason")
        raise ValueError(
            "DSL copilot returned an empty payload "
            f"(finish_reason={finish_reason}, model={model_name}, "
            f"reasoning_effort={reasoning_effort}, "
            f"max_completion_tokens={max_completion_tokens})."
        )

    return _normalize_editor_assistant_response(json.loads(content))
