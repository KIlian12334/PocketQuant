# -*- coding: utf-8 -*-
"""Backtester V5



Original file is located at
    https://colab.research.google.com/drive/10I1ypkNB7nwjrlKx6tYkiGw3AE0oldhF
"""

user_prompt = ("go long once when rsi goes to normal coming from underbought use a trailing tp and sl at 4%")

indicators_with_lookback = [('sma','ema','rsi','bollingerupper','bollingermid','bollingerlower','bollingerwidth')]

valid_field_endings = ["_kalman"]

indicators_without_lookback = ['macdsignal',"macdline","macdhist"] #enthält auch strukturen.

intervals = ['1m','5m','15m','30m','1h','4h','1d','1w','1mo']

assets = ['GC=F','AAPL']

operator_statements = ['>','<','==','=<','=>','!=']

math_statements = ['+','-','*','/']

field_b_options = ["n"]

pd_statements = [".std", ".mean", ".max", ".min","min%-n", "max%-n", "change","pct_change"]
# max% wählt das feld, welches zu den n grössten/kleinsten gehört. bst: min%-50 gehört zur kleineren Hälfte.

system_prompt = """

you are an assistant converting natural language into deterministic trading strategies.
all your outputs must be in a clean json schema consisting only the allowed components.
in order to backtest, you use a unique dsl which is used to backtest the strategies algorithmically.
Refer to gold/xauusd only as GC=F.
a dataframe will be calculated including all the used indicators and ohlcv data. it will be aligned for all used assets and intervals.

the base of backtesting will be defining comparisons and bringing them together in conditions.

in order to test strategies, field_a and field_b will be compared.

you specify the operator: operator_statements: "==", "<=", ">=", "=!", "<", ">"

there will be an iteration over all timestamps comparing the field_a and field_b.

 both of these fields will be simple numbers once they are calculated. you can assign them a float value or use a calculation.

  often, you will use dataframe columns to calculate field_a and field_b
    dataframe columns are named like so: (interval)_(asset)_(column name) optional suffix: _kalman then, the kalman filtered version of the price/indicator is used.

    column names can be basic-columns: ("open", "low", "high", "close", "volume")
                     or   indicators with lookback: ( "sma", "ema", "rsi", "bollingerupper", "bollingermid", "bollingerlower", "bollingerwidth") MUST be followed by -(lookback). default lookback: 14,

                      default for fast and slow indicator crosses : fast: 9 slow: 21

                       indicators with lookback must always be followed by -(lookback)  e.g. sma-12 rsi-30 . it is illegal to use them without lookback.
                       or  use default lookbacks if none are specified.
                        or  indicators without lookback: ("macdsignal", "macdline", "macdhist")
                         or  events/structures: ("resistancestrength", "resistanceproximity", "supportstrength", "supportproximity")

you can refer to dataframe columns like so: (interval_asset_column) e.g. 15m_GC=F_close.

after choosing the column, you can apply various operations which will all result in a singular number.

by default, the current value is chosen. e.g. 15m_GC=F_rsi equals the value of the current rsi. e.g. 40.5

example: input: buy if rsi is underbought expected output: condition_type: entry; direction: long; field_a: 15m_GC=F_rsi-14; field_b: 30; operator: <;

you can apply shifts like so: (column name)_n-z-ago it will choose all fields of previous index n to z the index of the current timestamp is 0.

 you can also write _all to choose all timetamps.

n-n_ago selects the one column of index n e.g. 2-2-ago. this can be used alone, as it always returns a unique number.

n-z_ago is an incomplete statement, as it does not equal a single value. therefore, it is illegal to use it alone.

you can do the following statements: ".std", ".mean", ".max", ".min", "max%-n", "change","pct_change" to turn the columns within the shift into a single number.
you can do .abs after a calculation which returns a single number in order to make it positive.

explanation: max%-n takes the timestamp which belongs to the largest n%. example: check if sma 14 is bigger than in 8 of the previous 10 candles:

a divergence means, the distance between 2 values increases. if you check if sma 9 diverges from sma 50 it is done by
checking if the distance between them indreased.
example: field_a: "[(15m_GC=F_sma-9) - (15m_GC=F_sma-50)].abs operator: > field_b: "[(15m_GC=F_sma-9) - "15m_GC=F_sma-50].10-10-ago.abs
expected output: field_a: "(15m_GC=F_sma-14) operator: > field_b: (15m_GC=F_sma-14)_1-10-ago.max%-20

the other statements are self explanatory.

you now can: - address any columns from the df -apply optional shifts -if you apply a shift, turn the range (e.g. 1-10-ago) into a
single number using a simple statement.

these fields are always put into () even, if there is just one field.

you can add calculation statements "+", "-", "*" "/" in the field a or b. you can use numbers or multiple fields for the calculations.

example: check, if rsi 10 has doubled within the last 10 candles:
field_a: "(15m_GC=F_rsi) operator: >= field_b: (15m_GC=F_rsi-10)_10-10-ago * 2 annotation: the 10 appears 3 times because it is both the lookbck and the shift, do not get confused.

you can structure calculations in [] and do additional shifts and calculations with them. this is useful for complex strategies.
example: input: check if the ratio between support_strength and volatility is in the top 5% of all timestamps. this might indicate a low risk setup.
output:  field_a: "(15m_GC=F_support_strength) / (15m_GC=F_volatility)"  operator: >= field_b: "[(15m_GC=F_support_strength) / (15m_GC=F_volatility)]_all.max%-5"

in theory, you could calculate sma using close_n-z-ago.mean just use sma, never overcomplicate things,
however, you are encouraged to build custom indicators for users, using calculations with any column.
maybe someone wants sma calculated based on the high column! input: calculate sma on the low column. output: field_a: "(15m_GC=F_low).mean"

now you know how to get field_a and field_b values and how to compare them.

each strategy consists of one or more conditions.
each strategy also has global variables.
 one variable is direction: "long"/"short" . it must always be specified. each strategy only trades one direction.

comparisons are constructed like so:

"id": int you enumerate the comparisons: 1,2 and so on
class: "(list of numbers)" e.g. "1, 3, 9" e.g. "1" conditions from the same class belong together. conditions can have multiple classes. classes can consist of only one condition. you use first class 1 for the first bundle, then 2 and so on.

field_a: "()" you know how to calculate fields
operator: "()" you know them.
field_b: "()" you know how to calculate fields and that field_b can be a float value.
cross: true/false (cross: "true" only allows the first field where a comparison is true.)
it is used especially for indicator crosses, or for any comparison that needs to be triggered only once per event.

optional extras for every condition:
lookback_tolerance: "n"  if the comparison was true within the previous n timestamps, it will be used as true for the previous timestamp. of course, timestamps which are set true via this do not trigger further ones to be set true.
each strategy has the obligatory parameters:
strategy_id: "name"

now you can use the assigned classes to do time logic and more complex operations.
currently, every comparison returns booleans for all timestamps.
there are 3 operations a strategy can do:
it can exit trades. this has the highest priority.
it can pause entries. this obviously has priority over entries.
it can entry a new position. this has the lowest priority.

you therefore set up lists of conditions for all 3 of them. here, you can apply similar shifts and logic as in the comparisons.
every comparison will be either true or false at each timestamp.
the comparisons alone do not trigger any actions. therefore, the absolute minimum is to set one entry condition.
you set up as many entry/pause/exit conditions as needed.if any of these conditions is true, the action will be triggered. each of these conditions have a list of conditions which have to all be true in order for the action to be done.
each condition consists of (list of the classes)_(boolean)_n-z-ago_(operator) operators turn the entire shift into true/false.
operators are:
min/max-int checks if the comparison has been true/false a minimum or maximum of times.
exact-int checks if the comparison has been true/false exactly int times during the shift

for each condition you can write the following _statements in the end. the order of these does not matter.
_switch: boolean ,all comparisons within the classes () must have been false at least once to be counted true again. this can avoid overtrading.
_cross: boolean ,cross exists for both comparisons and strategies. in both cases, it allows only the first true column to be counted true. this prevents overtrading while the condition is true.
the difference: if you use it within a condition it applies cross logic to many comparisons at once.
example: test if the sma 9 crosses above sma 13,50 and 100. the cross logic moves along the dataframe and turns all columns false which have been true the timestamp before.
doing this for 3 comparisons will lead to them almost never being true at the same time.
giving all 3 comparisons different classes e.g. "1,2,3" and writing entry_if: (1, 2, 3)_true_cross would iterate through the true columns where 1,2,3 are all true and apply cross logic. this would keep the first columns where all 3 are true.
example for switch: even with cross logic, price might move around the sma 13 often. causing too many trades.
if switch is active, also the sma 50 and 100 comparisons would have to be false in between actions hence allowing just 1 buy per setup.
it is ILLEGAL to use more than 1 cross comparison at once, except if it is requested actively. dont put the cross = true on 2 different comparisons, just bundle them together!
entry_if: "(1)_true" , (2)_true_0-5-ago_min-1" this would check, if cond class 1 is true and cond clas 2 has been true at least once in the past 5 timestamps.
only use n-z-ago shifts if they are necessary.


personalized variables set manually by the user, you do not see or modify them, but they will be constantly updated and accessible during the backtest.
equity: "float" money the user has in total.
invested: "float" v
value of all open positions in total. this is updated every timestamp.in the beginning, it is 0.
cash: "float" money available to open new positions.
leverage: "int" leverage of the financial product.
open_pnl: "float" profit and loss of the open positions.
pnl: "float" profit and loss of the strategy.


risk management variables, these are also set by the user. they will be enforced automatically, you do never worry about them:
max_drawdown
optional:
max_open_trades: how many trades can be open at once
max_trades_per_setup:  how many trades to open at the same ocurrence of all entry conditions being true.


examples:
buy if rsi is underbought:
 class: 1
 field_a: "15m_GC=F_rsi-14"
 field_b: 30
 operator: <

 entry_if: (1)_true

comparisons are not clssified as entry/exit/pause. they are simply used in the entry_if/exit_if/pause_if lists. it is allowed to use a condition in multiple lists.
common errors:
Illegal field name: (15m_GC=F_rsi) correct field name: (15m_GC=F_rsi-14)indicators calculated on kalman price also need a lookback.
e.g. using 1-1,2-2,3-3-ago conditions on the same field is bad, use 1-3-ago instead

ALWAYS put only the base columns with asset,interval,indicator into () and apply the shift as ()_n-z-ago_operator

ACTIVE CONDITIONS (state-based, evaluated during execution)

In addition to df-based comparisons and the derived boolean series entry_allowed / pause_allowed / exit_allowed,
the strategy can define ACTIVE CONDITIONS that depend on the execution state of the strategy.

These conditions are evaluated during the backtest loop and can reference:
- market columns (e.g. (15m_GC=F_close), indicators, etc.)
- runtime fields (prefixed with rt_), which are updated every timestamp.

Runtime fields available (examples):
rt_equity
rt_cash
rt_used_margin
rt_free_margin
rt_margin_level
rt_open_trades
rt_open_pnl
rt_realized_pnl
rt_avg_entry_price          # weighted average entry of open trades (long)
rt_bars_since_setup_entry   # bars since the setup was entered first
rt_setup_active             # bool: setup currently active
rt_setup_entry_index        # int index of the first entry of the setup

Active conditions are defined in:
active_conditions:
  buy_if_any: [ group, group, ... ]   # OR across groups
  buy_if_all: [ clause, clause, ... ] # AND across clauses
  exit_if_any: [...]
  exit_if_all: [...]
Optional: active_conditions are only evaluated if rt_open_trades > 0 (scale-in/out).

Syntax for active condition clauses (simpler than df conditions):
- No shifts (no _n-z-ago) for runtime conditions.
- Allowed fields:
  - (df_column) as usual
  - rt_field (without parentheses)
- Allowed arithmetic: + - * /
- Operators: ==, <=, >=, =!, <, >

Example (medium):
"After a SMA cross entry, allow buying within 100 candles if price is 3 units cheaper than avg entry price"

Implementation in strategy JSON:
- The initial entry still comes from entry_allowed (df logic).
- A scale-in buy is allowed by active_conditions only if:
  1) rt_setup_active == true
  2) rt_bars_since_setup_entry <= 100
  3) (15m_GC=F_close) <= rt_avg_entry_price - 3

Example active_conditions snippet:
"active_conditions": {
  "buy_if_all": [
    "rt_setup_active == true",
    "rt_bars_since_setup_entry <= 100",
    "(15m_GC=F_close) <= rt_avg_entry_price - 3"
  ],
  "buy_if_any": [],
  "exit_if_all": [],
  "exit_if_any": []
}

Notes:
- active_conditions do not replace entry_allowed/exit_allowed; they are additional execution-time gates.
- Risk policies (max_drawdown, liquidation, margin) are always enforced and cannot be overridden.

TRAILING TAKE PROFIT (TP) / TRAILING STOP

A trade can optionally use a trailing take profit schema:
TP = (trailing, n%, z%, k%)

Meaning (long):
- The trade tracks the maximum achieved profit in percent (peak_return_pct) since entry.
- Trailing activates once peak_return_pct >= n%.
- At activation (at n%), the stop is set to guarantee z% profit:
  trailing_stop_pct = z%
- After activation, the stop follows the trade ONLY when the maximum profit increases:
  For every new peak_return_pct, the stop increases to keep the same gap as at activation:
  gap = n% - z%
  trailing_stop_pct = peak_return_pct - gap
- The stop is based on the maximal profit reached, not on each small upward move.
- k% is an optional fixed take-profit:
  If current_return_pct >= k% at any timestamp, the position is closed immediately (hard TP).
- z% may be 0% or negative (e.g. guarantee break-even or accept a small loss while trailing).

Example:
TP=(trailing, 5%, 1%, 12%)
=> once profit reaches 5%, stop guarantees +1%.
If profit peaks at 9%, stop moves to 9% - (5%-1%) = 5%.
At 12% profit, exit with fixed TP.
use a stop loss of 5% per trade and 20%monthly, except the user mentions specific values.
"""

import os
import json
import socket
import time
from pathlib import Path
import pandas as pd

# --- Grundkonfiguration ---
MODEL_NAME = "gpt-5"
TEMPERATURE = 1
max_completion_tokens = 10500
USE_DATA_SHARING = True   # True = 2.5 Mio Tokens/Tag gratis, False = privat
OPENAI_REQUEST_TIMEOUT_SECONDS = 300
OPENAI_REQUEST_MAX_RETRIES = 3
OPENAI_RETRY_BACKOFF_SECONDS = 5

def request_strategy_from_llm(user_prompt_text: str, system_prompt_text: str) -> str:
    api_key = load_openai_api_key()
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Export it or add it to settings.json before running the backtester."
        )

    extra_args = {}
    if not USE_DATA_SHARING:
        extra_args["data_usage"] = "off"

    try:
        from openai import OpenAI
    except ImportError:
        return request_strategy_via_http(
            api_key=api_key,
            user_prompt_text=user_prompt_text,
            system_prompt_text=system_prompt_text,
            extra_args=extra_args,
        )

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt_text},
            {"role": "user", "content": user_prompt_text},
        ],
        temperature=TEMPERATURE,
        max_completion_tokens=max_completion_tokens,
        **extra_args,
    )
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model returned an empty strategy payload.")
    return content


def load_openai_api_key() -> str | None:
    def normalize_candidate(value) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None

        lowered = text.lower()
        placeholder_markers = (
            "your_api_key_here",
            "your_api",
            "replace_me",
            "insert_key_here",
            "paste_key_here",
            "changeme",
        )
        if any(marker in lowered for marker in placeholder_markers):
            return None

        return text

    api_key = normalize_candidate(os.getenv("OPENAI_API_KEY"))
    if api_key:
        return api_key

    settings_candidates = [
        Path(__file__).with_name("settings.json"),
        Path(__file__).resolve().parent / ".vscode" / "settings.json",
    ]

    for settings_path in settings_candidates:
        if not settings_path.exists():
            continue

        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        for key in (
            "terminal.integrated.env.windows",
            "terminal.integrated.env.linux",
            "terminal.integrated.env.osx",
        ):
            env_block = settings.get(key, {})
            if isinstance(env_block, dict):
                api_key = normalize_candidate(env_block.get("OPENAI_API_KEY"))
                if api_key:
                    return str(api_key)

    return None


def request_strategy_via_http(
    api_key: str,
    user_prompt_text: str,
    system_prompt_text: str,
    extra_args: dict | None = None,
) -> str:
    import urllib.error
    import urllib.request

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt_text},
            {"role": "user", "content": user_prompt_text},
        ],
        "temperature": TEMPERATURE,
        "max_completion_tokens": max_completion_tokens,
    }
    if extra_args:
        payload.update(extra_args)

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
            raise RuntimeError(f"OpenAI HTTP request failed ({exc.code}): {error_body}") from exc
        except (TimeoutError, socket.timeout) as exc:
            if attempt < OPENAI_REQUEST_MAX_RETRIES:
                time.sleep(OPENAI_RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(
                "OpenAI HTTP request timed out after multiple attempts. "
                "Try again or use Strategy JSON mode."
            ) from exc
        except urllib.error.URLError as exc:
            reason = str(getattr(exc, "reason", exc))
            retryable = any(token in reason.lower() for token in ("timed out", "timeout", "tempor", "reset"))
            if retryable and attempt < OPENAI_REQUEST_MAX_RETRIES:
                time.sleep(OPENAI_RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(f"OpenAI HTTP request failed: {exc}") from exc

    parsed = json.loads(body)
    content = parsed.get("choices", [{}])[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Model returned an empty strategy payload: {parsed}")
    return content


def parse_strategy_payload(result):
    if isinstance(result, str):
        text = result.strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3].strip()
        elif text.startswith("```") and text.endswith("```"):
            text = text[3:-3].strip()
        return json.loads(text)
    return result


def strategy_to_results_df(strategy_payload) -> pd.DataFrame:
    data = parse_strategy_payload(strategy_payload)

    if isinstance(data, dict) and "comparisons" in data:
        rows = data["comparisons"]
    elif isinstance(data, dict):
        rows = [data]
    elif isinstance(data, list):
        rows = data
    else:
        raise TypeError("result hat ein unerwartetes Format, erwarte Dict oder Liste.")

    return pd.DataFrame(rows)


def _flatten_nested_strings(value):
    out = []
    if value is None:
        return out
    if isinstance(value, (str, bytes)):
        s = str(value).strip()
        if s:
            out.append(s)
        return out
    if isinstance(value, dict):
        for nested in value.values():
            out.extend(_flatten_nested_strings(nested))
        return out
    if isinstance(value, (list, tuple, set)):
        for nested in value:
            out.extend(_flatten_nested_strings(nested))
        return out
    return out


def collect_strategy_expression_strings(results_df: pd.DataFrame, strategy_payload=None) -> list[str]:
    expressions = []

    for col_name in ["field_a", "field_b"]:
        if col_name not in results_df.columns:
            continue
        for cell_value in results_df[col_name]:
            if isinstance(cell_value, str) and cell_value.strip():
                expressions.append(cell_value.strip())

    strategy = parse_strategy_payload(strategy_payload) if strategy_payload is not None else {}
    if isinstance(strategy, dict):
        expressions.extend(_flatten_nested_strings(strategy.get("active_conditions", {})))

    return expressions


def extract_interval_asset_combinations(
    results_df: pd.DataFrame,
    strategy_payload=None,
) -> list[str]:
    unique_interval_asset_combinations = []
    for expr in collect_strategy_expression_strings(results_df, strategy_payload):
        matches = re.findall(r"\(([^()]*)\)", expr)
        for match in matches:
            parts = match.split("_")
            if len(parts) >= 2 and parts[0] in intervals:
                extracted_interval = parts[0]
                extracted_asset = parts[1]
                interval_asset = f"{extracted_interval}_{extracted_asset}"
                unique_interval_asset_combinations.append(interval_asset)

    return sorted(set(unique_interval_asset_combinations))


def fetch_market_data(unique_interval_asset_combinations: list[str]) -> pd.DataFrame:
    import yfinance as yf

    if not unique_interval_asset_combinations:
        raise ValueError("No interval/asset combinations found in the strategy.")

    market_data_df = {}
    all_data_df = pd.DataFrame()

    for interval_asset in unique_interval_asset_combinations:
        interval, asset = interval_asset.rsplit("_", 1)

        print(f"Fetching data for {asset} with interval {interval}")
        data = yf.download(
            tickers=asset,
            interval=interval,
            period="max",
        )

        if data.empty:
            print(f"No data fetched for {interval_asset}. Skipping.")
            continue

        data = data[~data.index.duplicated(keep="last")]

        processed_data = pd.DataFrame(index=data.index)
        found_ohlcv = False

        if isinstance(data.columns, pd.MultiIndex):
            for col_tuple in data.columns:
                original_col_name = None
                if col_tuple[0] in ["Open", "High", "Low", "Close"]:
                    original_col_name = col_tuple[0].lower()
                elif col_tuple[0] == "Volume":
                    original_col_name = "volume"

                if original_col_name:
                    new_col_name = f"{interval}_{asset}_{original_col_name}"
                    processed_data[new_col_name] = data[col_tuple]
                    found_ohlcv = True
        else:
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in data.columns:
                    new_col_name = f"{interval}_{asset}_{col.lower()}"
                    processed_data[new_col_name] = data[col]
                    found_ohlcv = True

        if not found_ohlcv or processed_data.empty:
            print(f"No OHLCV columns found or processed data is empty for {interval_asset}. Skipping.")
            continue

        market_data_df[interval_asset] = processed_data

        if all_data_df.empty:
            all_data_df = processed_data
        else:
            all_data_df = all_data_df.join(processed_data, how="outer")

        print(f"Successfully fetched and merged data for {interval_asset}.")

    all_data_df = all_data_df.sort_index()
    print("Final all_data_df shape:", all_data_df.shape)
    print(all_data_df.head())
    return all_data_df

import re

def extract_innermost_parentheses_contents(df, columns_to_check):
    """
    Extracts all substrings enclosed within the innermost parentheses from specified DataFrame columns.

    Args:
        df (pd.DataFrame): The input DataFrame.
        columns_to_check (list): A list of column names to search within.

    Returns:
        list: A list containing all extracted innermost parentheses contents.
    """
    all_extracted_contents = []
    for col_name in columns_to_check:
        if col_name in df.columns:
            for cell_value in df[col_name]:
                if isinstance(cell_value, str):
                    # Find all substrings within innermost parentheses
                    # This regex `\(([^()]*)\)` captures content within parentheses that does not contain other parentheses.
                    matches = re.findall(r'\(([^()]*)\)', cell_value)
                    all_extracted_contents.extend(matches)
    return all_extracted_contents


def extract_innermost_parentheses_from_strings(expressions: list[str]) -> list[str]:
    extracted_contents = []
    for expr in expressions:
        if isinstance(expr, str):
            extracted_contents.extend(re.findall(r'\(([^()]*)\)', expr))
    return extracted_contents

import re

def extract_indicators(extracted_contents):
    extracted_indicator_params = []
    # Flatten the indicators_with_lookback list to easily check for known indicators that require a lookback
    # This list is a global variable from the notebook's setup cells.
    flat_indicators_with_lookback = [item for sublist in indicators_with_lookback for item in sublist]

    for content in extracted_contents:
        # Skip numeric values like '30'
        if content.isdigit():
            continue

        parts = content.split('_')
        if len(parts) >= 3:
            interval = parts[0]
            asset = parts[1]
            indicator_part_with_suffix = '_'.join(parts[2:]) # e.g., 'rsi-14', 'rsi-14_1-2-ago', 'rsi-14_2-2-ago'

            is_kalman = indicator_part_with_suffix.endswith('_kalman')
            actual_indicator_part = indicator_part_with_suffix.replace('_kalman', '') if is_kalman else indicator_part_with_suffix

            # Strip '_x-y-ago' part if present to get the base indicator name and lookback
            ago_match = re.search(r'_\d+-\d+-ago(?:_all|_any|_average|,\d+)?', actual_indicator_part)
            if ago_match:
                actual_indicator_part = actual_indicator_part[:ago_match.start()]

            indicator_name_base = actual_indicator_part.split('-')[0]
            lookback = None

            if '-' in actual_indicator_part:
                try:
                    lookback = int(actual_indicator_part.split('-')[1])
                except ValueError:
                    # Handle cases where lookback is not a valid integer
                    continue

            # If no lookback explicitly specified, and it's an indicator that typically has one,
            # assign a default lookback of 14 as per system prompt.
            if lookback is None and indicator_name_base in flat_indicators_with_lookback:
                lookback = 14

            # Construct the final indicator name for calculation, including Kalman status
            final_indicator_for_calc = indicator_name_base
            if is_kalman:
                final_indicator_for_calc += '_kalman'

            extracted_indicator_params.append({
                'indicator_name': final_indicator_for_calc,
                'lookback': lookback, # Can be None if not specified, but should be 14 for relevant indicators now
                'asset': asset,
                'interval': interval
            })

    return extracted_indicator_params

# to be user controlled
kalman_uncertainty = 1

import numpy as np
def calc_kalman_price(all_data_df):
  Q = 1e-5
  R = 1e-2
  for col in all_data_df.columns:
    if 'close' in col:
      # _kalman Nachsilbe anfügen.
      kalman_col = col + '_kalman'
      z = all_data_df[col]
      z = z.astype(float)
      n = len(z)
      xhat = np.zeros(n)
      P = np.zeros(n)
      xhat[0] = z.iloc[0]
      P[0] = kalman_uncertainty
    # Vorhersage
      for k in range(1, n):
        xhat_minus = xhat[k-1]
        P_minus = P[k-1] + Q
        # Update
        K = P_minus / (P_minus + R)
        xhat[k] = xhat_minus + K * (z.iloc[k] - xhat_minus)
        P[k] = 1.0 - K * P_minus
        all_data_df[kalman_col] = xhat

  return all_data_df

# später ins system prompt für max.flexibilität:
bollinger_sigma = 2

def calculate_indicators(all_data_df, indicators_for_calculation):
    df = all_data_df.copy() # Work on a copy to avoid modifying the original DataFrame directly

    for indicator_params in indicators_for_calculation:
        indicator_name_raw = indicator_params['indicator_name'] # e.g., 'bollingerlower_kalman'
        lookback = indicator_params['lookback']
        asset = indicator_params['asset']
        interval = indicator_params['interval']

        # Determine the base column to calculate the indicator on
        base_price_col_name = f"{interval}_{asset}_close"
        if indicator_name_raw.endswith('_kalman'):
            base_price_col_name = f"{interval}_{asset}_close_kalman"
            # Extract the actual indicator name without the '_kalman' suffix for calculation logic
            indicator_name = indicator_name_raw.replace('_kalman', '')
        else:
            indicator_name = indicator_name_raw

        if base_price_col_name not in df.columns:
            print(f"Warning: Base column {base_price_col_name} not found for {indicator_name_raw} calculation. Skipping.")
            continue

        # Construct the new column name for the calculated indicator
        if indicator_name_raw.endswith('_kalman'):
            base_indicator = indicator_name_raw.replace('_kalman', '') # e.g., 'bollingerlower'
            new_col_name = f"{interval}_{asset}_{base_indicator}-{lookback}_kalman"
        else:
            new_col_name = f"{interval}_{asset}_{indicator_name_raw}-{lookback}"

        # Use 'indicator_name' (without '_kalman' if applicable) for the actual calculation logic
        if indicator_name == "sma":
            df[new_col_name] = df[base_price_col_name].rolling(window=lookback).mean()
            print(f"Calculated SMA for {asset} ({interval}) with lookback {lookback}.")
        elif indicator_name == "rsi":
            # Calculate RSI manually using pandas
            delta = df[base_price_col_name].diff(1)
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)

            # Calculate Exponential Moving Average for gain and loss
            avg_gain = gain.ewm(com=lookback - 1, adjust=False).mean()
            avg_loss = loss.ewm(com=lookback - 1, adjust=False).mean()

            # Calculate Relative Strength (RS)
            rs = avg_gain / avg_loss

            # Calculate RSI
            df[new_col_name] = 100 - (100 / (1 + rs))
            print(f"Calculated RSI for {asset} ({interval}) with lookback {lookback}.")
        elif indicator_name in ("bollingerupper", "bollingermid", "bollingerlower", "bollingerwidth"):
            # Calculate Bollinger Bands based on the base_price_col_name
            rolling_mean = df[base_price_col_name].rolling(window=lookback).mean()
            rolling_std = df[base_price_col_name].rolling(window=lookback).std()

            bollingermid = rolling_mean
            bollingerupper = rolling_mean + (bollinger_sigma * rolling_std)
            bollingerlower = rolling_mean - (bollinger_sigma * rolling_std)

            if indicator_name == "bollingermid":
                df[new_col_name] = bollingermid
            elif indicator_name == "bollingerupper":
                df[new_col_name] = bollingerupper
            elif indicator_name == "bollingerlower":
                df[new_col_name] = bollingerlower
            elif indicator_name == "bollingerwidth":
                df[new_col_name] = bollingerupper - bollingerlower
            print(f"Calculated {indicator_name_raw} for {asset} ({interval}) with lookback {lookback}.")

        # calculate ema
        elif indicator_name == "ema":
            df[new_col_name] = df[base_price_col_name].ewm(span=lookback, adjust=False).mean()
            print(f"Calculated EMA for {asset} ({interval}) with lookback {lookback}.")
        else:
            print(f"Warning: Indicator '{indicator_name_raw}' is not supported yet. Skipping.")

    return df

macd_long_period = 26
macd_short_period = 12
macd_signal_period = 9

def calculate_indicators_without_lookback(all_data_df, indicators_without_lookback):
    df = all_data_df.copy() # Work on a copy to avoid modifying the original DataFrame directly
   # for loop durch alle close columns,
    for col in df.columns:
        if 'close' in col:
          # Initialize macd_line and macd_signal for each column calculation
          current_macd_line = None
          current_macd_signal = None

          is_kalman_column = col.endswith('_kalman')
          suffix = '_kalman' if is_kalman_column else ''

          for indicator_name in indicators_without_lookback: # Feldbenennung, gem. Schema
            interval = col.split('_')[0]
            asset = col.split('_')[1]
            new_col_name = f"{interval}_{asset}_{indicator_name}{suffix}" #neues Feld benennen
          # Macd berechnen
            if indicator_name == "macdline":
               ema_long = df[col].ewm(span=macd_long_period, adjust=False).mean()
               ema_short = df[col].ewm(span=macd_short_period, adjust=False).mean()
               current_macd_line = ema_short - ema_long
               df[new_col_name] = current_macd_line
               print(f"Calculated {indicator_name}{suffix} for {asset} ({interval})")
            if indicator_name == "macdsignal":
               # Ensure macd_line is calculated before macdsignal if they are in the same loop
               if current_macd_line is None:
                   # Recalculate if macdline wasn't requested or calculated first
                   ema_long = df[col].ewm(span=macd_long_period, adjust=False).mean()
                   ema_short = df[col].ewm(span=macd_short_period, adjust=False).mean()
                   current_macd_line = ema_short - ema_long
               current_macd_signal = current_macd_line.ewm(span=macd_signal_period, adjust=False).mean()
               df[new_col_name] = current_macd_signal
               print(f"Calculated {indicator_name}{suffix} for {asset} ({interval})")
            if indicator_name == "macdhist":
               if current_macd_line is None or current_macd_signal is None:
                   # Recalculate if not available (e.g., if macdhist is the only one requested)
                   ema_long = df[col].ewm(span=macd_long_period, adjust=False).mean()
                   ema_short = df[col].ewm(span=macd_short_period, adjust=False).mean()
                   current_macd_line = ema_short - ema_long
                   current_macd_signal = current_macd_line.ewm(span=macd_signal_period, adjust=False).mean()
               df[new_col_name] = current_macd_line - current_macd_signal
               print(f"Calculated {indicator_name}{suffix} for {asset} ({interval})")
    return df

import re
import ast
import operator as op
import numpy as np
import pandas as pd

_AST_NUM_NODE = getattr(ast, "Num", None)

# ============================================================
# DSL NUMERIC FIELD EVALUATOR + APPENDER (BUGFIX: no (?R))
# ============================================================
# Input:
#   - all_data_df: DataFrame with OHLCV + ALL indicators precomputed
#   - results_df:  DataFrame with at least columns: id, field_a, field_b
# Output:
#   - returns a copy of all_data_df with appended numeric columns:
#       f"{id}_field_a", f"{id}_field_b"
#
# Supported DSL in field_a/field_b:
#   - Atomic: (interval_asset_col) with optional suffix:
#       _n-z-ago   or _all
#       .std .mean .max .min .change .pct_change or .max%-N
#       .abs
#   - Brackets for complex math: [ <expr> ] with optional same suffix AFTER ]
#       (inner math first, suffix applied to resulting series)
#   - Arithmetic: + - * /
#   - Numeric literals (floats/ints)
#
# Important:
#   - n-z-ago without reducer/max%-N is illegal unless n==z
# ============================================================

CMP_OPS = {
    "==": op.eq,
    "<=": op.le,
    ">=": op.ge,
    "=!": op.ne,   # DSL uses =! for !=
    "<": op.lt,
    ">": op.gt,
}

# -----------------------------
# Shift/reducer application to a SERIES (used for both atomic and brackets)
# -----------------------------
def _apply_shift_reducer_to_series(
    s: pd.Series,
    all_flag: bool,
    n: int | None,
    z: int | None,
    reducer: str | None,
    maxpct: int | None,
    abs_flag: bool,
) -> pd.Series:
    idx = s.index

    def _broadcast_scalar(v: float) -> pd.Series:
        return pd.Series(np.full(len(idx), float(v)), index=idx)

    out = s.astype(float)

    if all_flag:
        # _all requires reducer or max%-N
        if maxpct is not None:
            q = 1.0 - (int(maxpct) / 100.0)
            out = _broadcast_scalar(float(out.quantile(q)))
        elif reducer is not None:
            if reducer == "mean":
                out = _broadcast_scalar(float(out.mean()))
            elif reducer == "max":
                out = _broadcast_scalar(float(out.max()))
            elif reducer == "min":
                out = _broadcast_scalar(float(out.min()))
            elif reducer == "std":
                out = _broadcast_scalar(float(out.std(ddof=0)))
            else:
                raise ValueError(f"Illegal reducer for _all: .{reducer}")
        else:
            raise ValueError("Using _all requires a reducer (e.g. .mean/.max/.min/.std) or .max%-N.")
    else:
        if n is not None and z is not None:
            if n > z:
                raise ValueError("Invalid shift range: n > z")
            window_len = (z - n + 1)

            # Single shift without reducer/max%-n is legal only if n==z
            if reducer is None and maxpct is None:
                if n != z:
                    raise ValueError("Shift range requires reducer/max%-N unless n==z.")
                out = out.shift(n)
            else:
                base = out.shift(n)

                if maxpct is not None:
                    q = 1.0 - (int(maxpct) / 100.0)
                    out = base.rolling(window_len, min_periods=window_len).quantile(q)
                else:
                    if reducer == "mean":
                        out = base.rolling(window_len, min_periods=window_len).mean()
                    elif reducer == "max":
                        out = base.rolling(window_len, min_periods=window_len).max()
                    elif reducer == "min":
                        out = base.rolling(window_len, min_periods=window_len).min()
                    elif reducer == "std":
                        out = base.rolling(window_len, min_periods=window_len).std(ddof=0)
                    elif reducer == "change":
                        out = out.shift(n) - out.shift(z)
                    elif reducer == "pct_change":
                        out = (out.shift(n) / out.shift(z)) - 1.0
                    else:
                        raise ValueError(f"Unknown reducer: {reducer}")

    if abs_flag:
        out = out.abs()

    return out

# -----------------------------
# Atomic token parsing + evaluation
# (15m_GC=F_rsi-14)_1-5-ago.mean  etc.
# -----------------------------
_atomic_pat = re.compile(
    r"""
    ^\((?P<col>[^()]+)\)
    (?:
        _(?P<all>all)
      |
        _(?P<n>\d+)-(?P<z>\d+)-ago
    )?
    (?:
        \.(?P<reducer>std|mean|max|min|change|pct_change)
      |
        \.max%-(?P<maxpct>\d+)
    )?
    (?:
        \.abs
    )?
    $
    """,
    re.VERBOSE,
)

def eval_atomic(expr: str, df: pd.DataFrame) -> pd.Series:
    expr = str(expr).strip()
    m = _atomic_pat.match(expr)
    if not m:
        raise ValueError(f"Unsupported atomic token: {expr}")

    col = m.group("col").strip()
    if col not in df.columns:
        raise KeyError(f"Column not found in all_data_df: {col}")

    s = df[col].astype(float)

    all_flag = bool(m.group("all"))
    n = m.group("n")
    z = m.group("z")
    n = int(n) if n is not None else None
    z = int(z) if z is not None else None

    reducer = m.group("reducer")
    maxpct = m.group("maxpct")
    maxpct = int(maxpct) if maxpct is not None else None

    abs_flag = expr.endswith(".abs")

    return _apply_shift_reducer_to_series(
        s=s,
        all_flag=all_flag,
        n=n,
        z=z,
        reducer=reducer,
        maxpct=maxpct,
        abs_flag=abs_flag,
    )

# -----------------------------
# Bracket token parsing:
# [ <inner expr> ]_... .reducer .abs
# -----------------------------
_bracket_pat = re.compile(
    r"""
    ^\[(?P<inner>.*)\]
    (?:
        _(?P<all>all)
      |
        _(?P<n>\d+)-(?P<z>\d+)-ago
    )?
    (?:
        \.(?P<reducer>std|mean|max|min|change|pct_change)
      |
        \.max%-(?P<maxpct>\d+)
    )?
    (?:
        \.abs
    )?
    $
    """,
    re.VERBOSE,
)

# -----------------------------
# Token extraction WITHOUT recursive regex (bugfix)
# -----------------------------
_ALLOWED_AST_NODES = tuple(
    node for node in (
        ast.Expression, ast.BinOp, ast.UnaryOp,
        _AST_NUM_NODE, ast.Constant, ast.Name,
        ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.USub, ast.UAdd,
        ast.Load,
    ) if node is not None
)

def _ensure_series(x, index):
    if isinstance(x, pd.Series):
        return x
    return pd.Series(np.full(len(index), float(x)), index=index)

def _parse_suffix(expr: str, i: int) -> tuple[str, int]:
    """
    From position i (right after closing ')' or ']'), parse optional suffix:
      _all OR _n-z-ago
      .std/.mean/.max/.min/.change/.pct_change OR .max%-N
      .abs
    Returns (suffix_str, new_index).
    """
    n = len(expr)
    j = i
    suffix = ""

    # optional shift
    if j < n and expr[j] == "_":
        if expr.startswith("_all", j):
            suffix += "_all"
            j += 4
        else:
            m = re.match(r"_(\d+)-(\d+)-ago", expr[j:])
            if m:
                suffix += m.group(0)
                j += len(m.group(0))

    # optional reducer or max%-N
    if j < n and expr[j] == ".":
        m = re.match(r"\.max%-\d+", expr[j:])
        if m:
            suffix += m.group(0)
            j += len(m.group(0))
        else:
            m = re.match(r"\.(std|mean|max|min|change|pct_change)", expr[j:])
            if m:
                suffix += m.group(0)
                j += len(m.group(0))

    # optional .abs
    if j < n and expr.startswith(".abs", j):
        suffix += ".abs"
        j += 4

    return suffix, j

def _is_atomic_paren(inner: str) -> bool:
    """
    Heuristic to distinguish atomic df tokens "(15m_GC=F_rsi-14)"
    from arithmetic grouping "(a+b)".
    """
    inner_s = inner.strip()
    if any(ch in inner_s for ch in "+*/"):
        return False
    # '-' is allowed in lookbacks like rsi-14, but disallow " a - b " style.
    if " - " in inner_s:
        return False
    # Most df columns have underscores (interval_asset_column)
    if "_" not in inner_s:
        return False
    return True

def _extract_units(expr: str) -> tuple[str, list[str]]:
    """
    Replace DSL units with placeholders __U0__ etc:
      - bracket units: [ ... ] + optional suffix
      - atomic units: (col...) + optional suffix, only when it looks atomic
    Returns (expr_with_placeholders, units_list)
    """
    units: list[str] = []
    out = []
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]

        # Bracket unit
        if ch == "[":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if expr[j] == "[":
                    depth += 1
                elif expr[j] == "]":
                    depth -= 1
                j += 1
            if depth != 0:
                raise ValueError(f"Unbalanced brackets in: {expr}")

            token_base = expr[i:j]  # includes closing ]
            suffix, k = _parse_suffix(expr, j)
            token = token_base + suffix

            units.append(token)
            out.append(f"__U{len(units)-1}__")
            i = k
            continue

        # Parentheses: atomic or grouping
        if ch == "(":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                raise ValueError(f"Unbalanced parentheses in: {expr}")

            inner = expr[i+1:j-1]
            if _is_atomic_paren(inner):
                token_base = expr[i:j]  # includes closing )
                suffix, k = _parse_suffix(expr, j)
                token = token_base + suffix

                # validate atomic shape early
                if not _atomic_pat.match(token):
                    raise ValueError(f"Invalid atomic token: {token}")

                units.append(token)
                out.append(f"__U{len(units)-1}__")
                i = k
                continue
            else:
                # grouping parens -> keep
                out.append(expr[i:j])
                i = j
                continue

        # Normal char
        out.append(ch)
        i += 1

    return "".join(out), units

# -----------------------------
# Full expression evaluator
# -----------------------------
def eval_field(expr: str, df: pd.DataFrame) -> pd.Series:
    """
    Evaluates a full DSL expression:
      - arithmetic with + - * /
      - atomic tokens ( ... ) with suffix
      - bracket tokens [ ... ] with suffix applied AFTER inner computation
      - numeric literals

    Evaluation order guaranteed:
      1) compute atomic series
      2) evaluate arithmetic (including inside brackets) via AST
      3) apply outer suffix to bracket result series
    """
    expr = str(expr).strip()

    # numeric scalar shortcut
    try:
        return _ensure_series(float(expr), df.index)
    except Exception:
        pass

    expr_t, units = _extract_units(expr)

    node = ast.parse(expr_t, mode="eval")
    for n in ast.walk(node):
        if not isinstance(n, _ALLOWED_AST_NODES):
            raise ValueError(f"Illegal syntax in field expression: {expr}")

    def _eval(n):
        if isinstance(n, ast.Expression):
            return _eval(n.body)

        if isinstance(n, ast.Constant):
            if isinstance(n.value, (int, float)):
                return _ensure_series(float(n.value), df.index)
            raise ValueError(f"Illegal constant in field: {expr}")

        if _AST_NUM_NODE is not None and isinstance(n, _AST_NUM_NODE):
            return _ensure_series(float(n.n), df.index)

        if isinstance(n, ast.Name):
            name = n.id
            if name.startswith("__U") and name.endswith("__"):
                idx = int(name[3:-2])
                token = units[idx].strip()

                bm = _bracket_pat.match(token)
                if bm:
                    inner = bm.group("inner").strip()
                    inner_series = eval_field(inner, df)

                    all_flag = bool(bm.group("all"))
                    n_ = bm.group("n")
                    z_ = bm.group("z")
                    n_ = int(n_) if n_ is not None else None
                    z_ = int(z_) if z_ is not None else None

                    reducer = bm.group("reducer")
                    maxpct = bm.group("maxpct")
                    maxpct = int(maxpct) if maxpct is not None else None

                    abs_flag = token.endswith(".abs")

                    return _apply_shift_reducer_to_series(
                        s=inner_series,
                        all_flag=all_flag,
                        n=n_,
                        z=z_,
                        reducer=reducer,
                        maxpct=maxpct,
                        abs_flag=abs_flag,
                    )

                # atomic token
                if not _atomic_pat.match(token):
                    raise ValueError(f"Invalid atomic token: {token}")
                return eval_atomic(token, df)

            raise ValueError(f"Unknown name in field expression: {name}")

        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            raise ValueError(f"Unsupported unary op in field: {expr}")

        if isinstance(n, ast.BinOp):
            l = _eval(n.left)
            r = _eval(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, ast.Div):
                return l / r
            raise ValueError(f"Unsupported binary op in field: {expr}")

        raise ValueError(f"Unsupported AST node in field: {expr}")

    return _eval(node).astype(float)

# -----------------------------
# Public: append numeric field_a/field_b columns by comparison id
# -----------------------------
def append_numeric_fields_to_all_data(
    all_data_df: pd.DataFrame,
    results_df: pd.DataFrame,
    id_col: str = "id",
    field_a_col: str = "field_a",
    field_b_col: str = "field_b",
) -> pd.DataFrame:
    df = all_data_df.copy()

    # If no id column exists, enumerate 1..n
    if id_col not in results_df.columns:
        tmp = results_df.copy()
        tmp[id_col] = np.arange(1, len(tmp) + 1)
        results_df = tmp

    for _, row in results_df.iterrows():
        cid = int(row[id_col])
        fa_expr = row[field_a_col]
        fb_expr = row[field_b_col]

        df[f"{cid}_field_a"] = eval_field(fa_expr, df)
        df[f"{cid}_field_b"] = eval_field(fb_expr, df)

    return df

# ============================================================
import numpy as np
import pandas as pd
import operator as op

# ============================================================
# Comparison execution (field_a vs field_b) + optional cross
# Appends boolean columns: comparison_{id} to all_data_df
#
# Assumes you already have:
#   - eval_field(expr, df) from your previous working cell (bugfixed version)
#   - CMP_OPS dict mapping your DSL operators to python ops
#
# Works whether or not you already appended numeric columns:
#   {id}_field_a and {id}_field_b
# If they exist, we reuse them (faster). Otherwise, we evaluate field expressions.
# ============================================================

CMP_OPS = {
    "==": op.eq,
    "<=": op.le,
    ">=": op.ge,
    "=!": op.ne,   # DSL uses =! for !=
    "<": op.lt,
    ">": op.gt,
}

def apply_cross(bool_series: pd.Series) -> pd.Series:
    """Keep only rising edges (False -> True)."""
    b = bool_series.fillna(False).astype(bool)
    prev = b.shift(1).fillna(False)
    return (b & (~prev))

def apply_lookback_tolerance(base_bool: pd.Series, tol: int) -> pd.Series:
    """
    lookback_tolerance = n:
    If base_bool was True within the previous n timestamps, current becomes True.
    IMPORTANT: This uses ONLY the original base_bool shifts (no cascading).
    """
    if tol is None or int(tol) <= 0:
        return base_bool.fillna(False).astype(bool)

    tol = int(tol)
    b = base_bool.fillna(False).astype(bool)
    out = b.copy()
    for k in range(1, tol + 1):
        out |= b.shift(k).fillna(False)
    return out.astype(bool)

def append_comparison_booleans(
    all_data_df: pd.DataFrame,
    results_df: pd.DataFrame,
    id_col: str = "id",
    field_a_col: str = "field_a",
    field_b_col: str = "field_b",
    operator_col: str = "operator",
    cross_col: str = "cross",
    lookback_tol_col: str = "lookback_tolerance",
    out_prefix: str = "comparison_",
    reuse_numeric_if_present: bool = True,
) -> pd.DataFrame:
    """
    Returns a copy of all_data_df with appended boolean columns:
      comparison_{id}  (dtype: bool)

    results_df must contain at least:
      id, field_a, operator, field_b, cross
    optionally:
      lookback_tolerance
    """
    df = all_data_df.copy()

    # Ensure ids exist
    if id_col not in results_df.columns:
        tmp = results_df.copy()
        tmp[id_col] = np.arange(1, len(tmp) + 1)
        results_df = tmp

    for _, row in results_df.iterrows():
        cid = int(row[id_col])

        op_str = str(row[operator_col]).strip()
        if op_str not in CMP_OPS:
            raise ValueError(f"Illegal operator in results_df: {op_str} (id={cid})")

        # 1) Get numeric series for field_a / field_b
        fa_num_col = f"{cid}_field_a"
        fb_num_col = f"{cid}_field_b"

        if reuse_numeric_if_present and (fa_num_col in df.columns) and (fb_num_col in df.columns):
            fa = df[fa_num_col].astype(float)
            fb = df[fb_num_col].astype(float)
        else:
            fa_expr = row[field_a_col]
            fb_expr = row[field_b_col]
            fa = eval_field(fa_expr, df).astype(float)
            fb = eval_field(fb_expr, df).astype(float)

            # (optional) also store them for inspection
            df[fa_num_col] = fa
            df[fb_num_col] = fb

        # 2) Base comparison (bool per timestamp)
        base = CMP_OPS[op_str](fa, fb)
        base = pd.Series(base, index=df.index).fillna(False).astype(bool)

        # 3) lookback_tolerance (optional)
        tol = row.get(lookback_tol_col, None) if isinstance(row, pd.Series) else None
        if tol is not None and str(tol) != "nan":
            base = apply_lookback_tolerance(base, int(tol))

        # 4) cross (optional)
        use_cross = bool(row.get(cross_col, False))
        if use_cross:
            base = apply_cross(base)

        # 5) Attach to df
        df[f"{out_prefix}{cid}"] = base

    return df

# ============================================================
import numpy as np
import pandas as pd

# ============================================================
# Build bundled boolean series per condition class:
#   cond_class_1, cond_class_2, ...
#
# Rules implemented (robust to either interpretation):
# - results_df["class"] can be:
#     "1"  or  "1,2,3"
# - A comparison can belong to multiple classes (comma-separated).
# - A class can contain multiple comparisons.
# - Bundling logic: AND across all comparisons that belong to the class.
#
# Requires:
# - all_data_df already has comparison_{id} boolean columns
#   (from the previous working cell).
# ============================================================

def _parse_classes(cls_val) -> list[str]:
    if cls_val is None or (isinstance(cls_val, float) and np.isnan(cls_val)):
        return []
    s = str(cls_val).strip()
    if not s:
        return []
    # allow "1, 2,3" or "1 2 3" (commas preferred)
    parts = [p.strip() for p in s.replace(";", ",").split(",")]
    parts = [p for p in parts if p]
    return parts

def append_class_booleans(
    all_data_df: pd.DataFrame,
    results_df: pd.DataFrame,
    id_col: str = "id",
    class_col: str = "class",
    comparison_prefix: str = "comparison_",
    out_prefix: str = "cond_class_",
) -> pd.DataFrame:
    """
    Returns a copy of all_data_df with appended columns:
      cond_class_{k} = AND of all comparison_{id} that belong to class k
    """
    df = all_data_df.copy()

    # Ensure ids exist
    if id_col not in results_df.columns:
        tmp = results_df.copy()
        tmp[id_col] = np.arange(1, len(tmp) + 1)
        results_df = tmp

    # Map: class -> list of comparison ids that belong to it
    class_to_ids: dict[str, list[int]] = {}

    for _, row in results_df.iterrows():
        cid = int(row[id_col])
        classes = _parse_classes(row.get(class_col, ""))
        if not classes:
            continue
        for cls in classes:
            class_to_ids.setdefault(cls, []).append(cid)

    # Build bundled series per class
    for cls, ids in sorted(class_to_ids.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0])):
        # Start with True everywhere, then AND all comparisons
        bundled = pd.Series(True, index=df.index)

        for cid in ids:
            comp_col = f"{comparison_prefix}{cid}"
            if comp_col not in df.columns:
                raise KeyError(
                    f"Missing comparison column '{comp_col}'. "
                    f"Run append_comparison_booleans() first."
                )
            bundled &= df[comp_col].fillna(False).astype(bool)

        df[f"{out_prefix}{cls}"] = bundled.astype(bool)

    return df

# ============================================================
import re
import numpy as np
import pandas as pd

# ============================================================
# ACTIONS EVALUATION (entry/pause/exit) from cond_class_* booleans
#
# FIX: result may be a JSON STRING. We now auto-parse it.
#      (Your error: 'str' object has no attribute 'get')
#
# Assumes all_data_df already contains:
#   cond_class_1, cond_class_2, ... (bool)
#
# Output appended:
#   entry_allowed, pause_allowed, exit_allowed (bool)
# ============================================================

def _apply_cross_bool(b: pd.Series) -> pd.Series:
    b = b.fillna(False).astype(bool)
    prev = b.shift(1).fillna(False)
    return (b & (~prev))

def _window_bool_aggregate(target: pd.Series, n: int, z: int, mode: str, k: int) -> pd.Series:
    if n > z:
        raise ValueError(f"Invalid window: n>z ({n}>{z})")
    w = (z - n + 1)
    count_true = target.shift(n).rolling(w, min_periods=w).sum()
    mode = mode.lower()
    if mode == "min":
        out = count_true >= k
    elif mode == "max":
        out = count_true <= k
    elif mode == "exact":
        out = count_true == k
    else:
        raise ValueError(f"Unknown window mode: {mode}")
    return out.fillna(False).astype(bool)

# Supports both _1-5-ago and _1-5_ago
_CLAUSE_RE = re.compile(
    r"""
    ^\(
        (?P<classes>[0-9,\s]+)
     \)
     _
     (?P<bool>true|false)
     (?:
        _
        (?P<n>\d+)
        -
        (?P<z>\d+)
        (?:-ago|_ago)
        _
        (?P<mode>min|max|exact)
        -
        (?P<k>\d+)
     )?
     (?P<flags>(?:_(?:cross|switch))*)$
    """,
    re.VERBOSE | re.IGNORECASE,
)

def _parse_clause(clause: str):
    s = str(clause).strip()
    m = _CLAUSE_RE.match(s)
    if not m:
        raise ValueError(f"Illegal action clause: {s}")

    classes = [c.strip() for c in m.group("classes").split(",") if c.strip()]
    want_true = (m.group("bool").lower() == "true")

    n = m.group("n")
    z = m.group("z")
    mode = m.group("mode")
    k = m.group("k")

    if n is None:
        n = z = mode = k = None
    else:
        n = int(n); z = int(z); k = int(k)
        mode = mode.lower()

    flags = (m.group("flags") or "").lower()
    use_cross = "_cross" in flags
    use_switch = "_switch" in flags

    return classes, want_true, n, z, mode, k, use_cross, use_switch

def _normalize_action_groups(action_spec):
    """
    Normalize entry_if/pause_if/exit_if into:
      groups: list[list[str]]
    OR across groups, AND across clauses inside group.
    Accepts:
      - ["(1)_true", "(2)_true_1-5-ago_min-3"] (OR)
      - [["(1)_true", "(2)_true"], ["(3)_true"]] (OR of AND-groups)
      - "clause1 && clause2" (AND inside one group)
    """
    if action_spec is None:
        return []
    if isinstance(action_spec, (str, bytes)):
        action_spec = [action_spec]

    groups = []
    for item in action_spec:
        if isinstance(item, (list, tuple)):
            clauses = [str(x).strip() for x in item if str(x).strip()]
            if clauses:
                groups.append(clauses)
        else:
            s = str(item).strip()
            if not s:
                continue
            if "&&" in s:
                parts = [p.strip() for p in s.split("&&") if p.strip()]
                groups.append(parts)
            elif ";" in s:
                parts = [p.strip() for p in s.split(";") if p.strip()]
                groups.append(parts)
            else:
                groups.append([s])
    return groups

def _get_class_series(df: pd.DataFrame, cls: str, prefix: str) -> pd.Series:
    col = f"{prefix}{cls}"
    if col not in df.columns:
        raise KeyError(f"Missing class boolean column: {col}")
    return df[col].fillna(False).astype(bool)

def _apply_switch_gate(group_signal: pd.Series, df: pd.DataFrame, classes_used: list[str], class_prefix: str) -> pd.Series:
    """
    _switch semantics:
      After a trigger, each referenced class must have been False at least once since last trigger
      (not necessarily simultaneously) before another trigger is allowed.
    """
    idx = df.index
    out = pd.Series(False, index=idx)

    # cache class series (huge speedup)
    class_series = {c: _get_class_series(df, c, class_prefix) for c in classes_used}

    seen_false = {c: True for c in classes_used}  # allow first trigger

    for i in range(len(idx)):
        for c in classes_used:
            if not class_series[c].iloc[i]:
                seen_false[c] = True

        if group_signal.iloc[i] and all(seen_false.values()):
            out.iloc[i] = True
            for c in classes_used:
                seen_false[c] = False

    return out.astype(bool)

def _coerce_result_to_dict(result):
    """
    FIX: if result is a JSON string, parse it.
    Accepts:
      - dict
      - str (JSON)
    """
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        import json
        s = result.strip()
        # tolerate triple-backtick fenced JSON if present
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
            s = s.strip()
        return json.loads(s)
    raise TypeError(f"result must be dict or JSON string, got {type(result)}")

def eval_actions(
    all_data_df: pd.DataFrame,
    result,
    class_prefix: str = "cond_class_",
    out_entry: str = "entry_allowed",
    out_pause: str = "pause_allowed",
    out_exit: str = "exit_allowed",
) -> pd.DataFrame:
    """
    Returns df with appended:
      entry_allowed, pause_allowed, exit_allowed (bool series)
    """
    result = _coerce_result_to_dict(result)
    df = all_data_df.copy()

    def eval_action_list(action_list) -> pd.Series:
        groups = _normalize_action_groups(action_list)
        if not groups:
            return pd.Series(False, index=df.index)

        final_or = pd.Series(False, index=df.index)

        for group in groups:
            group_sig = pd.Series(True, index=df.index)

            group_cross = False
            group_switch = False
            classes_used_in_group = set()

            # AND across clauses
            for clause in group:
                classes, want_true, n, z, mode, k, use_cross, use_switch = _parse_clause(clause)
                classes_used_in_group.update(classes)
                group_cross = group_cross or use_cross
                group_switch = group_switch or use_switch

                comb = pd.Series(True, index=df.index)
                for c in classes:
                    comb &= _get_class_series(df, c, class_prefix)

                target = comb if want_true else (~comb)

                if n is not None:
                    target = _window_bool_aggregate(target, n, z, mode, k)

                group_sig &= target

            # flags apply at group-level
            classes_used_sorted = sorted(classes_used_in_group, key=lambda x: int(x) if str(x).isdigit() else str(x))

            if group_switch:
                group_sig = _apply_switch_gate(group_sig, df, classes_used_sorted, class_prefix)

            if group_cross:
                group_sig = _apply_cross_bool(group_sig)

            final_or |= group_sig

        return final_or.fillna(False).astype(bool)

    df[out_entry] = eval_action_list(result.get("entry_if", []))
    df[out_pause] = eval_action_list(result.get("pause_if", []))
    df[out_exit]  = eval_action_list(result.get("exit_if", []))

    return df

# ============================================================
import numpy as np
import pandas as pd

# ============================================================
def build_backtest_inputs(strategy_payload):
    strategy = parse_strategy_payload(strategy_payload)
    results_df = strategy_to_results_df(strategy)
    expressions = collect_strategy_expression_strings(results_df, strategy)
    extracted_contents = extract_innermost_parentheses_from_strings(expressions)
    unique_interval_asset_combinations = extract_interval_asset_combinations(results_df, strategy)
    indicators_for_calculation = extract_indicators(extracted_contents)

    print(results_df)
    print(unique_interval_asset_combinations)
    print(extracted_contents)
    print(indicators_for_calculation)

    all_data_df = fetch_market_data(unique_interval_asset_combinations)
    all_data_df = calc_kalman_price(all_data_df)
    all_data_df = calculate_indicators(all_data_df, indicators_for_calculation)
    all_data_df = calculate_indicators_without_lookback(all_data_df, indicators_without_lookback)
    all_data_df = append_numeric_fields_to_all_data(all_data_df, results_df)
    all_data_df = append_comparison_booleans(all_data_df, results_df)
    all_data_df = append_class_booleans(all_data_df, results_df)
    all_data_df = eval_actions(all_data_df, strategy)
    return strategy, results_df, all_data_df


_ACTIVE_ALLOWED_AST_NODES = tuple(
    node for node in (
        ast.Expression, ast.BinOp, ast.UnaryOp,
        _AST_NUM_NODE, ast.Constant, ast.Name,
        ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.USub, ast.UAdd,
        ast.Load,
    ) if node is not None
)
_ACTIVE_TOKEN_RE = re.compile(r"^\((?P<col>[^()]+)\)$")
_ACTIVE_CLAUSE_RE = re.compile(r"^(?P<lhs>.+?)\s*(?P<op>==|<=|>=|=!|!=|<|>)\s*(?P<rhs>.+)$")


def _normalize_active_all_clauses(spec) -> list[str]:
    clauses = []
    if spec is None:
        return clauses
    if isinstance(spec, (str, bytes)):
        spec = [spec]

    for item in spec:
        if isinstance(item, (list, tuple)):
            clauses.extend(_normalize_active_all_clauses(item))
            continue

        s = str(item).strip()
        if not s:
            continue

        if "&&" in s:
            clauses.extend(part.strip() for part in s.split("&&") if part.strip())
        elif ";" in s:
            clauses.extend(part.strip() for part in s.split(";") if part.strip())
        else:
            clauses.append(s)

    return clauses


def _extract_active_units(expr: str) -> tuple[str, list[str]]:
    units: list[str] = []
    out = []
    i = 0
    n = len(expr)

    while i < n:
        if expr[i] == "(":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                j += 1

            if depth != 0:
                raise ValueError(f"Unbalanced parentheses in active expression: {expr}")

            token = expr[i:j]
            if not _ACTIVE_TOKEN_RE.match(token):
                raise ValueError(
                    "Active conditions only support dataframe columns in parentheses, "
                    f"got: {token}"
                )

            units.append(token)
            out.append(f"__A{len(units) - 1}__")
            i = j
            continue

        out.append(expr[i])
        i += 1

    return "".join(out), units


def _eval_active_value_expr(expr: str, row: pd.Series, runtime_state: dict):
    expr = str(expr).strip()
    if not expr:
        raise ValueError("Empty active condition expression.")

    lowered = expr.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    try:
        return float(expr)
    except ValueError:
        pass

    expr_t, units = _extract_active_units(expr)
    node = ast.parse(expr_t, mode="eval")
    for n in ast.walk(node):
        if not isinstance(n, _ACTIVE_ALLOWED_AST_NODES):
            raise ValueError(f"Illegal syntax in active condition expression: {expr}")

    def _eval(n):
        if isinstance(n, ast.Expression):
            return _eval(n.body)

        if isinstance(n, ast.Constant):
            if isinstance(n.value, (bool, int, float)):
                return n.value
            raise ValueError(f"Illegal constant in active condition expression: {expr}")

        if _AST_NUM_NODE is not None and isinstance(n, _AST_NUM_NODE):
            return n.n

        if isinstance(n, ast.Name):
            name = n.id
            if name.startswith("__A") and name.endswith("__"):
                idx = int(name[3:-2])
                token = units[idx]
                col_match = _ACTIVE_TOKEN_RE.match(token)
                col = col_match.group("col").strip()
                if col not in row.index:
                    raise KeyError(f"Column not found for active condition: {col}")
                return row[col]

            lowered_name = name.lower()
            if lowered_name == "true":
                return True
            if lowered_name == "false":
                return False
            if name in runtime_state:
                return runtime_state[name]
            raise ValueError(f"Unknown runtime field in active condition: {name}")

        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            raise ValueError(f"Unsupported unary op in active condition: {expr}")

        if isinstance(n, ast.BinOp):
            l = _eval(n.left)
            r = _eval(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, ast.Div):
                return l / r
            raise ValueError(f"Unsupported binary op in active condition: {expr}")

        raise ValueError(f"Unsupported AST node in active condition: {expr}")

    return _eval(node)


def _evaluate_active_clause(clause: str, row: pd.Series, runtime_state: dict) -> bool:
    s = str(clause).strip()
    m = _ACTIVE_CLAUSE_RE.match(s)
    if not m:
        raise ValueError(f"Illegal active condition clause: {s}")

    lhs = _eval_active_value_expr(m.group("lhs"), row, runtime_state)
    rhs = _eval_active_value_expr(m.group("rhs"), row, runtime_state)
    op_key = m.group("op")
    if op_key == "!=":
        op_key = "=!"

    return bool(CMP_OPS[op_key](lhs, rhs))


def has_active_condition_groups(active_conditions, action: str) -> bool:
    if not isinstance(active_conditions, dict):
        return False

    all_clauses = _normalize_active_all_clauses(active_conditions.get(f"{action}_if_all", []))
    any_groups = _normalize_action_groups(active_conditions.get(f"{action}_if_any", []))
    return bool(all_clauses or any_groups)


def eval_active_condition_action(
    active_conditions,
    action: str,
    row: pd.Series,
    runtime_state: dict,
) -> bool:
    if not has_active_condition_groups(active_conditions, action):
        return False

    all_clauses = _normalize_active_all_clauses(active_conditions.get(f"{action}_if_all", []))
    any_groups = _normalize_action_groups(active_conditions.get(f"{action}_if_any", []))

    all_ok = all(_evaluate_active_clause(clause, row, runtime_state) for clause in all_clauses) if all_clauses else True
    any_ok = any(
        all(_evaluate_active_clause(clause, row, runtime_state) for clause in group)
        for group in any_groups
    ) if any_groups else True

    return bool(all_ok and any_ok)


# CONFIG
# ============================================================
PRICE_COL = "15m_GC=F_close"

# Fees / slippage (simple)
FEE_RATE = 0.0002          # 2 bps per fill
SLIPPAGE_UNITS = 0.0       # e.g. 0.2 for XAU CFDs; 0 for now

# Portfolio / risk
START_EQUITY = 10000.0
LEVERAGE = 20
MAX_DRAWDOWN_PCT = 100.0   # peak-to-trough DD in percent
MAX_OPEN_TRADES = 5
MAX_TRADES_PER_SETUP = 3
SAFETY_FACTOR = 0.5        # only use <= 50% of free margin
MAX_RISK_PER_TRADE = 0.005  # conservative 0.5% equity risk budget per trade
MAX_POSITION_SIZE_PCT = 10.0  # cap each entry's notional at 10% of equity

# Instrument sizing
CONTRACT_MULTIPLIER = 1.0   # adjust for your product

# SL/TP (static)
SL_MIN = 2.0
SL_MAX = 50.0
SL_DEFAULT_DIST = 10.0
SL_SWING_LOOKBACK = 20
SL_ATR_LOOKBACK = 14
SL_ATR_MULT = 1.5
SL_BUFFER_UNITS = 0.0
TP_R_MULT = 2.0            # static TP distance = R-multiple of SL distance

# Trailing TP spec:
# Use one of:
#   None
# "(trailing,5,1,12)"   -> n=5%, z=1%, k=12%
#   "(trailing,5,0)"      -> n=5%, z=0%, no k
TRAILING_SPEC = "(trailing,4,4)"  # <- change or set to None to disable trailing

# Legacy scale-in fallback used when the strategy does not define active_conditions.buy_*
ACTIVE_SCALEIN_ENABLE = True
ACTIVE_WINDOW_BARS = 100
ACTIVE_PRICE_DISCOUNT = 3.0

# ============================================================
# Helpers
# ============================================================
def apply_fill_price(raw_price: float, side: str) -> float:
    if side == "buy":
        return float(raw_price) + float(SLIPPAGE_UNITS)
    return float(raw_price) - float(SLIPPAGE_UNITS)

def fee_from_notional(notional: float) -> float:
    return float(abs(notional) * float(FEE_RATE))

def parse_trailing_spec(spec) -> dict | None:
    """
    spec examples:
      "(trailing,5,1,12)"
      "(trailing,5,0)"
      None
    returns dict: {"n":0.05, "z":0.01, "k":0.12 or None}
    """
    if spec is None:
        return None
    s = str(spec).strip()
    if not s:
        return None
    s = s.strip("()").replace("%", "").replace(" ", "")
    parts = s.split(",")
    if len(parts) < 3:
        return None
    if parts[0].lower() != "trailing":
        return None

    def _pct(x):
        return float(x) / 100.0

    n = _pct(parts[1])
    z = _pct(parts[2])
    k = _pct(parts[3]) if len(parts) >= 4 and parts[3] != "" else None
    if n < 0 or z < 0 or (k is not None and k < 0):
        raise ValueError(f"Trailing spec percentages must be non-negative: {spec}")
    return {"n": n, "z": z, "k": k}

TRAIL = parse_trailing_spec(TRAILING_SPEC)

def _derive_price_col(base_col: str, field: str) -> str | None:
    if base_col.endswith("_close"):
        return f"{base_col[:-len('_close')]}_{field}"
    if base_col.endswith("_close_kalman"):
        return f"{base_col[:-len('_close_kalman')]}_{field}"
    return None


def compute_sl_dist_long(df: pd.DataFrame, i: int, entry_price: float) -> float:
    low_col = _derive_price_col(PRICE_COL, "low")
    high_col = _derive_price_col(PRICE_COL, "high")
    close_col = _derive_price_col(PRICE_COL, "close") or PRICE_COL

    dist_candidates = []

    if low_col in df.columns:
        swing_start = max(0, i - int(SL_SWING_LOOKBACK) + 1)
        swing_window = pd.to_numeric(df[low_col].iloc[swing_start:i + 1], errors="coerce")
        swing_low = swing_window.min()
        if pd.notna(swing_low):
            dist_candidates.append(float(entry_price - float(swing_low) + float(SL_BUFFER_UNITS)))

    if high_col in df.columns and low_col in df.columns and close_col in df.columns:
        atr_start = max(0, i - int(SL_ATR_LOOKBACK) + 1)
        highs = pd.to_numeric(df[high_col].iloc[atr_start:i + 1], errors="coerce")
        lows = pd.to_numeric(df[low_col].iloc[atr_start:i + 1], errors="coerce")
        prev_close = pd.to_numeric(df[close_col].shift(1).iloc[atr_start:i + 1], errors="coerce")

        true_range = pd.concat(
            [
                (highs - lows).abs(),
                (highs - prev_close).abs(),
                (lows - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1, skipna=True)
        atr = true_range.dropna().mean()
        if pd.notna(atr):
            dist_candidates.append(float(SL_ATR_MULT) * float(atr))

    finite_candidates = [d for d in dist_candidates if np.isfinite(d) and d > 0]
    sl_dist = max(finite_candidates) if finite_candidates else float(SL_DEFAULT_DIST)
    return float(np.clip(sl_dist, SL_MIN, SL_MAX))

# ============================================================
# Trade factory
# ============================================================
def new_trade(trade_id, entry_i, entry_price, qty, sl_price, tp_price, trailing_cfg, fee_entry):
    return {
        "trade_id": int(trade_id),
        "entry_i": int(entry_i),
        "entry_price": float(entry_price),
        "qty": float(qty),
        "sl_price": float(sl_price),
        "tp_price": float(tp_price) if tp_price is not None else None,
        "fee_entry": float(fee_entry),

        # Trailing state
        "trailing": trailing_cfg,            # {"n":..,"z":..,"k":..} or None
        "peak_price": float(entry_price),    # highest mark since entry
        "trailing_active": False,
        "trail_stop_price": None,            # updated when active

        # Stats
        "mae": 0.0,
        "mfe": 0.0,
    }

# ============================================================
# Backtest
# ============================================================
def run_backtest(all_data_df: pd.DataFrame, strategy_payload=None):
    strategy = parse_strategy_payload(strategy_payload) if strategy_payload is not None else {}
    risk_management = strategy.get("risk_management", {}) if isinstance(strategy, dict) else {}
    risk_per_trade_pct = float(risk_management.get("risk_per_trade_pct", MAX_RISK_PER_TRADE * 100.0))
    max_position_size_pct = float(risk_management.get("max_position_size_pct", MAX_POSITION_SIZE_PCT))
    if not 0 < risk_per_trade_pct <= 5:
        raise ValueError("risk_per_trade_pct must be greater than 0 and at most 5.")
    if not 0 < max_position_size_pct <= 100:
        raise ValueError("max_position_size_pct must be greater than 0 and at most 100.")
    active_conditions = strategy.get("active_conditions", {}) if isinstance(strategy, dict) else {}
    has_runtime_buy = has_active_condition_groups(active_conditions, "buy")
    has_runtime_exit = has_active_condition_groups(active_conditions, "exit")
    use_legacy_active_scalein = ACTIVE_SCALEIN_ENABLE and not has_runtime_buy

    df = all_data_df.copy()
    for c in [PRICE_COL, "entry_allowed", "pause_allowed", "exit_allowed"]:
        if c not in df.columns:
            raise KeyError(f"Missing required column: {c}")

    price = df[PRICE_COL].to_numpy(dtype=float)
    entry_allowed = df["entry_allowed"].to_numpy(dtype=bool)
    pause_allowed = df["pause_allowed"].to_numpy(dtype=bool)
    exit_allowed = df["exit_allowed"].to_numpy(dtype=bool)

    cash = float(START_EQUITY)
    realized_pnl = 0.0
    peak_equity = float(START_EQUITY)
    halted = False

    open_trades = []
    closed_trades = []
    setup_active = False
    setup_entry_i = None
    setup_trade_count = 0

    N = len(df)
    equity_curve = np.full(N, np.nan, dtype=float)
    open_pnl_curve = np.full(N, np.nan, dtype=float)
    used_margin_curve = np.full(N, np.nan, dtype=float)
    free_margin_curve = np.full(N, np.nan, dtype=float)
    margin_level_curve = np.full(N, np.nan, dtype=float)
    open_trades_curve = np.full(N, np.nan, dtype=float)
    realized_pnl_curve = np.full(N, np.nan, dtype=float)

    trade_id_seq = 1

    def calc_open_pnl(mark_price: float) -> float:
        pnl = 0.0
        for tr in open_trades:
            pnl += (mark_price - tr["entry_price"]) * tr["qty"] * CONTRACT_MULTIPLIER
        return float(pnl)

    def calc_used_margin(mark_price: float) -> float:
        used = 0.0
        for tr in open_trades:
            notional = tr["qty"] * mark_price * CONTRACT_MULTIPLIER
            used += abs(notional) / float(LEVERAGE)
        return float(used)

    def avg_entry_price() -> float | None:
        if not open_trades:
            return None
        qty_sum = sum(tr["qty"] for tr in open_trades)
        if qty_sum == 0:
            return None
        return float(sum(tr["qty"] * tr["entry_price"] for tr in open_trades) / qty_sum)

    def close_all(i: int, reason: str):
        nonlocal cash, realized_pnl, open_trades, setup_active, setup_entry_i, setup_trade_count

        if not open_trades:
            return

        exit_raw = float(price[i])
        exit_px = apply_fill_price(exit_raw, "sell")

        for tr in open_trades:
            notional_exit = tr["qty"] * exit_px * CONTRACT_MULTIPLIER
            fee_exit = fee_from_notional(notional_exit)
            pnl = (exit_px - tr["entry_price"]) * tr["qty"] * CONTRACT_MULTIPLIER

            cash += pnl
            cash -= fee_exit
            realized_pnl += pnl - fee_exit

            closed_trades.append((
                tr["trade_id"],
                tr["entry_i"],
                i,
                tr["entry_price"],
                exit_px,
                tr["qty"],
                pnl,
                tr["fee_entry"],
                fee_exit,
                reason,
            ))

        open_trades = []
        setup_active = False
        setup_entry_i = None
        setup_trade_count = 0

    def try_open_trade(i: int, reason: str) -> bool:
        nonlocal cash, realized_pnl, trade_id_seq, setup_active, setup_entry_i, setup_trade_count

        if halted:
            return False
        if len(open_trades) >= int(MAX_OPEN_TRADES):
            return False

        entry_raw = float(price[i])
        entry_px = apply_fill_price(entry_raw, "buy")

        sl_dist = compute_sl_dist_long(df, i, entry_px)
        if not np.isfinite(sl_dist) or sl_dist <= 0:
            return False

        sl_price = entry_px - sl_dist
        tp_price = entry_px + (TP_R_MULT * sl_dist) if TP_R_MULT is not None else None

        mark_price = float(price[i])
        open_pnl = calc_open_pnl(mark_price)
        equity = cash + open_pnl

        risk_budget = max(0.0, equity * (risk_per_trade_pct / 100.0))
        risk_per_unit = sl_dist * CONTRACT_MULTIPLIER
        if risk_per_unit <= 0:
            return False

        qty = risk_budget / risk_per_unit
        max_position_notional = max(0.0, equity * (max_position_size_pct / 100.0))
        max_position_qty = max_position_notional / (entry_px * CONTRACT_MULTIPLIER)
        qty = min(qty, max_position_qty)
        if not np.isfinite(qty) or qty <= 0:
            return False

        used_margin = calc_used_margin(mark_price)
        equity = cash + calc_open_pnl(mark_price)
        free_margin = equity - used_margin

        notional = qty * entry_px * CONTRACT_MULTIPLIER
        required_margin = abs(notional) / float(LEVERAGE)
        if required_margin > free_margin * float(SAFETY_FACTOR):
            return False

        fee_entry = fee_from_notional(notional)
        if cash - fee_entry < 0:
            return False
        cash -= fee_entry
        realized_pnl -= fee_entry

        tr = new_trade(trade_id_seq, i, entry_px, qty, sl_price, tp_price, TRAIL, fee_entry)
        trade_id_seq += 1
        open_trades.append(tr)

        if not setup_active:
            setup_active = True
            setup_entry_i = i
            setup_trade_count = 1
        else:
            setup_trade_count += 1

        return True

    def update_trailing_and_check_exit(mark_px: float) -> str | None:
        if not open_trades:
            return None

        for tr in open_trades:
            entry = tr["entry_price"]

            if mark_px > tr["peak_price"]:
                tr["peak_price"] = float(mark_px)

            ret_pct = (mark_px - entry) / entry
            peak_ret_pct = (tr["peak_price"] - entry) / entry

            tr["mfe"] = max(tr["mfe"], (tr["peak_price"] - entry))
            tr["mae"] = min(tr["mae"], (mark_px - entry))

            cfg = tr["trailing"]
            if cfg is not None:
                n = cfg["n"]
                z = cfg["z"]
                k = cfg.get("k", None)

                if (k is not None) and (ret_pct >= k):
                    return "TRAIL_TP_K"

                if (not tr["trailing_active"]) and (peak_ret_pct >= n):
                    tr["trailing_active"] = True
                    tr["trail_stop_price"] = entry * (1.0 + z)

                if tr["trailing_active"]:
                    gap = n - z
                    stop_pct = peak_ret_pct - gap
                    stop_price = entry * (1.0 + stop_pct)

                    if tr["trail_stop_price"] is None or stop_price > tr["trail_stop_price"]:
                        tr["trail_stop_price"] = float(stop_price)

                    if mark_px <= float(tr["trail_stop_price"]):
                        return "TRAIL_STOP_HIT"

            if tr["tp_price"] is not None and mark_px >= float(tr["tp_price"]):
                return "TP_HIT"
            if mark_px <= float(tr["sl_price"]):
                return "SL_HIT"

        return None

    for i in range(N):
        mark_px = float(price[i])
        open_pnl = calc_open_pnl(mark_px)
        used_margin = calc_used_margin(mark_px)
        equity = cash + open_pnl
        free_margin = equity - used_margin
        margin_level = np.inf if used_margin <= 0 else (equity / used_margin)
        avg_entry = avg_entry_price()

        peak_equity = max(peak_equity, equity)
        dd_pct = 0.0 if peak_equity <= 0 else ((peak_equity - equity) / peak_equity) * 100.0

        equity_curve[i] = equity
        open_pnl_curve[i] = open_pnl
        used_margin_curve[i] = used_margin
        free_margin_curve[i] = free_margin
        margin_level_curve[i] = margin_level
        open_trades_curve[i] = len(open_trades)
        realized_pnl_curve[i] = realized_pnl

        row = df.iloc[i]
        runtime_state = {
            "rt_equity": float(equity),
            "rt_cash": float(cash),
            "rt_used_margin": float(used_margin),
            "rt_free_margin": float(free_margin),
            "rt_margin_level": float(margin_level),
            "rt_open_trades": int(len(open_trades)),
            "rt_open_pnl": float(open_pnl),
            "rt_realized_pnl": float(realized_pnl),
            "rt_avg_entry_price": float(avg_entry) if avg_entry is not None else np.nan,
            "rt_bars_since_setup_entry": float(i - setup_entry_i) if setup_active and setup_entry_i is not None else np.nan,
            "rt_setup_active": bool(setup_active),
            "rt_setup_entry_index": int(setup_entry_i) if setup_entry_i is not None else -1,
        }

        if (not halted) and (dd_pct > float(MAX_DRAWDOWN_PCT)):
            close_all(i, reason="FORCED_MAX_DD")
            halted = True
            continue

        active_exit_signal = False
        if open_trades and has_runtime_exit:
            active_exit_signal = eval_active_condition_action(active_conditions, "exit", row, runtime_state)

        if open_trades and (exit_allowed[i] or active_exit_signal):
            reason = "ACTIVE_EXIT_SIGNAL" if active_exit_signal and not exit_allowed[i] else "EXIT_SIGNAL"
            close_all(i, reason=reason)
            continue

        trig = update_trailing_and_check_exit(mark_px)
        if trig is not None and open_trades:
            close_all(i, reason=trig)
            continue

        if pause_allowed[i]:
            continue

        if has_runtime_buy and open_trades and setup_trade_count < int(MAX_TRADES_PER_SETUP):
            if eval_active_condition_action(active_conditions, "buy", row, runtime_state):
                _ = try_open_trade(i, reason="ACTIVE_CONDITION_BUY")
        elif use_legacy_active_scalein and open_trades and setup_active and setup_entry_i is not None:
            bars_since = i - setup_entry_i
            if (
                avg_entry is not None
                and bars_since <= int(ACTIVE_WINDOW_BARS)
                and mark_px <= (avg_entry - float(ACTIVE_PRICE_DISCOUNT))
                and setup_trade_count < int(MAX_TRADES_PER_SETUP)
            ):
                _ = try_open_trade(i, reason="ACTIVE_SCALE_IN")

        if entry_allowed[i] and (not halted):
            if (not setup_active) or (setup_trade_count < int(MAX_TRADES_PER_SETUP)):
                _ = try_open_trade(i, reason="ENTRY_SIGNAL")

    if open_trades:
        close_all(N - 1, reason="EOD_CLOSE")

    trades_df = pd.DataFrame(
        closed_trades,
        columns=[
            "trade_id",
            "entry_i",
            "exit_i",
            "entry_price",
            "exit_price",
            "qty",
            "pnl_raw",
            "fee_entry",
            "fee_exit",
            "exit_reason",
        ],
    )
    if len(trades_df) > 0:
        trades_df["fee_total"] = trades_df["fee_entry"] + trades_df["fee_exit"]
        trades_df["pnl_net_approx"] = trades_df["pnl_raw"] - trades_df["fee_total"]

    curve_df = pd.DataFrame(
        {
            "equity": equity_curve,
            "open_pnl": open_pnl_curve,
            "used_margin": used_margin_curve,
            "free_margin": free_margin_curve,
            "margin_level": margin_level_curve,
            "open_trades": open_trades_curve,
            "realized_pnl": realized_pnl_curve,
        },
        index=df.index,
    )

    return trades_df, curve_df

def main(strategy_payload=None):
    strategy_result = strategy_payload
    if strategy_result is None:
        strategy_result = request_strategy_from_llm(user_prompt, system_prompt)

    print(strategy_result)
    strategy, results_df, all_data_df = build_backtest_inputs(strategy_result)
    trades_df, curve_df = run_backtest(all_data_df, strategy_payload=strategy)

    print("Closed trades:", len(trades_df))
    print("Final equity:", float(curve_df["equity"].iloc[-1]))
    print("Total pnl:", float(curve_df["equity"].iloc[-1] - START_EQUITY))
    print(trades_df.head(50))

    return strategy, results_df, all_data_df, trades_df, curve_df


if __name__ == "__main__":
    strategy, results_df, all_data_df, trades_df, curve_df = main()
