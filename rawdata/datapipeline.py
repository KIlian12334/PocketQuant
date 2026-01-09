import os
import math
import pandas as pd
import numpy as np

# ============================================================
# Fast, memory-safe trade -> candle aggregator (chunked)
# Input trade CSV lines: ts,price,qty  (ts as unix seconds; qty>0)
# ============================================================

def _ffill_zero_sign(sign_arr: np.ndarray, last_sign: int) -> np.ndarray:
    """
    sign_arr: np.int8 array with values in {-1, 0, +1}
    Replace 0s by forward-filling last non-zero sign.
    Uses pandas ffill (C-optimized) to avoid Python loops.
    """
    # Convert to float with NaNs for zeros, ffill, then fill initial with last_sign
    s = pd.Series(sign_arr.astype(np.float32))
    s = s.replace(0.0, np.nan).ffill()
    if last_sign == 0:
        s = s.fillna(0.0)
    else:
        s = s.fillna(float(last_sign))
    return s.astype(np.int8).to_numpy()


def _aggregate_complete_buckets(df: pd.DataFrame, interval_s: int) -> pd.DataFrame:
    """
    df must contain columns:
      ts(int64 seconds), price(float64), qty(float64),
      buy_qty(float64), sell_qty(float64), bucket(int64 seconds)
    Aggregates df into candles per bucket.
    """
    # vwap numerator
    df.loc[:, "pv"] = df["price"] * df["qty"]

    g = df.groupby("bucket", sort=True, observed=True)

    out = g.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("qty", "sum"),
        trade_count=("qty", "size"),
        buy_volume=("buy_qty", "sum"),
        sell_volume=("sell_qty", "sum"),
        vwap_num=("pv", "sum"),
    ).reset_index()

    out["interval_s"] = interval_s
    out["delta"] = out["buy_volume"] - out["sell_volume"]
    out["vwap"] = out["vwap_num"] / out["volume"].replace(0.0, np.nan)
    out.drop(columns=["vwap_num"], inplace=True)

    # Rename bucket->ts (bucket start)
    out.rename(columns={"bucket": "ts"}, inplace=True)

    return out


def trades_to_candles_maxinfo(
    trade_csv_path: str,
    symbol: str,
    intervals=(10, 30),
    out_path: str = "candles_out.parquet",
    chunksize: int = 1_000_000,
) -> str:
    """
    Reads a large trade csv in chunks and writes aggregated candles to a Parquet file.
    Designed for ~5M trades on a normal laptop.

    Assumes input CSV has NO header and columns are:
      ts,price,qty
    where ts is unix seconds (int), price/qty are decimal numbers.

    Output columns:
      ts, symbol, interval_s, open, high, low, close, volume, trade_count,
      buy_volume, sell_volume, delta, vwap
    """
    intervals = tuple(int(x) for x in intervals)
    assert all(i > 0 for i in intervals)

    # Per-interval tail trades (last incomplete bucket)
    tail = {i: None for i in intervals}

    # State for tick-rule sign across chunk boundaries
    prev_price = None
    last_sign = 0  # last non-zero sign

    # Prepare output file (CSV format)
    # We avoid keeping all candles in RAM.

    if os.path.exists(out_path):
        os.remove(out_path)

    # Fast CSV reading: specify dtypes
    reader = pd.read_csv(
        trade_csv_path,
        header=None,
        names=["ts", "price", "qty"],
        dtype={"ts": "int64", "price": "float64", "qty": "float64"},
        chunksize=chunksize,
        engine="c",
    )

    for chunk_idx, df in enumerate(reader):
        # Drop any bad rows quickly (should be rare)
        df = df.dropna()
        if df.empty:
            continue

        # Ensure sorted by ts if needed (expensive; assume already sorted)
        # df = df.sort_values("ts", kind="mergesort")

        # ---- Tick-rule sign for buy/sell proxy ----
        prices = df["price"].to_numpy(np.float64, copy=False)

        if prev_price is None:
            prev_prices = np.empty_like(prices)
            prev_prices[0] = prices[0]
            prev_prices[1:] = prices[:-1]
        else:
            prev_prices = np.empty_like(prices)
            prev_prices[0] = prev_price
            prev_prices[1:] = prices[:-1]

        diff = prices - prev_prices
        sign_raw = np.sign(diff).astype(np.int8)  # -1, 0, +1
        sign = _ffill_zero_sign(sign_raw, last_sign)

        # Update cross-chunk state
        prev_price = float(prices[-1])
        # last non-zero sign in this chunk (scan from end)
        nz = sign[sign != 0]
        if nz.size > 0:
            last_sign = int(nz[-1])

        qty = df["qty"].to_numpy(np.float64, copy=False)

        # Buy/Sell volumes via tick-rule
        buy_qty = np.where(sign > 0, qty, 0.0)
        sell_qty = np.where(sign < 0, qty, 0.0)

        df["buy_qty"] = buy_qty
        df["sell_qty"] = sell_qty

        # ---- Aggregate for each interval ----
        for interval_s in intervals:
            # Attach previous tail for this interval
            if tail[interval_s] is not None and not tail[interval_s].empty:
                df_i = pd.concat([tail[interval_s], df], axis=0, ignore_index=True)
            else:
                df_i = df

            # Compute bucket start (unix seconds)
            # Using int64 arithmetic for speed.
            ts_vals = df_i["ts"].to_numpy(np.int64, copy=False)
            bucket = (ts_vals // interval_s) * interval_s
            df_i = df_i.copy(deep=False)
            df_i["bucket"] = bucket

            # Split off the last (possibly incomplete) bucket as tail
            last_bucket = int(bucket[-1])
            mask_tail = df_i["bucket"] == last_bucket
            complete = df_i.loc[~mask_tail]
            tail[interval_s] = df_i.loc[mask_tail].copy()

            if complete.empty:
                continue

            candles = _aggregate_complete_buckets(complete, interval_s)
            candles["symbol"] = symbol

            # Optional: convert unix seconds -> timestamp later in BQ load; keep int for compactness now.
            # candles["ts"] = pd.to_datetime(candles["ts"], unit="s", utc=True)

            # Write incrementally to CSV instead of Parquet
            candles.to_csv(out_path, mode='a', header=not os.path.exists(out_path), index=False)

        if (chunk_idx + 1) % 5 == 0:
            print(f"Processed chunks: {chunk_idx + 1}")

    # Flush remaining tails (final buckets)
    for interval_s in intervals:
        if tail[interval_s] is None or tail[interval_s].empty:
            continue
        df_i = tail[interval_s].copy()
        ts_vals = df_i["ts"].to_numpy(np.int64, copy=False)
        df_i["bucket"] = (ts_vals // interval_s) * interval_s
        candles = _aggregate_complete_buckets(df_i, interval_s)
        candles["symbol"] = symbol
        # Write to CSV
        candles.to_csv(out_path, mode='a', header=not os.path.exists(out_path), index=False)

    print(f"Done. Wrote: {out_path}")
    return out_path


# =======================
# Example usage
# =======================
import os
script_dir = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(script_dir, "ethusdc.csv")
print(f"Reading CSV from: {csv_path}")
print(f"CSV exists: {os.path.exists(csv_path)}")

out_file = trades_to_candles_maxinfo(
trade_csv_path=csv_path,
symbol="ETHUSD",
intervals=(10, 30),
out_path=os.path.join(script_dir, "ethusdc_candles.csv"),
chunksize=1_000_000,
)
