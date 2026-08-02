"""Idempotently ingest CoinAPI 1-minute OHLCV candles into BigQuery."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import io
import json
import os
import time
from typing import Iterable

import requests

import coinapi_market_data as market_data


DEFAULT_SYMBOL_ID = "COINBASE_SPOT_BTC_USD"
DEFAULT_START = "2015-01-01T00:00:00Z"
PAGE_LIMIT = 100_000
AUTO_UPDATE_ENABLED_ENV = "POCKETQUANT_COINAPI_AUTO_UPDATE_ENABLED"

TABLE_SCHEMA = [
    ("symbol_id", "STRING", "REQUIRED"),
    ("time_period_start", "TIMESTAMP", "REQUIRED"),
    ("time_period_end", "TIMESTAMP", "NULLABLE"),
    ("time_open", "TIMESTAMP", "NULLABLE"),
    ("time_close", "TIMESTAMP", "NULLABLE"),
    ("price_open", "FLOAT", "NULLABLE"),
    ("price_high", "FLOAT", "NULLABLE"),
    ("price_low", "FLOAT", "NULLABLE"),
    ("price_close", "FLOAT", "NULLABLE"),
    ("volume_traded", "FLOAT", "NULLABLE"),
    ("trades_count", "INTEGER", "NULLABLE"),
    ("ingested_at", "TIMESTAMP", "REQUIRED"),
]


class CoinAPIIngestError(RuntimeError):
    """Raised when CoinAPI or BigQuery ingestion cannot complete safely."""


def automatic_updates_enabled() -> bool:
    """Return whether scheduled CoinAPI ingestion may make paid API requests."""

    value = os.getenv(AUTO_UPDATE_ENABLED_ENV)
    if value is None:
        return True
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _bigquery_module():
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise CoinAPIIngestError(
            "google-cloud-bigquery is required for CoinAPI ingestion."
        ) from exc
    return bigquery


def ensure_bigquery_resources(client=None) -> None:
    bigquery = _bigquery_module()
    client = client or bigquery.Client(
        project=market_data.bigquery_project(),
        location=market_data.bigquery_location(),
    )
    dataset_id = (
        f"{market_data.bigquery_project()}.{market_data.bigquery_dataset()}"
    )
    dataset = bigquery.Dataset(dataset_id)
    dataset.location = market_data.bigquery_location()
    client.create_dataset(dataset, exists_ok=True)

    schema = [
        bigquery.SchemaField(name, field_type, mode=mode)
        for name, field_type, mode in TABLE_SCHEMA
    ]
    table = bigquery.Table(market_data.fully_qualified_table(), schema=schema)
    table.time_partitioning = bigquery.TimePartitioning(
        type_=bigquery.TimePartitioningType.DAY,
        field="time_period_start",
    )
    table.clustering_fields = ["symbol_id"]
    client.create_table(table, exists_ok=True)


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    # CoinAPI's OHLCV history endpoint rejects otherwise valid ISO-8601 values
    # when they include fractional seconds. Normalize every request boundary to
    # its documented whole-second UTC form.
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _coinapi_key() -> str:
    key = str(os.getenv("COINAPI_API_KEY", "")).strip()
    if not key:
        raise CoinAPIIngestError(
            "COINAPI_API_KEY is missing. Store it in Google Secret Manager; "
            "never commit it to the repository."
        )
    return key


def fetch_page(
    symbol_id: str,
    start: datetime,
    end: datetime,
    *,
    session: requests.Session | None = None,
    limit: int = PAGE_LIMIT,
) -> list[dict]:
    session = session or requests.Session()
    url = (
        "https://api-emea.coinapi.io/v1/ohlcv/"
        f"{symbol_id}/history"
    )
    response = session.get(
        url,
        headers={"X-CoinAPI-Key": _coinapi_key()},
        params={
            "period_id": "1MIN",
            "time_start": _iso(start),
            "time_end": _iso(end),
            "limit": int(limit),
            "include_empty_items": "false",
        },
        timeout=90,
    )
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After", "unknown")
        raise CoinAPIIngestError(
            f"CoinAPI rate limit reached (Retry-After: {retry_after})."
        )
    if not response.ok:
        detail = response.text[:300].replace(_coinapi_key(), "[redacted]")
        raise CoinAPIIngestError(
            f"CoinAPI returned HTTP {response.status_code}: {detail}"
        )
    payload = response.json()
    if not isinstance(payload, list):
        raise CoinAPIIngestError("CoinAPI returned an unexpected OHLCV payload.")
    return payload


def _normalized_rows(symbol_id: str, rows: Iterable[dict]) -> list[dict]:
    ingested_at = _iso(datetime.now(timezone.utc))
    normalized = []
    for row in rows:
        start = row.get("time_period_start")
        if not start:
            continue
        normalized.append(
            {
                "symbol_id": symbol_id,
                "time_period_start": start,
                "time_period_end": row.get("time_period_end"),
                "time_open": row.get("time_open"),
                "time_close": row.get("time_close"),
                "price_open": row.get("price_open"),
                "price_high": row.get("price_high"),
                "price_low": row.get("price_low"),
                "price_close": row.get("price_close"),
                "volume_traded": row.get("volume_traded"),
                "trades_count": row.get("trades_count"),
                "ingested_at": ingested_at,
            }
        )
    return normalized


def _load_page(client, symbol_id: str, rows: list[dict]) -> int:
    if not rows:
        return 0
    bigquery = _bigquery_module()
    normalized = _normalized_rows(symbol_id, rows)
    staging = (
        f"{market_data.bigquery_project()}.{market_data.bigquery_dataset()}."
        "coinapi_ohlcv_1m_staging"
    )
    body = "\n".join(json.dumps(row, separators=(",", ":")) for row in normalized)
    stream = io.BytesIO(body.encode("utf-8"))
    schema = [
        bigquery.SchemaField(name, field_type, mode=mode)
        for name, field_type, mode in TABLE_SCHEMA
    ]
    load_config = bigquery.LoadJobConfig(
        schema=schema,
        source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    client.load_table_from_file(
        stream,
        staging,
        job_config=load_config,
        location=market_data.bigquery_location(),
    ).result()

    target = market_data.fully_qualified_table()
    merge_sql = f"""
        MERGE `{target}` AS target
        USING `{staging}` AS source
        ON target.symbol_id = source.symbol_id
           AND target.time_period_start = source.time_period_start
        WHEN MATCHED THEN UPDATE SET
          time_period_end = source.time_period_end,
          time_open = source.time_open,
          time_close = source.time_close,
          price_open = source.price_open,
          price_high = source.price_high,
          price_low = source.price_low,
          price_close = source.price_close,
          volume_traded = source.volume_traded,
          trades_count = source.trades_count,
          ingested_at = source.ingested_at
        WHEN NOT MATCHED THEN INSERT ROW
    """
    client.query(
        merge_sql,
        location=market_data.bigquery_location(),
    ).result()
    return len(normalized)


def latest_stored_timestamp(client, symbol_id: str) -> datetime | None:
    bigquery = _bigquery_module()
    sql = f"""
        SELECT MAX(time_period_start) AS latest
        FROM `{market_data.fully_qualified_table()}`
        WHERE symbol_id = @symbol_id
    """
    config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("symbol_id", "STRING", symbol_id)
        ]
    )
    row = next(
        iter(
            client.query(
                sql,
                job_config=config,
                location=market_data.bigquery_location(),
            ).result()
        )
    )
    return row["latest"]


def ingest(
    *,
    symbol_id: str = DEFAULT_SYMBOL_ID,
    start: str = DEFAULT_START,
    end: str | None = None,
    resume: bool = True,
    max_rows: int | None = None,
    max_requests: int | None = None,
    client=None,
) -> int:
    # This guard deliberately runs before creating a BigQuery client, reading a
    # secret, or opening an HTTP session. A disabled scheduled job is therefore
    # a true no-op and cannot consume CoinAPI credits accidentally.
    if not automatic_updates_enabled():
        return 0
    bigquery = _bigquery_module()
    client = client or bigquery.Client(
        project=market_data.bigquery_project(),
        location=market_data.bigquery_location(),
    )
    ensure_bigquery_resources(client)
    cursor = _parse_timestamp(start)
    if resume:
        latest = latest_stored_timestamp(client, symbol_id)
        if latest is not None:
            cursor = max(cursor, latest + timedelta(minutes=1))
    stop = _parse_timestamp(end) if end else datetime.now(timezone.utc)
    total = 0
    request_count = 0
    session = requests.Session()

    while cursor < stop:
        if max_rows is not None and total >= max_rows:
            break
        if max_requests is not None and request_count >= max_requests:
            break
        page_limit = PAGE_LIMIT
        if max_rows is not None:
            page_limit = min(PAGE_LIMIT, max_rows - total)
        page = fetch_page(
            symbol_id,
            cursor,
            stop,
            session=session,
            limit=page_limit,
        )
        request_count += 1
        if not page:
            break
        total += _load_page(client, symbol_id, page)
        last = _parse_timestamp(page[-1]["time_period_start"])
        next_cursor = last + timedelta(minutes=1)
        if next_cursor <= cursor:
            raise CoinAPIIngestError(
                "CoinAPI pagination did not advance; ingestion stopped safely."
            )
        cursor = next_cursor
        print(f"Stored through {_iso(last)} ({total:,} rows processed).")
        # CoinAPI can return fewer than ``limit`` rows when a venue has empty
        # minutes, even though later history still exists. Only an actually
        # empty next page proves that the requested range is exhausted.
        time.sleep(0.12)
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol-id", default=DEFAULT_SYMBOL_ID)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--max-rows",
        type=int,
        help="Hard cap on rows processed in this execution.",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        help="Hard cap on billable CoinAPI HTTP requests in this execution.",
    )
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()
    if args.setup_only:
        ensure_bigquery_resources()
        print(f"Ready: {market_data.fully_qualified_table()}")
        return
    if not automatic_updates_enabled():
        print(
            "CoinAPI ingestion paused: "
            f"{AUTO_UPDATE_ENABLED_ENV}=false. No API or BigQuery request was made."
        )
        return
    count = ingest(
        symbol_id=args.symbol_id,
        start=args.start,
        end=args.end,
        resume=not args.no_resume,
        max_rows=args.max_rows,
        max_requests=args.max_requests,
    )
    print(f"CoinAPI ingestion complete: {count:,} rows processed.")


if __name__ == "__main__":
    main()
