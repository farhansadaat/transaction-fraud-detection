"""Measure API latency against a running server using real test-period transactions.

Usage (server must be running, e.g. `make serve` or `docker compose up`):
    python -m fraud.api.benchmark --url http://127.0.0.1:8000 --n 1000

Sends ``n`` sequential single-transaction requests and ``n // 50`` batches of 50, then
writes p50/p95/p99 latencies to ``reports/latency.json``. Client-side latency includes
HTTP + JSON overhead; the server-side number is the ``X-Process-Time-Ms`` header.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from typing import Any

import httpx
import numpy as np

from fraud.config import load_config
from fraud.data.load import load_transactions
from fraud.features.schema import ID_COL, RAW_INPUT_COLS, TIME_COL


def _payloads(n: int) -> list[dict[str, Any]]:
    """The ``n`` most recent transactions (test period) as API request bodies."""
    cfg = load_config()
    df = load_transactions(cfg.paths.processed_dir, [ID_COL, *RAW_INPUT_COLS])
    rows = df.sort_values(TIME_COL).tail(n)
    # JSON round-trip turns NaN into null and numpy scalars into plain numbers.
    records: list[dict[str, Any]] = json.loads(rows.to_json(orient="records"))
    return records


def _summary(ms: list[float]) -> dict[str, float]:
    a = np.asarray(ms)
    return {
        "n": float(a.size),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
    }


def run(url: str, n: int, batch_size: int = 50) -> dict[str, Any]:
    """Run the benchmark and return the latency summary."""
    payloads = _payloads(n)
    client_ms: list[float] = []
    server_ms: list[float] = []
    with httpx.Client(base_url=url, timeout=30) as client:
        client.get("/health").raise_for_status()
        for body in payloads[:20]:  # warm-up, not measured
            client.post("/predict", json=body)
        for body in payloads:
            t0 = time.perf_counter()
            r = client.post("/predict", json=body)
            client_ms.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            server_ms.append(float(r.headers["X-Process-Time-Ms"]))
        batch_ms: list[float] = []
        for i in range(0, len(payloads) - batch_size + 1, batch_size):
            t0 = time.perf_counter()
            r = client.post("/predict/batch", json={"transactions": payloads[i : i + batch_size]})
            batch_ms.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
    return {
        "url": url,
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "single_client": _summary(client_ms),
        "single_server": _summary(server_ms),
        f"batch_{batch_size}_client": _summary(batch_ms),
        "batch_size": batch_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.url, args.n)
    out = load_config().paths.reports_dir / "latency.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
