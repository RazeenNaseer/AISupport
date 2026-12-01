"""Measure end-to-end latency of the authenticated API endpoints.

``ai-support benchmark-api`` only times ``/health``. This script times the endpoints a
user actually waits on: router prediction, RAG search and chat (retrieval plus Ollama
generation). It signs in with a synthetic demo identity, sends sequential requests and
reports p50, p95, max, error rate and throughput for each endpoint.

Usage (from the repository root, with the API running):

    uv run python scripts/benchmark_endpoints.py
    uv run python scripts/benchmark_endpoints.py --router-requests 100 --chat-requests 5

The login code is read from --login-code, then AI_SUPPORT_DEMO_LOGIN_CODE, then .env.
"""

import argparse
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import httpx

from ai_support.deployment.performance import percentile

ROUTER_QUERIES = (
    ("Timetable missing", "My class timetable is not visible for the current term"),
    ("Reset UOWD WiFi password", "How do I reset my UOWD WiFi password"),
    ("Tuition payment", "My tuition payment is not reflected on my student account"),
    ("CV review", "Can I book a career appointment to review my CV"),
    ("Lost property", "I left personal belongings in a classroom and need lost property help"),
)
RAG_QUERIES = (
    ("Where is IT support located and what are its opening hours?", "IT"),
    ("How can I find a missing class timetable?", "Registry"),
    ("When will my tuition payment appear?", "Finance"),
    ("How can I book a CV review?", "Careers"),
    ("Where do students ask about lost property?", "Facilities"),
)
CHAT_QUERIES = (
    "Where is IT support located and what are its opening hours?",
    "How do I reset my UOWD Wi-Fi password?",
    "How can I book a CV review?",
)


def read_login_code(cli_value: str | None) -> str:
    if cli_value:
        return cli_value
    if os.getenv("AI_SUPPORT_DEMO_LOGIN_CODE"):
        return os.environ["AI_SUPPORT_DEMO_LOGIN_CODE"]
    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("AI_SUPPORT_DEMO_LOGIN_CODE="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("Set --login-code or AI_SUPPORT_DEMO_LOGIN_CODE (or create .env).")


def time_requests(count: int, send: Callable[[int], httpx.Response]) -> dict[str, object]:
    latencies: list[float] = []
    errors = 0
    started_all = time.perf_counter()
    for index in range(count):
        started = time.perf_counter()
        try:
            response = send(index)
            if response.status_code >= 400:
                errors += 1
        except httpx.HTTPError:
            errors += 1
        latencies.append((time.perf_counter() - started) * 1000)
    elapsed = time.perf_counter() - started_all
    return {
        "requests": count,
        "errors": errors,
        "error_rate": round(errors / count, 4),
        "throughput_rps": round(count / elapsed, 3),
        "latency_ms": {
            "p50": round(median(latencies), 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "max": round(max(latencies), 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark authenticated API endpoints.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--user-id", default="S100001")
    parser.add_argument("--login-code")
    parser.add_argument("--router-requests", type=int, default=50)
    parser.add_argument("--rag-requests", type=int, default=50)
    parser.add_argument("--chat-requests", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--output", type=Path, default=Path("docs/performance-endpoints.json"))
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url, timeout=args.timeout)
    login = client.post(
        "/v1/auth/login",
        json={"user_id": args.user_id, "login_code": read_login_code(args.login_code)},
    )
    login.raise_for_status()
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    def router(index: int) -> httpx.Response:
        subject, description = ROUTER_QUERIES[index % len(ROUTER_QUERIES)]
        return client.post(
            "/v1/router/student/predict",
            headers=headers,
            json={"ticket_subject": subject, "ticket_description": description},
        )

    def rag(index: int) -> httpx.Response:
        query, department = RAG_QUERIES[index % len(RAG_QUERIES)]
        return client.post(
            "/v1/rag/student/search",
            headers=headers,
            json={"query": query, "department": department},
        )

    def chat(index: int) -> httpx.Response:
        message = CHAT_QUERIES[index % len(CHAT_QUERIES)]
        return client.post("/v1/chat", headers=headers, json={"message": message})

    print("Warming up chat (first Ollama call loads the model)...")
    chat(0)
    results = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "ollama_model": os.getenv("AI_SUPPORT_OLLAMA_MODEL", "see .env"),
        "router_predict": time_requests(args.router_requests, router),
        "rag_search": time_requests(args.rag_requests, rag),
        "chat": time_requests(args.chat_requests, chat),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
