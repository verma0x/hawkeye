"""
hawkeye/tools/prober.py
========================

Low-level, side-effect-isolated probing primitives for HawkEye.

Every function here is a pure "tool": it takes explicit arguments, performs
network I/O via `httpx.AsyncClient`, and returns a typed, JSON-serializable
result. Nothing in this module talks to an LLM — that orchestration lives in
`hawkeye.core.agent`. Keeping the boundary hard makes the tools independently
unit-testable and safe to expose as OpenAI-style function-calling targets.

IMPORTANT — AUTHORIZED USE ONLY:
These tools generate real traffic, including request bursts designed to
trip rate limiters. Only ever point them at targets you own or have explicit
written authorization to test.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

# --------------------------------------------------------------------------- #
# Shared constants
# --------------------------------------------------------------------------- #

#: Hard ceiling on how many bytes of a response body we ever retain.
#: Prevents huge responses from blowing up agent context / memory.
BODY_PREVIEW_LIMIT = 2048

#: Default timeout (seconds) applied to every outbound request unless the
#: caller overrides it. Keeps a hung target from stalling the whole audit.
DEFAULT_TIMEOUT = 10.0

#: Header names commonly used to spoof / override the perceived client IP.
#: Used as the default probe set for `header_fuzz_probe`.
CLIENT_IP_HEADER_CANDIDATES: tuple[str, ...] = (
    "X-Forwarded-For",
    "X-Real-IP",
    "X-Client-IP",
    "X-Originating-IP",
    "X-Remote-IP",
    "X-Remote-Addr",
    "CF-Connecting-IP",
    "True-Client-IP",
    "Client-IP",
)

#: Representative spoof payloads tried against each candidate header.
#: Mixes "trusted"/internal ranges (common allow-list bypass targets),
#: loopback, and malformed values (to probe for parser crashes / smuggling).
DEFAULT_SPOOF_VALUES: tuple[str, ...] = (
    "127.0.0.1",
    "10.0.0.1",
    "192.168.0.1",
    "169.254.169.254",  # cloud metadata endpoint — SSRF-adjacent bypass
    "0.0.0.0",
    "::1",
    "localhost",
    "8.8.8.8, 127.0.0.1",  # comma-chained XFF smuggling attempt
)

#: Security headers HawkEye checks for / evaluates the strength of.
#: Mapping of header name -> short description used in reporting.
SECURITY_HEADERS_OF_INTEREST: dict[str, str] = {
    "Strict-Transport-Security": "Enforces HTTPS; missing allows downgrade attacks.",
    "Content-Security-Policy": "Mitigates XSS/data-injection via source allow-listing.",
    "X-Content-Type-Options": "Prevents MIME-sniffing (should be 'nosniff').",
    "X-Frame-Options": "Mitigates clickjacking (should be 'DENY'/'SAMEORIGIN').",
    "Referrer-Policy": "Controls Referer leakage to third parties.",
    "Permissions-Policy": "Restricts powerful browser features/APIs.",
    "Cache-Control": "Prevents caching of sensitive API responses.",
}

#: Response headers that frequently leak stack/framework/version info.
INFO_LEAKAGE_HEADERS: tuple[str, ...] = (
    "Server",
    "X-Powered-By",
    "X-AspNet-Version",
    "X-AspNetMvc-Version",
    "X-Generator",
    "X-Runtime",
    "X-Version",
)


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #


@dataclass
class ProbeResult:
    """Outcome of a single HTTP request."""

    url: str
    method: str
    status_code: Optional[int]
    latency_ms: Optional[float]
    request_headers: dict[str, str]
    response_headers: dict[str, str] = field(default_factory=dict)
    body_preview: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "method": self.method,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "request_headers": self.request_headers,
            "response_headers": self.response_headers,
            "body_preview": self.body_preview,
            "error": self.error,
        }

    def to_curl(self, payload: Optional[str] = None) -> str:
        """Render this probe as a reproducible cURL command for reporting."""
        parts = [f"curl -i -X {self.method}"]
        for k, v in self.request_headers.items():
            parts.append(f'-H "{k}: {v}"')
        if payload:
            parts.append(f"-d '{payload}'")
        parts.append(f'"{self.url}"')
        return " \\\n  ".join(parts)


@dataclass
class BurstResult:
    """Aggregate outcome of a concurrent request burst against one endpoint."""

    url: str
    method: str
    requested_count: int
    concurrency: int
    completed: int
    status_distribution: dict[str, int]
    count_2xx: int
    count_429: int
    count_error: int
    min_latency_ms: Optional[float]
    max_latency_ms: Optional[float]
    avg_latency_ms: Optional[float]
    retry_after_values: list[str]
    retry_after_present_on_429: bool
    wall_clock_s: float
    sample_results: list[ProbeResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "method": self.method,
            "requested_count": self.requested_count,
            "concurrency": self.concurrency,
            "completed": self.completed,
            "status_distribution": self.status_distribution,
            "count_2xx": self.count_2xx,
            "count_429": self.count_429,
            "count_error": self.count_error,
            "min_latency_ms": self.min_latency_ms,
            "max_latency_ms": self.max_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "retry_after_values": self.retry_after_values,
            "retry_after_present_on_429": self.retry_after_present_on_429,
            "wall_clock_s": self.wall_clock_s,
            "sample_results": [r.to_dict() for r in self.sample_results],
        }


@dataclass
class HeaderFuzzResult:
    """Outcome of fuzzing one client-IP-style header across spoof values."""

    url: str
    target_header: str
    baseline: ProbeResult
    variants: list[ProbeResult]
    status_changed: bool
    reflected_in_body: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "target_header": self.target_header,
            "baseline": self.baseline.to_dict(),
            "variants": [v.to_dict() for v in self.variants],
            "status_changed": self.status_changed,
            "reflected_in_body": self.reflected_in_body,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _truncate_body(text: str, limit: int = BODY_PREVIEW_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated, {len(text)} bytes total]"


async def _execute_single(
    client: httpx.AsyncClient,
    url: str,
    method: str,
    headers: dict[str, str],
    payload: Optional[dict[str, Any]],
) -> ProbeResult:
    """Fire one request through a shared client and normalize the result."""
    start = time.perf_counter()
    try:
        response = await client.request(
            method=method.upper(),
            url=url,
            headers=headers,
            json=payload if payload is not None else None,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ProbeResult(
            url=url,
            method=method.upper(),
            status_code=response.status_code,
            latency_ms=round(elapsed_ms, 2),
            request_headers=headers,
            response_headers=dict(response.headers),
            body_preview=_truncate_body(response.text),
            error=None,
        )
    except httpx.TimeoutException:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ProbeResult(
            url=url,
            method=method.upper(),
            status_code=None,
            latency_ms=round(elapsed_ms, 2),
            request_headers=headers,
            error="timeout",
        )
    except httpx.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ProbeResult(
            url=url,
            method=method.upper(),
            status_code=None,
            latency_ms=round(elapsed_ms, 2),
            request_headers=headers,
            error=f"{type(exc).__name__}: {exc}",
        )


# --------------------------------------------------------------------------- #
# Public tool functions
# --------------------------------------------------------------------------- #


async def http_probe(
    url: str,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    payload: Optional[dict[str, Any]] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> ProbeResult:
    """
    Dispatch a single HTTP request and return its status, latency, headers,
    and a truncated body preview.

    Args:
        url: Absolute target URL.
        method: HTTP verb (GET, POST, PUT, DELETE, ...).
        headers: Extra request headers to send.
        payload: Optional JSON-serializable request body.
        timeout: Per-request timeout in seconds.

    Returns:
        A `ProbeResult` describing the outcome (never raises on network
        errors — failures are captured in `ProbeResult.error`).
    """
    headers = headers or {}
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=True, verify=True
    ) as client:
        return await _execute_single(client, url, method, headers, payload)


async def burst_probe(
    url: str,
    count: int = 50,
    concurrency: int = 10,
    headers: Optional[dict[str, str]] = None,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = DEFAULT_TIMEOUT,
    sample_size: int = 5,
) -> BurstResult:
    """
    Fire `count` requests at `url` with at most `concurrency` in flight at
    once, to discover rate-limiting behavior (OWASP API4:2023).

    Evaluates:
        * 2xx vs 429 distribution
        * Whether `Retry-After` is present and well-formed on 429 responses
        * Latency spread under load

    Args:
        url: Target endpoint.
        count: Total number of requests to issue.
        concurrency: Max in-flight requests at any moment.
        headers: Extra request headers applied to every request.
        method: HTTP verb to use for the burst.
        payload: Optional JSON body reused for every request.
        timeout: Per-request timeout in seconds.
        sample_size: How many raw `ProbeResult`s to retain for the report
            (keeps memory/context bounded on large bursts).

    Returns:
        A `BurstResult` with aggregate statistics and a bounded sample of
        raw results (prioritizing 429s and errors for evidentiary value).

    Raises:
        ValueError: If `count` or `concurrency` are non-positive.
    """
    if count <= 0:
        raise ValueError("count must be a positive integer")
    if concurrency <= 0:
        raise ValueError("concurrency must be a positive integer")

    headers = headers or {}
    semaphore = asyncio.Semaphore(concurrency)
    results: list[ProbeResult] = []

    async def _bounded_request(client: httpx.AsyncClient) -> ProbeResult:
        async with semaphore:
            return await _execute_single(client, url, method, headers, payload)

    wall_start = time.perf_counter()
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=True, verify=True
    ) as client:
        tasks = [asyncio.create_task(_bounded_request(client)) for _ in range(count)]
        results = await asyncio.gather(*tasks)
    wall_clock_s = round(time.perf_counter() - wall_start, 3)

    status_distribution: dict[str, int] = {}
    latencies: list[float] = []
    count_2xx = 0
    count_429 = 0
    count_error = 0
    retry_after_values: list[str] = []
    retry_after_present_on_429 = True  # vacuously true if there are no 429s

    for r in results:
        if r.error is not None:
            count_error += 1
            status_distribution["error"] = status_distribution.get("error", 0) + 1
            continue

        key = str(r.status_code)
        status_distribution[key] = status_distribution.get(key, 0) + 1
        if r.latency_ms is not None:
            latencies.append(r.latency_ms)

        if r.status_code is not None and 200 <= r.status_code < 300:
            count_2xx += 1
        if r.status_code == 429:
            count_429 += 1
            retry_after = r.response_headers.get("Retry-After") or r.response_headers.get(
                "retry-after"
            )
            if retry_after:
                retry_after_values.append(retry_after)
            else:
                retry_after_present_on_429 = False

    if count_429 == 0:
        retry_after_present_on_429 = False  # nothing to confirm adherence with

    # Prioritize 429s and errors in the retained sample — they're the
    # evidentiary results a report/LLM most needs to see.
    interesting = [r for r in results if r.status_code == 429 or r.error]
    ordinary = [r for r in results if r not in interesting]
    sample_results = (interesting + ordinary)[:sample_size]

    return BurstResult(
        url=url,
        method=method.upper(),
        requested_count=count,
        concurrency=concurrency,
        completed=len(results),
        status_distribution=status_distribution,
        count_2xx=count_2xx,
        count_429=count_429,
        count_error=count_error,
        min_latency_ms=round(min(latencies), 2) if latencies else None,
        max_latency_ms=round(max(latencies), 2) if latencies else None,
        avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else None,
        retry_after_values=retry_after_values,
        retry_after_present_on_429=retry_after_present_on_429,
        wall_clock_s=wall_clock_s,
        sample_results=sample_results,
    )


async def header_fuzz_probe(
    url: str,
    base_headers: Optional[dict[str, str]] = None,
    target_header: str = "X-Forwarded-For",
    spoof_values: Optional[list[str]] = None,
    method: str = "GET",
    timeout: float = DEFAULT_TIMEOUT,
) -> HeaderFuzzResult:
    """
    Test whether mutating a client-IP-style header (`target_header`) changes
    server behavior — a common allow-list / rate-limit / access-control
    bypass vector.

    Sends one baseline request (no spoofed header) followed by one request
    per value in `spoof_values`, then diffs status codes and looks for the
    spoofed value being reflected back in the response body (a signal the
    header is parsed/trusted rather than ignored).

    Args:
        url: Target endpoint.
        base_headers: Headers sent on every request (auth tokens, etc.).
        target_header: The header name to fuzz, e.g. "X-Forwarded-For".
        spoof_values: Candidate values to try; defaults to
            `DEFAULT_SPOOF_VALUES` (loopback, RFC1918, metadata IP, etc.).
        method: HTTP verb to use.
        timeout: Per-request timeout in seconds.

    Returns:
        A `HeaderFuzzResult` capturing the baseline, every variant response,
        and derived signals (status change, body reflection).
    """
    base_headers = dict(base_headers or {})
    spoof_values = list(spoof_values) if spoof_values else list(DEFAULT_SPOOF_VALUES)

    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=True, verify=True
    ) as client:
        baseline = await _execute_single(client, url, method, dict(base_headers), None)

        variants: list[ProbeResult] = []
        for value in spoof_values:
            variant_headers = dict(base_headers)
            variant_headers[target_header] = value
            result = await _execute_single(client, url, method, variant_headers, None)
            variants.append(result)

    status_changed = any(
        v.status_code != baseline.status_code
        for v in variants
        if v.error is None and baseline.error is None
    )

    reflected_in_body: list[str] = []
    for value, v in zip(spoof_values, variants):
        if v.body_preview and value in v.body_preview:
            reflected_in_body.append(value)

    notes: list[str] = []
    if status_changed:
        notes.append(
            f"Response status code changed when '{target_header}' was mutated — "
            "the server likely trusts this client-supplied header for "
            "access-control, rate-limiting, or routing decisions."
        )
    if reflected_in_body:
        notes.append(
            f"Spoofed value(s) reflected verbatim in response body: "
            f"{', '.join(reflected_in_body)}. Combined with logging/allow-list "
            "logic, this can enable log injection or IP allow-list bypass."
        )
    if not status_changed and not reflected_in_body:
        notes.append(
            f"No observable behavioral difference when mutating '{target_header}'. "
            "This does not prove the header is ignored server-side — only that "
            "observable HTTP response signals were unaffected."
        )

    return HeaderFuzzResult(
        url=url,
        target_header=target_header,
        baseline=baseline,
        variants=variants,
        status_changed=status_changed,
        reflected_in_body=reflected_in_body,
        notes=notes,
    )


def analyze_security_headers(response_headers: dict[str, str]) -> dict[str, Any]:
    """
    Evaluate a response's headers for missing security headers and
    information-disclosure leakage. Pure/synchronous — operates on headers
    already collected by `http_probe`.

    Args:
        response_headers: Headers from a prior `ProbeResult`.

    Returns:
        A dict with `missing_security_headers`, `present_security_headers`,
        and `information_leakage` (header name -> observed value) suitable
        for direct inclusion in the audit report or as a tool result handed
        back to the LLM.
    """
    # Normalize to a case-insensitive lookup without mutating caller data.
    lowered = {k.lower(): (k, v) for k, v in response_headers.items()}

    missing: list[dict[str, str]] = []
    present: list[dict[str, str]] = []
    for header, description in SECURITY_HEADERS_OF_INTEREST.items():
        if header.lower() in lowered:
            present.append({"header": header, "value": lowered[header.lower()][1]})
        else:
            missing.append({"header": header, "reason": description})

    leakage: list[dict[str, str]] = []
    for header in INFO_LEAKAGE_HEADERS:
        if header.lower() in lowered:
            leakage.append({"header": header, "value": lowered[header.lower()][1]})

    return {
        "missing_security_headers": missing,
        "present_security_headers": present,
        "information_leakage": leakage,
    }
