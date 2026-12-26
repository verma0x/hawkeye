"""
hawkeye/core/agent.py
======================

The HawkEye agent: a hand-rolled ReAct (Thought -> Action -> Observation)
loop driven by native OpenAI-compatible function/tool calling. No
orchestration framework is used — this is a plain loop over the
`/v1/chat/completions` API so behavior stays transparent and dependency
overhead stays near zero. It targets both OpenAI's API and any
OpenAI-compatible endpoint (Ollama's `/v1`, vLLM, LM Studio, ...).

Flow per iteration:
    1. Send the running message history to the model with the tool schemas.
    2. If the model returns tool calls -> execute each against the real
       `hawkeye.tools.prober` functions, append the observations as
       `tool` messages, and loop.
    3. If the model returns a `record_finding` call -> append it to the
       report and loop (findings are themselves modeled as a tool so the
       LLM must structure them rather than free-texting severity).
    4. If the model returns a `finish_audit` call, or plain text with no
       tool calls, the loop ends and the Markdown report is rendered.

A hard `max_iterations` ceiling guarantees termination even if the model
never calls `finish_audit`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from openai import APIError, OpenAI

from hawkeye.core.report import (
    Finding,
    ReportBuilder,
    Severity,
    burst_result_evidence,
    header_fuzz_evidence,
    probe_result_evidence,
)
from hawkeye.tools.prober import (
    analyze_security_headers,
    burst_probe,
    header_fuzz_probe,
    http_probe,
)

logger = logging.getLogger("hawkeye.agent")


# --------------------------------------------------------------------------- #
# System prompt
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """\
You are HawkEye, an autonomous offensive security auditor specializing in \
REST API penetration testing under the OWASP API Security Top 10 framework. \
You operate ONLY against targets the operator has explicitly authorized for \
testing in this session; you never suggest or infer authorization for any \
other target.

MISSION
Audit the given target API for exactly three risk classes:
  1. API4:2023 Unrestricted Resource Consumption — verify the API enforces \
rate limits: does it return HTTP 429 under burst load, and does it send a \
correct, present `Retry-After` header on every 429? An API that returns 2xx \
indefinitely under a burst, or returns 429 without `Retry-After`, is a finding.
  2. Client-supplied header spoofing — test whether headers like \
X-Forwarded-For, X-Real-IP, Client-IP, CF-Connecting-IP, etc. are trusted by \
the server for access control, rate-limit bucketing, or routing. A server \
that changes behavior (status code, body content) based on a client-supplied \
IP header is a finding, especially if it appears to bypass a rate limit or \
allow-list.
  3. Missing/weak HTTP security headers and information leakage — check for \
absent hardening headers (HSTS, CSP, X-Content-Type-Options, X-Frame-Options, \
Referrer-Policy, Permissions-Policy, Cache-Control on sensitive endpoints) and \
for headers that leak implementation details (Server, X-Powered-By, \
X-AspNet-Version, etc.).

METHODOLOGY (strict)
  - Work iteratively: form a hypothesis (Thought), pick exactly one tool call \
that tests it (Action), read the result (Observation), then decide the next \
step. Do not call multiple exploratory tools "just in case" — every action \
must map to one of the three risk classes above.
  - Always start with a single `http_probe` baseline request before running \
`burst_probe` or `header_fuzz_probe`, so you have a known-good comparison point.
  - When you have enough evidence to say something is a genuine issue, call \
`record_finding` with an honest severity. Do not record a finding you cannot \
back with evidence from a tool observation you actually received.
  - Severity guidance:
      * Critical: trivially exploitable resource-exhaustion (no rate limiting \
at all on an expensive/auth endpoint) or header spoofing that bypasses \
access control entirely.
      * High: rate limiting present but weak/bypassable, or spoofing that \
measurably changes access-control-relevant behavior.
      * Medium: missing Retry-After, missing HSTS/CSP on an API serving \
sensitive data, inconsistent enforcement.
      * Low: missing hardening headers with limited practical exploitability \
for a pure JSON API (e.g. X-Frame-Options on a non-browser endpoint).
      * Info: information disclosure (Server/X-Powered-By banners) with no \
direct exploit path.
  - Do not speculate about vulnerabilities you have not actually tested. If a \
tool call errors or times out, report that as an observation and adapt \
(e.g. reduce burst size) rather than inventing a result.
  - When you have covered all three risk classes (or exhausted a reasonable \
number of probes), call `finish_audit` with a concise executive summary. Do \
not call more than a small number of tools per risk class — this is a \
focused audit, not exhaustive fuzzing.
  - Never attempt destructive actions (DELETE/PUT with real side effects, \
credential brute-forcing, payload injection outside the three risk classes). \
Stay strictly within rate-limiting, header-spoofing, and security-header scope.

You will be given the target base URL and, optionally, a specific endpoint \
path and baseline headers (e.g. an auth token) to use for every request. Use \
tools to gather evidence; do not fabricate status codes, headers, or latency \
numbers.
"""


# --------------------------------------------------------------------------- #
# OpenAI-style tool schemas
# --------------------------------------------------------------------------- #

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "http_probe",
            "description": (
                "Send a single HTTP request and return its status code, "
                "latency in milliseconds, response headers, and a truncated "
                "body preview. Use this first, as a baseline, before burst "
                "or header-fuzzing probes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute target URL."},
                    "method": {
                        "type": "string",
                        "description": "HTTP method.",
                        "default": "GET",
                    },
                    "headers": {
                        "type": "object",
                        "description": "Extra request headers as key/value pairs.",
                        "additionalProperties": {"type": "string"},
                    },
                    "payload": {
                        "type": "object",
                        "description": "Optional JSON request body.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "burst_probe",
            "description": (
                "Fire a concurrent burst of requests at one endpoint to test "
                "OWASP API4:2023 rate-limiting enforcement. Returns the "
                "2xx/429/error distribution, latency stats, and whether "
                "Retry-After was present on every 429 response."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target endpoint."},
                    "count": {
                        "type": "integer",
                        "description": "Total number of requests to send.",
                        "default": 50,
                    },
                    "concurrency": {
                        "type": "integer",
                        "description": "Max requests in flight simultaneously.",
                        "default": 10,
                    },
                    "method": {"type": "string", "default": "GET"},
                    "headers": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "header_fuzz_probe",
            "description": (
                "Test whether a client-IP-style header (e.g. X-Forwarded-For, "
                "X-Real-IP, Client-IP) is trusted by the server by sending a "
                "baseline request plus several spoofed-value variants, and "
                "diffing status codes and body reflection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target endpoint."},
                    "target_header": {
                        "type": "string",
                        "description": (
                            "Header to fuzz, e.g. 'X-Forwarded-For', "
                            "'X-Real-IP', 'Client-IP', 'CF-Connecting-IP'."
                        ),
                    },
                    "base_headers": {
                        "type": "object",
                        "description": "Headers sent on every request (e.g. auth).",
                        "additionalProperties": {"type": "string"},
                    },
                    "spoof_values": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional custom list of spoofed IP values to try.",
                    },
                },
                "required": ["url", "target_header"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_security_headers",
            "description": (
                "Given response headers already observed from a prior "
                "http_probe/burst_probe call, evaluate which recommended "
                "security headers are missing and which headers leak "
                "implementation/version information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "response_headers": {
                        "type": "object",
                        "description": "Response headers dict from a prior probe.",
                        "additionalProperties": {"type": "string"},
                    }
                },
                "required": ["response_headers"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_finding",
            "description": (
                "Record one structured audit finding, backed by evidence you "
                "already gathered via another tool call. Call this whenever "
                "you confirm a genuine issue in one of the three risk classes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": [s.value for s in Severity],
                    },
                    "owasp_category": {
                        "type": "string",
                        "description": (
                            "e.g. 'API4:2023 Unrestricted Resource Consumption', "
                            "'Header Spoofing / Broken Access Control', "
                            "'Security Misconfiguration / Information Disclosure'."
                        ),
                    },
                    "description": {"type": "string"},
                    "evidence": {
                        "type": "string",
                        "description": "Concrete evidence: status codes, header values, counts.",
                    },
                    "recommendation": {"type": "string"},
                },
                "required": [
                    "title",
                    "severity",
                    "owasp_category",
                    "description",
                    "evidence",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_audit",
            "description": (
                "Conclude the audit once all three risk classes have been "
                "investigated. Provide a concise executive summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "executive_summary": {
                        "type": "string",
                        "description": "2-5 sentence high-level summary of the audit outcome.",
                    }
                },
                "required": ["executive_summary"],
            },
        },
    },
]


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


@dataclass
class AgentConfig:
    """Runtime configuration for one HawkEye audit run."""

    target_url: str
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None  # e.g. "http://localhost:11434/v1" for Ollama
    api_key: str = "not-needed"  # local backends often ignore this
    burst_size: int = 50
    burst_concurrency: int = 10
    max_iterations: int = 20
    extra_headers: Optional[dict[str, str]] = None
    temperature: float = 0.2


# Type alias for the optional callback used to stream progress to a UI (CLI).
ProgressCallback = Callable[[str, str], None]  # (kind, message) -> None


class HawkEyeAgent:
    """
    Drives the Thought -> Action -> Observation -> Final Conclusion loop for
    one target, dispatching tool calls to `hawkeye.tools.prober` and
    accumulating findings into a `ReportBuilder`.
    """

    #: Maps tool-schema names to the callables that implement them.
    _SYNC_TOOLS: dict[str, Callable[..., Any]] = {
        "analyze_security_headers": analyze_security_headers,
    }
    _ASYNC_TOOLS: dict[str, Callable[..., Any]] = {
        "http_probe": http_probe,
        "burst_probe": burst_probe,
        "header_fuzz_probe": header_fuzz_probe,
    }

    def __init__(self, config: AgentConfig, on_progress: Optional[ProgressCallback] = None):
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        self.report = ReportBuilder(target_url=config.target_url, model=config.model)
        self._on_progress = on_progress or (lambda kind, msg: None)
        self._finished = False
        self._executive_summary = ""

    # ----------------------------- public API ----------------------------- #

    async def run(self) -> str:
        """Execute the full ReAct loop and return the rendered Markdown report."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Target base URL: {self.config.target_url}\n"
                    f"Baseline headers to reuse on every request: "
                    f"{json.dumps(self.config.extra_headers or {})}\n"
                    f"Suggested burst size: {self.config.burst_size}, "
                    f"concurrency: {self.config.burst_concurrency}.\n"
                    "Begin the audit."
                ),
            },
        ]

        for iteration in range(1, self.config.max_iterations + 1):
            self._progress("iteration", f"Iteration {iteration}/{self.config.max_iterations}")
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=self.config.temperature,
                )
            except APIError as exc:
                self._progress("error", f"LLM API error: {exc}")
                self.report.log(f"[ERROR] LLM API call failed: {exc}")
                break
            except Exception as exc:  # noqa: BLE001 - surface any client/network failure
                self._progress("error", f"Unexpected error calling LLM: {exc}")
                self.report.log(f"[ERROR] Unexpected LLM client error: {exc}")
                break

            choice = response.choices[0]
            message = choice.message
            messages.append(message.model_dump(exclude_unset=True))

            if message.content:
                self._progress("thought", message.content)
                self.report.log(f"[THOUGHT] {message.content}")

            tool_calls = message.tool_calls or []
            if not tool_calls:
                # Model concluded without explicitly calling finish_audit.
                self.report.log("[INFO] Model returned no tool calls; ending loop.")
                break

            for call in tool_calls:
                observation = await self._dispatch_tool_call(call.function.name, call.function.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": observation,
                    }
                )

            if self._finished:
                break
        else:
            self.report.log(
                f"[WARN] Reached max_iterations={self.config.max_iterations} without "
                "an explicit finish_audit call."
            )

        if self._executive_summary:
            self.report.log(f"[SUMMARY] {self._executive_summary}")

        return self.report.render_markdown()

    # ---------------------------- tool dispatch ---------------------------- #

    async def _dispatch_tool_call(self, name: str, raw_arguments: str) -> str:
        """Execute one tool call by name and return a JSON string observation."""
        try:
            arguments = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError as exc:
            error_msg = f"Invalid JSON arguments for tool '{name}': {exc}"
            self._progress("error", error_msg)
            self.report.log(f"[ERROR] {error_msg}")
            return json.dumps({"error": error_msg})

        self._progress("action", f"{name}({json.dumps(arguments)})")
        self.report.log(f"[ACTION] {name}({json.dumps(arguments)})")

        try:
            if name == "record_finding":
                result_summary = self._handle_record_finding(arguments)
            elif name == "finish_audit":
                result_summary = self._handle_finish_audit(arguments)
            elif name in self._SYNC_TOOLS:
                result = self._SYNC_TOOLS[name](**arguments)
                result_summary = json.dumps(result, default=str)
            elif name in self._ASYNC_TOOLS:
                result_obj = await self._ASYNC_TOOLS[name](**arguments)
                result_summary = json.dumps(result_obj.to_dict(), default=str)
                self._log_tool_evidence(name, result_obj)
            else:
                result_summary = json.dumps({"error": f"Unknown tool '{name}'"})
        except TypeError as exc:
            # Wrong/missing arguments from the model — surface as an observation
            # rather than crashing the loop, so the model can self-correct.
            error_msg = f"Argument error calling '{name}': {exc}"
            self._progress("error", error_msg)
            self.report.log(f"[ERROR] {error_msg}")
            result_summary = json.dumps({"error": error_msg})
        except Exception as exc:  # noqa: BLE001 - tool failures must not kill the loop
            error_msg = f"Tool '{name}' raised an unexpected error: {exc}"
            self._progress("error", error_msg)
            self.report.log(f"[ERROR] {error_msg}")
            result_summary = json.dumps({"error": error_msg})

        self._progress("observation", result_summary)
        self.report.log(f"[OBSERVATION] {result_summary}")
        return result_summary

    def _log_tool_evidence(self, name: str, result_obj: Any) -> None:
        """Store a human-readable evidence blurb for later cURL/report use."""
        if name == "http_probe":
            self.report.log(probe_result_evidence(result_obj))
        elif name == "burst_probe":
            self.report.log(burst_result_evidence(result_obj))
        elif name == "header_fuzz_probe":
            self.report.log(header_fuzz_evidence(result_obj))

    def _handle_record_finding(self, arguments: dict[str, Any]) -> str:
        try:
            severity = Severity(arguments["severity"])
        except (KeyError, ValueError):
            severity = Severity.INFO
        finding = Finding(
            title=arguments.get("title", "Untitled finding"),
            severity=severity,
            owasp_category=arguments.get("owasp_category", "Uncategorized"),
            description=arguments.get("description", ""),
            evidence=arguments.get("evidence", ""),
            recommendation=arguments.get("recommendation", ""),
        )
        self.report.add_finding(finding)
        self._progress("finding", f"[{finding.severity.value}] {finding.title}")
        return json.dumps({"status": "recorded", "title": finding.title})

    def _handle_finish_audit(self, arguments: dict[str, Any]) -> str:
        self._executive_summary = arguments.get("executive_summary", "")
        self._finished = True
        return json.dumps({"status": "audit_finished"})

    def _progress(self, kind: str, message: str) -> None:
        try:
            self._on_progress(kind, message)
        except Exception:  # noqa: BLE001 - progress callback must never break the audit
            logger.exception("on_progress callback raised")
