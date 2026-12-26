"""
HawkEye — Autonomous AI security & red-teaming agent for REST API auditing.

HawkEye focuses on three OWASP API Security Top-10-adjacent risk areas:

    * API4:2023 Unrestricted Resource Consumption (rate limiting / 429 adherence)
    * Client-supplied header spoofing (X-Forwarded-For, X-Real-IP, Client-IP, ...)
    * Missing/weak HTTP security headers and information disclosure

This package intentionally has zero dependency on agent-orchestration
frameworks (LangChain, CrewAI, etc.). The ReAct loop is implemented directly
in `hawkeye.core.agent` against any OpenAI-compatible `/v1/chat/completions`
endpoint (OpenAI, Ollama, vLLM, LM Studio, ...).
"""

__version__ = "1.0.0"
