# HawkEye

HawkEye is an autonomous AI red-teaming agent that audits REST APIs for three
OWASP API Security risk areas:

1. **API4:2023 Unrestricted Resource Consumption** — rate-limiting thresholds,
   `429` adherence, `Retry-After` correctness under concurrent burst load.
2. **Client-supplied header spoofing** — `X-Forwarded-For`, `X-Real-IP`,
   `Client-IP`, `CF-Connecting-IP`, etc.
3. **Missing/weak HTTP security headers & information leakage** — HSTS, CSP,
   `X-Content-Type-Options`, `X-Frame-Options`, `Server`/`X-Powered-By`
   banners, and similar.

> ⚠️ **Authorized use only.** HawkEye sends real, sometimes concurrent-burst
> HTTP traffic. Only point it at targets you own or are explicitly
> authorized to test.

## Architecture

```
hawkeye/
  tools/
    prober.py     # async httpx-based probing primitives (pure functions)
  core/
    agent.py      # ReAct loop + OpenAI-compatible tool schemas + system prompt
    report.py     # Finding/Severity model + Markdown report compiler
  cli.py           # typer + rich CLI
```

The agent loop in `hawkeye/core/agent.py` is a plain, hand-rolled
Thought → Action → Observation → Final Conclusion loop against any
OpenAI-compatible `/v1/chat/completions` endpoint — no LangChain/CrewAI.
It works against OpenAI's API directly, or a local OpenAI-compatible server
such as Ollama's `/v1` endpoint.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

Against OpenAI:

```bash
export OPENAI_API_KEY=sk-...
hawkeye audit https://api.example.com/v1/users \
  --model gpt-4o-mini \
  --burst-size 60 \
  --concurrency 15 \
  --header "Authorization: Bearer <token>" \
  --output-report hawkeye_report.md
```

Against a local Ollama model:

```bash
hawkeye audit https://api.example.com/v1/users \
  --model llama3.1 \
  --base-url http://localhost:11434/v1 \
  --api-key ollama
```

### Flags

| Flag | Description | Default |
|---|---|---|
| `--burst-size` | Requests suggested for rate-limit burst tests | `50` |
| `--concurrency` | Max concurrent in-flight requests during a burst | `10` |
| `--model` | OpenAI-compatible model name | `gpt-4o-mini` |
| `--base-url` | OpenAI-compatible API base URL (e.g. Ollama's `/v1`) | OpenAI default |
| `--api-key` | LLM backend API key (or `$OPENAI_API_KEY`) | `not-needed` |
| `-H/--header` | Baseline header, `"Name: Value"`, repeatable | none |
| `--max-iterations` | Hard cap on ReAct loop iterations | `20` |
| `-o/--output-report` | Output Markdown report path | `hawkeye_report.md` |

## Output

HawkEye writes a Markdown report with:

- A severity summary table (Critical/High/Medium/Low/Info)
- Each finding with OWASP category, description, evidence, and a
  reproducible `curl` snippet where applicable
- A collapsible full Thought/Action/Observation audit trail

## Tool functions (also usable as a library)

```python
import asyncio
from hawkeye.tools.prober import http_probe, burst_probe, header_fuzz_probe

result = asyncio.run(http_probe("https://api.example.com/health"))
burst = asyncio.run(burst_probe("https://api.example.com/login", count=100, concurrency=20))
fuzz = asyncio.run(header_fuzz_probe("https://api.example.com/me", target_header="X-Forwarded-For"))
```

## Testing note

`hawkeye/tools/prober.py` is dependency-injected around `httpx.AsyncClient`
and returns plain dataclasses, so it can be unit tested with
`httpx.MockTransport` without any network access or LLM calls.
