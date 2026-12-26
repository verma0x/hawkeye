"""
hawkeye/cli.py
================

Command-line entry point for HawkEye, built with `typer` (commands) and
`rich` (live-updating terminal feedback: colored audit log, spinner while
the LLM "thinks", and a final severity-summary table).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from hawkeye.core.agent import AgentConfig, HawkEyeAgent
from hawkeye.core.report import Severity

app = typer.Typer(
    name="hawkeye",
    help="HawkEye — autonomous AI security agent for REST API auditing.",
    add_completion=False,
)
console = Console()

# Color per progress "kind", used by the rich-backed progress callback.
_KIND_STYLE = {
    "iteration": "bold blue",
    "thought": "italic cyan",
    "action": "bold yellow",
    "observation": "green",
    "finding": "bold magenta",
    "error": "bold red",
}


def _make_progress_printer():
    """Return a callback compatible with HawkEyeAgent's on_progress hook."""

    def _printer(kind: str, message: str) -> None:
        style = _KIND_STYLE.get(kind, "white")
        label = kind.upper()
        # Keep long observation payloads readable in a terminal.
        display_message = message if len(message) <= 600 else message[:600] + " … [truncated]"
        console.print(f"[{style}][{label}][/{style}] {display_message}")

    return _printer


def _parse_headers(header_pairs: list[str]) -> dict[str, str]:
    """Parse repeated `--header 'Name: Value'` CLI options into a dict."""
    headers: dict[str, str] = {}
    for pair in header_pairs:
        if ":" not in pair:
            console.print(f"[bold red]Ignoring malformed --header value: {pair!r}[/bold red]")
            continue
        name, _, value = pair.partition(":")
        headers[name.strip()] = value.strip()
    return headers


def _print_summary_table(markdown_report: str) -> None:
    """Best-effort severity count table parsed straight back out of findings.

    We re-derive counts from the report's own severity summary section
    rather than re-parsing findings, keeping the CLI decoupled from the
    report's internal model.
    """
    table = Table(title="HawkEye Severity Summary")
    table.add_column("Severity", style="bold")
    table.add_column("Count", justify="right")
    for severity in Severity:
        marker = f"| {severity.value} |"
        count = "0"
        for line in markdown_report.splitlines():
            if line.startswith(marker):
                parts = [p.strip() for p in line.strip("|").split("|")]
                if len(parts) == 2:
                    count = parts[1]
                break
        table.add_row(severity.value, count)
    console.print(table)


@app.command()
def audit(
    target_url: str = typer.Argument(..., help="Base URL or specific endpoint to audit."),
    burst_size: int = typer.Option(
        50, "--burst-size", help="Number of requests HawkEye will suggest for rate-limit bursts."
    ),
    concurrency: int = typer.Option(
        10, "--concurrency", help="Max concurrent in-flight requests during bursts."
    ),
    model: str = typer.Option(
        "gpt-4o-mini",
        "--model",
        help="OpenAI-compatible model name (e.g. gpt-4o-mini, llama3.1 for Ollama).",
    ),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        help="OpenAI-compatible API base URL, e.g. http://localhost:11434/v1 for Ollama.",
    ),
    api_key: str = typer.Option(
        "not-needed",
        "--api-key",
        envvar="OPENAI_API_KEY",
        help="API key for the LLM backend (reads $OPENAI_API_KEY by default).",
    ),
    header: list[str] = typer.Option(
        [],
        "--header",
        "-H",
        help="Baseline header to send on every request, format 'Name: Value'. Repeatable.",
    ),
    max_iterations: int = typer.Option(
        20, "--max-iterations", help="Hard cap on ReAct loop iterations."
    ),
    output_report: Path = typer.Option(
        Path("hawkeye_report.md"),
        "--output-report",
        "-o",
        help="Path to write the Markdown audit report.",
    ),
) -> None:
    """
    Run an autonomous HawkEye audit against TARGET_URL, covering
    OWASP API4:2023 rate-limiting, client-IP header spoofing, and missing/
    weak security headers.
    """
    console.print(
        Panel.fit(
            f"[bold]HawkEye[/bold] — auditing [cyan]{target_url}[/cyan]\n"
            f"model=[yellow]{model}[/yellow]  burst_size={burst_size}  "
            f"concurrency={concurrency}  max_iterations={max_iterations}",
            title="🦅 HawkEye Audit",
        )
    )

    config = AgentConfig(
        target_url=target_url,
        model=model,
        base_url=base_url,
        api_key=api_key,
        burst_size=burst_size,
        burst_concurrency=concurrency,
        max_iterations=max_iterations,
        extra_headers=_parse_headers(header),
    )

    agent = HawkEyeAgent(config, on_progress=_make_progress_printer())

    try:
        markdown_report = asyncio.run(agent.run())
    except KeyboardInterrupt:
        console.print("[bold red]Audit interrupted by user.[/bold red]")
        raise typer.Exit(code=130)
    except Exception as exc:  # noqa: BLE001 - top-level CLI safety net
        console.print(f"[bold red]HawkEye audit failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_report.write_text(markdown_report, encoding="utf-8")
    console.print(f"\n[bold green]Report written to:[/bold green] {output_report}")
    _print_summary_table(markdown_report)


@app.command()
def version() -> None:
    """Print the installed HawkEye version."""
    from hawkeye import __version__

    console.print(f"HawkEye v{__version__}")


def main() -> None:
    """Console-script entry point (see pyproject.toml / setup.cfg)."""
    app()


if __name__ == "__main__":
    main()
