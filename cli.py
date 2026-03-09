#!/usr/bin/env python3
"""
LLM Fingerprint Framework CLI.

Usage examples:

    # Single method (LLMmap), using defaults
    python cli.py \\
        --api-base-url "https://api.openai.com/v1" \\
        --api-key "sk-xxx" \\
        --model-name "openai/gpt-5.4" \\
        --method "adapters/llmmap.py"

    # Pass method-specific args (e.g. device, max_tokens)
    python cli.py \\
        --api-base-url "..." --api-key "..." --model-name "..." \\
        --method "adapters/llmmap.py" \\
        --method-arg device=cuda --method-arg max_tokens=8192

    # Multiple methods
    python cli.py \\
        --api-base-url "..." --api-key "..." --model-name "..." \\
        --method "adapters/llmmap.py" \\
        --method "adapters/some_other_method.py"
"""

import asyncio
import importlib.util
import sys
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from llm_api_verifier import (
    BaseMethod,
    FingerprintOrchestrator,
    UnifiedLLMClient,
    WeightedAverageFusion,
    load_adapter,
)

app = typer.Typer(
    name="llm-fingerprint",
    help="Black-box LLM Fingerprinting Framework — plugin-based architecture.",
    add_completion=False,
)
console = Console()


@app.command()
def detect(
    model_name: str = typer.Option(
        ...,
        "--model-name",
        "-m",
        help="Target model identifier (e.g., openai/gpt-5.4).",
        envvar="TARGET_MODEL",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="API key for the target provider.",
        envvar="OPENAI_API_KEY",
    ),
    api_base_url: Optional[str] = typer.Option(
        None,
        "--api-base-url",
        "-b",
        help="Base URL for an OpenAI-compatible endpoint.",
        envvar="OPENAI_BASE_URL",
    ),
    methods: List[str] = typer.Option(
        ...,
        "--method",
        help="Path to an adapter.py file. Can be specified multiple times.",
    ),
    method_args: Optional[List[str]] = typer.Option(
        None,
        "--method-arg",
        help="Key=value pairs passed to all adapters' create_method(). Repeatable. E.g. --method-arg device=cuda --method-arg max_tokens=4096",
    ),
    cache_path: str = typer.Option(
        "./cache/fingerprint_cache.db",
        "--cache-path",
        help="Path to the SQLite response cache.",
    ),
):
    """Run fingerprint detection on a black-box LLM API."""

    console.print(
        f"[bold cyan]LLM Fingerprint[/bold cyan] detecting: "
        f"[bold yellow]{model_name}[/bold yellow]"
    )

    # Parse method-arg key=value pairs into a dict
    adapter_kwargs: dict = {}
    for arg in method_args or []:
        if "=" not in arg:
            console.print(f"[bold red]Error:[/] --method-arg must be key=value, got: '{arg}'")
            raise typer.Exit(code=1)
        k, v = arg.split("=", 1)
        # Auto-convert numeric values
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        adapter_kwargs[k] = v

    # Load adapters
    loaded_methods: List[BaseMethod] = []
    for adapter_path in methods:
        try:
            console.print(f"  Loading adapter: [cyan]{adapter_path}[/cyan]")
            method = load_adapter(adapter_path, **adapter_kwargs)
            loaded_methods.append(method)
            console.print(f"    -> method: [green]{method.name}[/green]")
        except Exception as e:
            console.print(f"  [bold red]Failed to load {adapter_path}:[/] {e}")
            raise typer.Exit(code=1)

    if not loaded_methods:
        console.print("[bold red]Error:[/] No methods loaded.")
        raise typer.Exit(code=1)

    async def _run_pipeline():
        client = UnifiedLLMClient(
            model=model_name,
            api_key=api_key,
            base_url=api_base_url,
            cache_path=cache_path,
        )

        fusion_strategy = WeightedAverageFusion()
        orchestrator = FingerprintOrchestrator(
            client=client,
            fusion=fusion_strategy,
        )

        for m in loaded_methods:
            orchestrator.register_method(m)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            progress.add_task(
                description="[cyan]Running fingerprint detection...",
                total=None,
            )
            result = await orchestrator.run()

        await client.close()
        return result

    try:
        result = asyncio.run(_run_pipeline())
        console.print()
        console.print(Panel.fit(result.summary(), title="[bold green]Detection Result[/bold green]"))
    except Exception as e:
        console.print(f"\n[bold red]Pipeline failed:[/] {e}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
