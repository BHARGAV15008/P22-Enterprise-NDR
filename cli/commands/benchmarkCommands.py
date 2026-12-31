"""
Benchmark CLI Commands (`python main.py benchmark run --scale enterprise`).
"""

from __future__ import annotations

from pathlib import Path
import sys

import typer
from rich.console import Console
from rich.table import Table

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from benchmarks.enterpriseLoadGenerator import EnterpriseLoadGenerator
from benchmarks.slaAuditor import SLAAuditor

console = Console()
benchmarkApp = typer.Typer(name="benchmark", help="Enterprise-Scale Traffic & SLA Benchmarking")


@benchmarkApp.command("run")
def run_benchmark(
    scale: str = typer.Option("enterprise", "--scale", help="Benchmark scale: quick | enterprise | carrier"),
    flows: int = typer.Option(5000, "--flows", "-n", help="Number of synthetic flows to simulate"),
    output_dir: str = typer.Option("outputs/benchmarks", "--output", "-o", help="Scorecard output directory"),
) -> None:
    """Run synthetic multi-VLAN attack & load benchmark and generate SLA scorecard."""
    count = 1000 if scale == "quick" else (25000 if scale == "carrier" else flows)
    gen = EnterpriseLoadGenerator()
    res = gen.run_sync(num_flows=count, scale=scale)
    auditor = SLAAuditor()
    scorecard = auditor.audit(res)
    paths = auditor.save_reports(scorecard, PKG_ROOT / output_dir)

    table = Table(title=f"P22 Enterprise SLA Scorecard ({'PASS' if scorecard.passed else 'FAIL'})")
    table.add_column("Metric", style="cyan")
    table.add_column("Actual", justify="right")
    table.add_column("Target", justify="right")
    table.add_column("Status", style="green")
    for c in scorecard.checks:
        table.add_row(c["metric"], str(c["actual"]), c["target"], "PASS" if c["passed"] else "[red]FAIL[/red]")
    console.print(table)
    console.print(f"[bold]Saved reports:[/bold] {paths['markdown']} | {paths['html']}")
