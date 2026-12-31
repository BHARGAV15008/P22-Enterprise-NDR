"""
Enterprise NDR CLI Commands (`python main.py ndr ...`).

Provides status, module toggling in `configs/enterpriseConfig.yaml`,
offline CSV/flow analysis, and NDR API server startup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import sys

import pandas as pd
import typer
import yaml
from rich.console import Console
from rich.table import Table

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.analytics.ndrEngine import EnterpriseNDREngine
from encryptedTrafficIDS.response.responseService import ResponseAdapterRegistry
from encryptedTrafficIDS.utils.configLoader import ConfigLoader

console = Console()
ndrApp = typer.Typer(name="ndr", help="Enterprise NDR (ETA, UEBA, Correlation, SOAR)")

TOGGLEABLE_MODULES = {
    "kafka": ("ingestion", "kafka", "enabled"),
    "ipfix": ("ingestion", "ipfix", "enabled"),
    "tls": ("tlsFingerprinting", "enabled"),
    "entity": ("entityProfiler", "enabled"),
    "behavioral": ("behavioralBaseline", "enabled"),
    "correlation": ("threatCorrelation", "enabled"),
    "response": ("response", "enabled"),
    "siem": ("integrations", "siem", "enabled"),
    "threat_intel": ("integrations", "threatIntel", "enabled"),
    "frontend": ("frontend", "enabled"),
}


@ndrApp.command("status")
def ndr_status() -> None:
    """Show Enterprise NDR configuration and registered response adapters."""
    cfg = ConfigLoader().loadConfig("enterpriseConfig")
    table = Table(title="P22 Enterprise NDR Module Status")
    table.add_column("Module", style="cyan")
    table.add_column("Enabled", style="green")

    for name, path in TOGGLEABLE_MODULES.items():
        node = cfg
        for key in path:
            node = node.get(key, {}) if isinstance(node, dict) else False
        enabled = bool(node)
        table.add_row(name, "YES" if enabled else "NO")

    console.print(table)
    console.print(f"[bold]Response Adapters:[/bold] {', '.join(ResponseAdapterRegistry.list_available())}")


@ndrApp.command("toggle")
def ndr_toggle(
    module: str = typer.Argument(..., help=f"Module name: {', '.join(sorted(TOGGLEABLE_MODULES))}"),
    enable: bool = typer.Option(True, "--enable/--disable", help="Enable or disable the module"),
) -> None:
    """Enable or disable an Enterprise NDR module in configs/enterpriseConfig.yaml."""
    if module not in TOGGLEABLE_MODULES:
        console.print(f"[red]Unknown module '{module}'. Choose from: {', '.join(sorted(TOGGLEABLE_MODULES))}[/red]")
        raise typer.Exit(code=1)

    cfg_path = PKG_ROOT / "configs" / "enterpriseConfig.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    keys = TOGGLEABLE_MODULES[module]
    cursor = cfg
    for k in keys[:-1]:
        cursor = cursor.setdefault(k, {})
    cursor[keys[-1]] = enable

    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    state = "enabled" if enable else "disabled"
    console.print(f"[green]Module '{module}' {state} in enterpriseConfig.yaml[/green]")


@ndrApp.command("analyze")
def ndr_analyze(
    csv_path: str = typer.Argument(..., help="Path to CSV flow dataset"),
    limit: int = typer.Option(50, "--limit", "-n", help="Number of rows to analyze"),
) -> None:
    """Run EnterpriseNDREngine over a CSV file and print incidents."""
    path = Path(csv_path)
    if not path.exists():
        console.print(f"[red]File not found: {path}[/red]")
        raise typer.Exit(code=1)

    df = pd.read_csv(path, nrows=limit)
    engine = EnterpriseNDREngine()
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    for idx, row in df.iterrows():
        engine.analyze_flow({
            "flow_id": f"cli_{idx}",
            "src_ip": str(row.get("src_ip", f"10.0.1.{(idx % 10) + 10}")),
            "dst_ip": str(row.get("dst_ip", f"10.0.2.{(idx % 5) + 20}")),
            "dst_port": int(row.get("dst_port", 443 if idx % 2 == 0 else 445)),
            "protocol": str(row.get("protocol", "TCP")),
            "total_bytes": int(abs(float(row.get("total_bytes", row.get(num_cols[0], 1024) if num_cols else 1024)))),
        })

    ov = engine.get_executive_overview()
    console.print(f"[bold cyan]Analyzed {ov['total_flows']} flows[/bold cyan] | Assets: {ov['discovered_assets']} | Active Incidents: {ov['active_incidents']}")
    for inc in engine.correlator.list_incidents()[:10]:
        console.print(f"  • [yellow]{inc['host_ip']}[/yellow] Threat={inc['threat_score']}/100 ({inc['severity']}) MITRE={[m['technique_id'] for m in inc['mitre_techniques']]}")


@ndrApp.command("serve")
def ndr_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8080, "--port", help="Bind port"),
) -> None:
    """Start the Enterprise NDR HTTP API server."""
    from api.ndr_server import run_server

    run_server(host=host, port=port)
