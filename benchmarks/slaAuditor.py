"""
Automated Enterprise SLA Compliance Auditor (Markdown & HTML Scorecards).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.enterpriseLoadGenerator import BenchmarkResult


@dataclass
class SLAScorecard:
    passed: bool
    checks: List[Dict[str, Any]]
    markdown_report: str
    html_report: str


class SLAAuditor:
    """Evaluates benchmark results against P22 Enterprise SLA targets."""

    def audit(
        self,
        result: BenchmarkResult,
        min_throughput_fps: float = 1000.0,
        max_p99_ms: float = 100.0,
        max_drop_pct: float = 0.01,
        min_dr_pct: float = 95.0,
        max_far_pct: float = 2.0,
    ) -> SLAScorecard:
        checks = [
            {"metric": "Throughput (flows/sec)", "actual": round(result.throughput_flows_per_sec, 1), "target": f">= {min_throughput_fps}", "passed": result.throughput_flows_per_sec >= min_throughput_fps},
            {"metric": "P99 Inference Latency (ms)", "actual": round(result.p99_latency_ms, 3), "target": f"< {max_p99_ms}", "passed": result.p99_latency_ms < max_p99_ms},
            {"metric": "Packet Drop Rate (%)", "actual": round(result.packet_drop_rate_pct, 5), "target": f"< {max_drop_pct}%", "passed": result.packet_drop_rate_pct < max_drop_pct},
            {"metric": "Detection Rate (%)", "actual": round(result.detection_rate_pct, 2), "target": f">= {min_dr_pct}%", "passed": result.detection_rate_pct >= min_dr_pct},
            {"metric": "False Alarm Rate (%)", "actual": round(result.false_alarm_rate_pct, 2), "target": f"<= {max_far_pct}%", "passed": result.false_alarm_rate_pct <= max_far_pct},
        ]
        all_ok = all(c["passed"] for c in checks)

        md_lines = [
            f"# P22 Enterprise NDR SLA Scorecard ({'PASS' if all_ok else 'FAIL'})",
            "",
            f"- Scale: `{result.scale}` | Total Flows: `{result.total_flows}` | Duration: `{result.duration_sec:.3f}s`",
            "",
            "| SLA Metric | Actual | Target | Status |",
            "|---|---:|---:|:---:|",
        ]
        for c in checks:
            md_lines.append(f"| {c['metric']} | {c['actual']} | {c['target']} | {'PASS' if c['passed'] else 'FAIL'} |")
        md = "\n".join(md_lines) + "\n"

        rows_html = "".join(
            f"<tr><td>{c['metric']}</td><td>{c['actual']}</td><td>{c['target']}</td><td>{'PASS' if c['passed'] else 'FAIL'}</td></tr>"
            for c in checks
        )
        html = (
            "<!doctype html><html><body style='font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:24px'>"
            f"<h1>P22 Enterprise NDR SLA Scorecard ({'PASS' if all_ok else 'FAIL'})</h1>"
            f"<table border='1' cellpadding='8' cellspacing='0'><tr><th>Metric</th><th>Actual</th><th>Target</th><th>Status</th></tr>{rows_html}</table>"
            "</body></html>"
        )
        return SLAScorecard(passed=all_ok, checks=checks, markdown_report=md, html_report=html)

    @staticmethod
    def save_reports(scorecard: SLAScorecard, output_dir: Path) -> Dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / "sla_scorecard.md"
        html_path = output_dir / "sla_scorecard.html"
        md_path.write_text(scorecard.markdown_report)
        html_path.write_text(scorecard.html_report)
        return {"markdown": md_path, "html": html_path}
