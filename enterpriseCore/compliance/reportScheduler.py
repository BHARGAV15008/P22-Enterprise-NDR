"""
Scheduled & On-Demand Compliance Report Generator (SOC2, ISO27001, PCI-DSS).
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any, Dict, List


class ComplianceReportScheduler:
    """Generates CSV and HTML/PDF-ready compliance reports."""

    def generate_report(
        self,
        framework: str,
        incidents: List[Dict[str, Any]],
        audit_chain_valid: bool,
        devices_count: int,
    ) -> Dict[str, Any]:
        generated_at = datetime.now(timezone.utc).isoformat()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["incident_id", "host_ip", "severity", "threat_score", "status", "mitre_techniques"])
        for inc in incidents:
            mitre = ";".join(m.get("technique_id", "") for m in inc.get("mitre_techniques", []))
            writer.writerow([
                inc.get("incident_id"),
                inc.get("host_ip"),
                inc.get("severity"),
                inc.get("threat_score"),
                inc.get("status"),
                mitre,
            ])

        html = (
            "<!doctype html><html><body style='font-family:sans-serif;padding:24px'>"
            f"<h1>P22 {framework} Compliance Report</h1>"
            f"<p>Generated: {generated_at} | Monitored Devices: {devices_count} | Audit Integrity: {'VALID' if audit_chain_valid else 'BROKEN'}</p>"
            f"<p>Total Correlated Incidents: {len(incidents)}</p>"
            "</body></html>"
        )
        return {
            "framework": framework,
            "generated_at": generated_at,
            "audit_chain_valid": audit_chain_valid,
            "devices_count": devices_count,
            "incidents_count": len(incidents),
            "csv_content": buf.getvalue(),
            "html_content": html,
        }
