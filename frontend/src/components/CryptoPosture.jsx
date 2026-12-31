import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Panel, Empty, ScoreBar, Btn } from "./ui";

/** Cryptographic & PQC readiness dashboard (CISO view). */
export default function CryptoPosture({ tenant, refreshTick }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let stop = false;
    const load = async () => {
      try {
        const d = await api.cryptoPosture(tenant);
        if (!stop) {
          setData(d);
          setError("");
        }
      } catch (err) {
        if (!stop) setError(err.message);
      }
    };
    load();
    const t = setInterval(load, 15000);
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, [tenant, refreshTick]);

  if (error) {
    return (
      <Panel title="Cryptographic & PQC Posture">
        <Empty text={error.includes("402") ? "PQC Audit add-on module is not in your license." : error} />
      </Panel>
    );
  }
  if (!data) {
    return (
      <Panel title="Cryptographic & PQC Posture">
        <Empty text="Loading posture inventory..." />
      </Panel>
    );
  }

  const pq = data.pqReadiness || {};
  const total = Math.max(data.totalAssets, 1);

  return (
    <Panel
      title="Cryptographic & PQC Posture"
      right={<span className="text-[11px] text-soc-dim">avg compliance {data.averageComplianceScore}/100</span>}
    >
      <div className="grid grid-cols-4 gap-2 mb-3">
        <PqTile label="PQC Ready" value={pq.ready || 0} color="text-soc-green" />
        <PqTile label="Transition" value={pq.transition || 0} color="text-soc-cyan" />
        <PqTile label="Vulnerable" value={pq.vulnerable || 0} color="text-soc-red" />
        <PqTile label="Unknown" value={pq.unknown || 0} color="text-soc-dim" />
      </div>

      <div className="grid grid-cols-3 gap-2 mb-3 text-center">
        <MiniStat label="Assets" value={data.totalAssets} />
        <MiniStat label="Legacy TLS" value={data.legacyTlsAssets} tone={data.legacyTlsAssets ? "text-soc-amber" : ""} />
        <MiniStat label="Cert issues" value={data.expiringCertAssets} tone={data.expiringCertAssets ? "text-soc-red" : ""} />
      </div>

      {data.topFindings?.length > 0 && (
        <div className="space-y-1.5 mb-3">
          {data.topFindings.slice(0, 4).map((f, i) => (
            <div key={i} className="flex items-center justify-between rounded bg-soc-panel2 border border-soc-border px-2 py-1.5">
              <div className="min-w-0">
                <p className="text-xs text-soc-text/90 truncate">
                  <span className={`font-semibold ${f.severity === "critical" ? "text-soc-red" : f.severity === "high" ? "text-soc-amber" : "text-soc-dim"}`}>
                    {f.severity.toUpperCase()}
                  </span>{" "}
                  {f.title}
                </p>
                <p className="text-[10px] text-soc-dim truncate">{f.recommendation}</p>
              </div>
              <span className="text-[11px] font-mono text-soc-dim shrink-0 ml-2">{f.affectedAssets.length} assets</span>
            </div>
          ))}
        </div>
      )}

      {data.weakestAssets?.length > 0 && (
        <div>
          <p className="text-[11px] uppercase tracking-wide text-soc-dim mb-1.5">Weakest assets</p>
          <div className="space-y-1.5">
            {data.weakestAssets.slice(0, 5).map((a) => (
              <div key={a.ip} className="flex items-center gap-2">
                <span className="w-32 truncate font-mono text-[11px] text-soc-text/85">{a.hostname || a.ip}</span>
                <span className={`text-[10px] font-semibold w-20 ${(a.pqStatus || "") === "VULNERABLE" ? "text-soc-red" : "text-soc-dim"}`}>
                  {a.pqStatus}
                </span>
                <div className="flex-1"><ScoreBar value={a.score} tone={a.score < 50 ? "red" : "amber"} /></div>
                <span className="w-10 text-right font-mono text-[10px] text-soc-dim">{a.score}</span>
              </div>
            ))}
          </div>
        </div>
      )}
      {data.totalAssets === 0 && <Empty text="No TLS handshakes observed yet — posture builds as traffic flows." />}
    </Panel>
  );
}

function PqTile({ label, value, color }) {
  return (
    <div className="rounded bg-soc-panel2 border border-soc-border p-2 text-center">
      <p className={`text-lg font-bold font-mono ${color}`}>{value}</p>
      <p className="text-[10px] uppercase tracking-wide text-soc-dim">{label}</p>
    </div>
  );
}

function MiniStat({ label, value, tone = "" }) {
  return (
    <div className="rounded bg-soc-panel2 border border-soc-border py-1.5">
      <p className={`text-sm font-mono font-semibold ${tone || "text-soc-text"}`}>{value}</p>
      <p className="text-[10px] text-soc-dim">{label}</p>
    </div>
  );
}
