import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Panel, RiskBadge, Btn, Empty, ScoreBar } from "./ui";

/**
 * Compromised-host investigation drawer:
 * AI narrative + feature-impact (SHAP-style) chart + MITRE matrix
 * + 1-click "Quarantine Host" + "Download PCAP".
 */
export default function HostDrawer({ tenant, entityIp, alert, onClose, onAction }) {
  const [data, setData] = useState(null);
  const [narrative, setNarrative] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let stop = false;
    const load = async () => {
      try {
        const entity = await api.entity(tenant, entityIp);
        if (!stop) setData(entity);
      } catch (err) {
        if (!stop) setError(err.message);
      }
      // narrative: prefer linked incident, else flow-level narrative
      try {
        if (alert?.flowId) {
          const incidents = await api.dashboard(tenant);
          const linked = (incidents.incidents || []).find(
            (i) => i.entityKey === entityIp
          );
          if (linked) {
            const detail = await api.incident(tenant, linked.incidentId);
            if (!stop) setNarrative(detail.narrative);
          }
        }
      } catch {
        /* narrative optional */
      }
    };
    load();
    return () => {
      stop = true;
    };
  }, [tenant, entityIp, alert?.flowId]);

  const quarantine = async () => {
    setBusy("contain");
    setError("");
    try {
      await api.contain(tenant, { ip: entityIp, reason: "SOC drawer containment", incidentId: narrative?.incidentId || "" });
      onAction?.(`Quarantine pushed for ${entityIp}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  };

  const downloadPcap = async () => {
    if (!alert?.flowId) return;
    setBusy("pcap");
    try {
      const result = await api.pcap(tenant, alert.flowId);
      onAction?.(result.note || `PCAP slice requested for ${alert.flowId}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  };

  const markVerdict = async (verdict) => {
    if (!alert?.flowId) return;
    setBusy(verdict);
    try {
      await api.feedback(tenant, {
        flowId: alert.flowId,
        verdict,
        incidentId: narrative?.incidentId || "",
        note: `drawer verdict by analyst`,
      });
      onAction?.(verdict === "benign" ? "Marked benign — threshold tuned" : "Confirmed threat — detection tuned");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  };

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-black/50" onClick={onClose}>
      <div
        className="drawer-in w-full max-w-[620px] h-full overflow-y-auto bg-soc-panel border-l border-soc-border p-5 space-y-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-lg font-bold">{entityIp}</h2>
              {data?.entity && <RiskBadge level={data.entity.riskScore >= 70 ? "critical" : data.entity.riskScore >= 40 ? "high" : "medium"} />}
            </div>
            <p className="text-xs text-soc-dim mt-0.5">
              {data?.identity?.hostname || "hostname unresolved"} · role: {data?.identity?.role || "unknown"}
              {data?.identity?.users?.length ? ` · user: ${data.identity.users[0]}` : ""}
              {data?.identity?.osFamily && data.identity.osFamily !== "unknown" ? ` · ${data.identity.osFamily}` : ""}
            </p>
          </div>
          <Btn onClick={onClose}>Close</Btn>
        </div>

        {error && <div className="text-xs text-soc-red bg-soc-red/10 border border-soc-red/40 rounded p-2">{error}</div>}

        <div className="flex gap-2">
          <Btn tone="danger" onClick={quarantine} disabled={busy === "contain"}>
            {busy === "contain" ? "Containing..." : "Quarantine Host"}
          </Btn>
          <Btn onClick={downloadPcap} disabled={!alert?.flowId || busy === "pcap"}>
            {busy === "pcap" ? "Requesting..." : "Download PCAP"}
          </Btn>
          <Btn tone="success" onClick={() => markVerdict("benign")} disabled={!alert?.flowId || busy === "benign"}>
            Mark Benign
          </Btn>
          <Btn tone="warn" onClick={() => markVerdict("threat")} disabled={!alert?.flowId || busy === "threat"}>
            Confirm Threat
          </Btn>
        </div>

        {/* AI narrative */}
        <Panel title="AI Investigation Narrative (100% on-prem, deterministic)">
          {narrative ? (
            <div className="space-y-3">
              <div>
                <p className="text-sm font-semibold text-soc-cyan">{narrative.headline}</p>
                <p className="text-[11px] text-soc-dim mt-0.5">
                  incident {narrative.incidentId} · confidence {(narrative.confidence * 100).toFixed(0)}%
                </p>
              </div>
              {narrative.narrative?.map((p, i) => (
                <p key={i} className="text-xs leading-relaxed text-soc-text/90">{p}</p>
              ))}
              {narrative.remediation?.length > 0 && (
                <div>
                  <p className="text-[11px] uppercase tracking-wide text-soc-dim mb-1">Remediation guide</p>
                  <ol className="space-y-1.5">
                    {narrative.remediation.map((s) => (
                      <li key={s.step} className="text-xs text-soc-text/90">
                        <span className="text-soc-cyan font-semibold mr-1">{s.step}. {s.action}:</span>
                        {s.detail}
                      </li>
                    ))}
                  </ol>
                </div>
              )}
              {narrative.cryptoFindings?.length > 0 && (
                <div className="rounded border border-soc-violet/40 bg-soc-violet/5 p-2">
                  <p className="text-[11px] uppercase tracking-wide text-soc-violet mb-1">Crypto / PQC findings</p>
                  {narrative.cryptoFindings.map((f, i) => (
                    <p key={i} className="text-xs text-soc-text/85">{f}</p>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <Empty text="Narrative loads with the correlated incident." />
          )}
        </Panel>

        {/* Feature impact (SHAP-style) */}
        {narrative?.featureImpact?.length > 0 && (
          <Panel title="Feature Impact (attention + SHAP-style attribution)">
            <div className="space-y-2">
              {narrative.featureImpact.map((f, i) => (
                <div key={i} className="flex items-center gap-2">
                  <span className="w-56 shrink-0 text-[11px] text-soc-text/85 truncate">{f.feature}</span>
                  <div className="flex-1 flex items-center h-3 relative">
                    <div className="absolute left-1/2 w-px h-full bg-soc-border" />
                    <div
                      className={`h-2 rounded ${f.impact >= 0 ? "bg-soc-red/70" : "bg-soc-green/70"}`}
                      style={{
                        width: `${Math.min(50, Math.abs(f.impact) * 50)}%`,
                        marginLeft: f.impact >= 0 ? "50%" : `${50 - Math.min(50, Math.abs(f.impact) * 50)}%`,
                      }}
                    />
                  </div>
                  <span className="w-16 text-right font-mono text-[10px] text-soc-dim">{f.value}</span>
                </div>
              ))}
              <p className="text-[10px] text-soc-dim">
                Red pushes toward malicious, green toward benign. Derived from the model's attention
                weights and gradient attribution — no external services.
              </p>
            </div>
          </Panel>
        )}

        {/* MITRE matrix */}
        {narrative?.mitreSummary?.length > 0 && (
          <Panel title="MITRE ATT&CK Coverage">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {narrative.mitreSummary.map((m, i) => (
                <div key={i} className="rounded border border-soc-border bg-soc-panel2 p-2">
                  <p className="text-xs font-mono text-soc-amber">{m.techniqueId}</p>
                  <p className="text-xs text-soc-text/90">{m.techniqueName}</p>
                  <p className="text-[10px] text-soc-dim mt-0.5">{m.tactic} · confidence {(m.confidence * 100).toFixed(0)}%</p>
                </div>
              ))}
            </div>
          </Panel>
        )}

        {/* Kill chain timeline */}
        {data?.timeline?.length > 0 && (
          <Panel title="Kill-Chain Timeline">
            <div className="space-y-1.5 max-h-52 overflow-y-auto">
              {data.timeline.slice().reverse().map((t, i) => (
                <div key={i} className="flex items-center gap-2 text-[11px]">
                  <span className="font-mono text-soc-dim w-20">{new Date(t.ts * 1000).toLocaleTimeString()}</span>
                  <RiskBadge level={t.riskLevel || "low"} />
                  <span className="text-soc-text/85 truncate">
                    {t.incidentStep ? `attack-path step ${t.incidentStep}: ${t.label}` : `${t.dstIp}:${t.dstPort} — ${t.threatClass || t.node || ""}`}
                  </span>
                </div>
              ))}
            </div>
          </Panel>
        )}

        {/* Entity stats */}
        {data?.entity && (
          <Panel title="Entity Statistics">
            <div className="grid grid-cols-3 gap-3 text-center">
              <Stat label="Risk score" value={data.entity.riskScore} />
              <Stat label="Alerts" value={data.entity.alertsTotal} />
              <Stat label="High-risk" value={data.entity.highRiskAlerts} />
              <Stat label="Contacts" value={data.entity.uniqueContacts} />
              <Stat label="Distinct ports" value={data.entity.distinctPorts} />
              <Stat label="Bytes out" value={formatBytes(data.entity.bytesSent)} />
            </div>
            {data.crypto && (
              <div className="mt-3 rounded border border-soc-border bg-soc-panel2 p-2">
                <p className="text-[11px] uppercase tracking-wide text-soc-violet">Crypto posture</p>
                <div className="mt-1 flex items-center gap-3 text-xs">
                  <span>PQ status: <span className="text-soc-text font-semibold">{data.crypto.pqStatus}</span></span>
                  <span className="flex-1"><ScoreBar value={data.crypto.complianceScore} /></span>
                  <span className="font-mono text-soc-dim">{data.crypto.complianceScore?.toFixed(0)}/100</span>
                </div>
              </div>
            )}
          </Panel>
        )}
      </div>
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div className="rounded bg-soc-panel2 border border-soc-border p-2">
      <p className="text-[10px] uppercase tracking-wide text-soc-dim">{label}</p>
      <p className="text-sm font-mono font-semibold text-soc-text mt-0.5">{value}</p>
    </div>
  );
}

function formatBytes(n) {
  const num = Number(n) || 0;
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = num;
  let u = 0;
  while (v >= 1024 && u < units.length - 1) {
    v /= 1024;
    u += 1;
  }
  return `${v.toFixed(1)} ${units[u]}`;
}
