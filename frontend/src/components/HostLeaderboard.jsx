import React, { useEffect, useState } from "react";
import { Panel, Empty, RiskBadge } from "./ui";
import { api } from "../api/client";

/** Host risk leaderboard with correlation stats. */
export default function HostLeaderboard({ tenant, onSelectEntity, stats }) {
  const [rows, setRows] = useState([]);

  useEffect(() => {
    let stop = false;
    const load = async () => {
      try {
        const data = await api.leaderboard(tenant);
        if (!stop) setRows(data.leaderboard || []);
      } catch {
        /* transient */
      }
    };
    load();
    const t = setInterval(load, 10000);
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, [tenant]);

  return (
    <Panel
      title="Host Risk Leaderboard"
      right={
        stats ? (
          <span className="text-[11px] text-soc-dim">
            {stats.openIncidents || 0} open incidents · {stats.trackedEntities || 0} entities
          </span>
        ) : null
      }
    >
      {rows.length === 0 ? (
        <Empty text="Risk ranking populates as entity baselines build." />
      ) : (
        <div className="space-y-1.5">
          {rows.map((h) => (
            <div
              key={h.entityKey}
              onClick={() => onSelectEntity(h.entityKey)}
              className="flex items-center gap-2 rounded bg-soc-panel2 border border-soc-border px-2 py-1.5 cursor-pointer hover:border-soc-cyan/60 transition"
            >
              <span className="w-5 text-center font-mono text-[11px] text-soc-dim">
                {rows.indexOf(h) + 1}
              </span>
              <div className="min-w-0 flex-1">
                <p className="text-xs font-mono text-soc-text truncate">{h.hostname || h.entityKey}</p>
                <p className="text-[10px] text-soc-dim truncate">
                  {h.userId ? `user: ${h.userId} · ` : ""}
                  {h.uniqueContacts} contacts · {h.highRiskAlerts} high-risk alerts
                  {h.flags?.length ? ` · ${h.flags.slice(0, 2).join(", ")}` : ""}
                </p>
              </div>
              <RiskBadge level={h.riskScore >= 70 ? "critical" : h.riskScore >= 40 ? "high" : h.riskScore >= 15 ? "medium" : "low"} />
              <span className="w-12 text-right font-mono text-sm font-bold text-soc-text">
                {h.riskScore?.toFixed(0)}
              </span>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
