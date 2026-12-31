import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Panel, Empty, RiskBadge } from "./ui";

/** Shadow AI usage monitor — unauthorized LLM/GenAI usage & exfiltration attempts. */
export default function ShadowAi({ tenant }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let stop = false;
    const load = async () => {
      try {
        const d = await api.shadowAi(tenant);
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
  }, [tenant]);

  return (
    <Panel
      title="Shadow AI Usage Monitor"
      right={
        data?.approvedProviders?.length ? (
          <span className="text-[11px] text-soc-dim">approved: {data.approvedProviders.join(", ")}</span>
        ) : null
      }
    >
      {error ? (
        <Empty text={error.includes("402") ? "Shadow AI add-on module is not in your license." : error} />
      ) : !data ? (
        <Empty text="Loading..." />
      ) : (
        <>
          <div className="grid grid-cols-3 gap-2 mb-3 text-center">
            <div className="rounded bg-soc-panel2 border border-soc-border py-2">
              <p className="text-lg font-bold font-mono text-soc-amber">{data.totalDetections}</p>
              <p className="text-[10px] uppercase text-soc-dim">detections</p>
            </div>
            <div className="rounded bg-soc-panel2 border border-soc-border py-2">
              <p className="text-lg font-bold font-mono text-soc-red">{data.byUsageKind?.exfiltration || 0}</p>
              <p className="text-[10px] uppercase text-soc-dim">exfil attempts</p>
            </div>
            <div className="rounded bg-soc-panel2 border border-soc-border py-2">
              <p className="text-lg font-bold font-mono text-soc-cyan">{Object.keys(data.byProvider || {}).length}</p>
              <p className="text-[10px] uppercase text-soc-dim">providers seen</p>
            </div>
          </div>

          {data.totalDetections === 0 ? (
            <Empty text="No unauthorized AI usage detected in the current window." />
          ) : (
            <div className="space-y-1.5 max-h-64 overflow-y-auto">
              {data.recent?.slice().reverse().map((a, i) => (
                <div key={i} className="rounded bg-soc-panel2 border border-soc-border p-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-soc-text">{a.shadowAi?.provider || "unknown"}</span>
                    <RiskBadge level={a.riskLevel} />
                  </div>
                  <p className="text-[11px] font-mono text-soc-dim mt-0.5">
                    {a.srcIp} → {a.shadowAi?.sni} · {a.shadowAi?.usageKind}
                  </p>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </Panel>
  );
}
