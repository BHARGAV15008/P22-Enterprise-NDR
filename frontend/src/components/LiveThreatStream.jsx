import React, { useEffect, useMemo, useState } from "react";
import { api, openAlertSocket } from "../api/client";
import { Panel, RiskBadge, ScoreBar, Empty, Btn, riskColor } from "./ui";

/** Live threat stream fed by the tenant WebSocket room + REST fallback. */
export default function LiveThreatStream({ tenant, liveAlerts, onSelectFlow }) {
  const [restAlerts, setRestAlerts] = useState([]);

  useEffect(() => {
    let stop = false;
    const load = async () => {
      try {
        const data = await api.alerts(tenant, 100);
        if (!stop) setRestAlerts(data.alerts || []);
      } catch {
        /* transient */
      }
    };
    load();
    const t = setInterval(load, 8000);
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, [tenant]);

  const alerts = useMemo(() => {
    const merged = [...liveAlerts, ...restAlerts];
    const seen = new Set();
    return merged
      .filter((a) => {
        if (!a.flowId || seen.has(a.flowId + a.timestamp)) return false;
        seen.add(a.flowId + a.timestamp);
        return true;
      })
      .slice(0, 60);
  }, [liveAlerts, restAlerts]);

  return (
    <Panel
      title="Live Threat Stream"
      right={
        <span className="flex items-center gap-1.5 text-[11px] text-soc-green">
          <span className="w-1.5 h-1.5 rounded-full bg-soc-green live-dot" /> live
        </span>
      }
      className="flex flex-col"
    >
      <div className="max-h-[430px] overflow-y-auto -mx-1">
        {alerts.length === 0 && <Empty text="No alerts in this window — the network is quiet." />}
        <table className="w-full text-xs">
          <tbody>
            {alerts.map((a, i) => (
              <tr
                key={`${a.flowId}-${i}`}
                onClick={() => onSelectFlow(a)}
                className="cursor-pointer border-b border-soc-border/40 hover:bg-soc-panel2/70 transition"
              >
                <td className="py-2 pl-2 pr-1 w-[74px]">
                  <RiskBadge level={a.riskLevel} />
                </td>
                <td className="py-2 px-1 font-mono text-[11px] text-soc-text">
                  {a.srcIp}
                  <span className="text-soc-dim"> → </span>
                  <span className="text-soc-cyan">{a.dstIp}</span>
                  <span className="text-soc-dim">:{a.dstPort}</span>
                </td>
                <td className="py-2 px-1 text-soc-dim hidden md:table-cell">{a.threatClass}</td>
                <td className="py-2 px-1 hidden lg:table-cell font-mono text-[11px] text-soc-dim truncate max-w-[160px]">
                  {a.sni || a.ja4 || "—"}
                </td>
                <td className="py-2 px-1 text-right font-mono w-[52px]">
                  <span className={riskColor(a.riskLevel)}>
                    {(a.threatScore * 100).toFixed(0)}
                  </span>
                </td>
                <td className="py-2 pr-2 w-[80px] hidden xl:table-cell">
                  <ScoreBar value={a.threatScore * 100} tone={a.riskLevel === "critical" ? "red" : "amber"} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
