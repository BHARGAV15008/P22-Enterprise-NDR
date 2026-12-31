import React, { useMemo, useState } from "react";
import { Panel, Empty } from "./ui";

const RISK_COLOR = { low: "#34d399", medium: "#22d3ee", high: "#fbbf24", critical: "#f87171" };

/** East-west attack path graph: User + Host + IP nodes with risk-colored edges. */
export default function AttackGraph({ graph, onSelectEntity }) {
  const [hover, setHover] = useState(null);

  const layout = useMemo(() => {
    const nodes = graph?.nodes || [];
    const edges = graph?.edges || [];
    const hosts = nodes.filter((n) => n.type === "host");
    const contacts = nodes.filter((n) => n.type !== "host");
    const W = 640;
    const H = Math.max(240, 60 * Math.ceil((hosts.length + 1) / 2) + 60);
    const pos = {};
    hosts.forEach((n, i) => {
      pos[n.id] = { x: 110, y: 40 + (i % 8) * 52, side: "left" };
    });
    contacts.forEach((n, i) => {
      pos[n.id] = { x: W - 110, y: 40 + (i % 8) * 52, side: "right" };
    });
    return { W, H: Math.max(H, 60 * Math.ceil(Math.max(hosts.length, contacts.length) / 2) + 50), pos, edges, nodes };
  }, [graph]);

  if (!graph || !graph.nodes?.length) {
    return (
      <Panel title="East-West Attack Path Graph">
        <Empty text="Attack graph populates as correlated entity activity streams in." />
      </Panel>
    );
  }

  return (
    <Panel
      title="East-West Attack Path Graph"
      right={<span className="text-[11px] text-soc-dim">{graph.nodes.length} nodes · {graph.edges.length} edges</span>}
    >
      <svg viewBox={`0 0 ${layout.W} ${layout.H}`} className="w-full" style={{ maxHeight: 420 }}>
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#3b4d6e" />
          </marker>
        </defs>
        {layout.edges.map((e, i) => {
          const a = layout.pos[e.src];
          const b = layout.pos[e.dst];
          if (!a || !b) return null;
          const color = RISK_COLOR[e.risk >= 0.8 ? "critical" : e.risk >= 0.6 ? "high" : e.risk >= 0.3 ? "medium" : "low"];
          const mx = (a.x + b.x) / 2;
          return (
            <g key={i} onMouseEnter={() => setHover(e)} onMouseLeave={() => setHover(null)}>
              <path
                d={`M ${a.x} ${a.y} C ${mx} ${a.y}, ${mx} ${b.y}, ${b.x} ${b.y}`}
                fill="none"
                stroke={color}
                strokeWidth={Math.min(4, 1 + e.risk * 3)}
                strokeOpacity={hover && hover !== e ? 0.25 : 0.8}
                markerEnd="url(#arrow)"
              />
              {hover === e && (
                <>
                  <text x={mx} y={(a.y + b.y) / 2 - 8} textAnchor="middle" fill="#dbe4f3" fontSize="10" className="font-mono">
                    {e.src}:{e.port || ""} → {e.dst} ({e.count} flows)
                  </text>
                  {e.sni && (
                    <text x={mx} y={(a.y + b.y) / 2 + 6} textAnchor="middle" fill="#8194b0" fontSize="9">
                      {e.sni}
                    </text>
                  )}
                </>
              )}
            </g>
          );
        })}
        {layout.nodes.map((n) => {
          const p = layout.pos[n.id];
          if (!p) return null;
          const color = RISK_COLOR[n.riskScore >= 80 ? "critical" : n.riskScore >= 50 ? "high" : n.riskScore >= 25 ? "medium" : "low"];
          const isHost = n.type === "host";
          return (
            <g
              key={n.id}
              transform={`translate(${p.x},${p.y})`}
              className="cursor-pointer"
              onClick={() => onSelectEntity(n)}
            >
              <rect
                x={isHost ? -90 : -80}
                y={-16}
                width={isHost ? 180 : 160}
                height={32}
                rx={6}
                fill="#141d2f"
                stroke={color}
                strokeWidth={1.5}
              />
              <circle cx={isHost ? -72 : 64} cy={0} r={5} fill={color} />
              <text x={isHost ? -58 : -62} y={-2} fill="#dbe4f3" fontSize="10" className="font-mono">
                {n.hostname || n.id}
              </text>
              {n.user && (
                <text x={isHost ? -58 : -62} y={9} fill="#8194b0" fontSize="8">
                  user: {n.user}
                </text>
              )}
              <text x={isHost ? 72 : 62} y={4} textAnchor="end" fill={color} fontSize="10" className="font-mono">
                {n.riskScore?.toFixed(0)}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="text-[10px] text-soc-dim mt-1">
        Nodes: host risk score (0-100). Edge thickness = max flow risk. Hover an edge for flow detail; click a node
        to open the investigation drawer.
      </p>
    </Panel>
  );
}
