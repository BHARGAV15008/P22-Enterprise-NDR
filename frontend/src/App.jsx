import React, { useEffect, useState, useCallback } from "react";
import { setAuth, openAlertSocket } from "./api/client";
import Login from "./components/Login";
import LiveThreatStream from "./components/LiveThreatStream";
import AttackGraph from "./components/AttackGraph";
import HostLeaderboard from "./components/HostLeaderboard";
import HostDrawer from "./components/HostDrawer";
import CryptoPosture from "./components/CryptoPosture";
import ShadowAi from "./components/ShadowAi";
import SensorFleet from "./components/SensorFleet";
import { Btn, Panel } from "./components/ui";
import { api } from "./api/client";

const NAV = [
  { id: "overview", label: "Threat Overview", icon: "◉" },
  { id: "crypto", label: "Crypto & PQC Posture", icon: "⛨" },
  { id: "shadowai", label: "Shadow AI Monitor", icon: "🤖" },
  { id: "fleet", label: "Sensors & Onboarding", icon: "⛭" },
];

export default function App() {
  const [session, setSession] = useState(null);
  const [tab, setTab] = useState("overview");
  const [liveAlerts, setLiveAlerts] = useState([]);
  const [dashboard, setDashboard] = useState(null);
  const [drawerEntity, setDrawerEntity] = useState(null);
  const [drawerAlert, setDrawerAlert] = useState(null);
  const [toast, setToast] = useState("");
  const [wsStatus, setWsStatus] = useState("connecting");
  const [refreshTick, setRefreshTick] = useState(0);
  const [approvals, setApprovals] = useState([]);

  useEffect(() => {
    const onLogout = () => setSession(null);
    window.addEventListener("p22-logout", onLogout);
    return () => window.removeEventListener("p22-logout", onLogout);
  }, []);

  const showToast = useCallback((msg) => {
    setToast(msg);
    setTimeout(() => setToast(""), 5000);
  }, []);

  const refreshDashboard = useCallback(async () => {
    if (!session) return;
    try {
      const d = await api.dashboard(session.tenantId);
      setDashboard(d);
    } catch {
      /* transient */
    }
  }, [session]);

  useEffect(() => {
    if (!session) return;
    refreshDashboard();
    const t = setInterval(refreshDashboard, 10000);
    return () => clearInterval(t);
  }, [session, refreshDashboard]);

  // live WebSocket stream
  useEffect(() => {
    if (!session) return;
    let ws;
    let retryTimer;
    const connect = () => {
      ws = openAlertSocket(session.tenantId, (msg) => {
        if (msg.event === "alert") {
          setLiveAlerts((prev) => [msg.alert, ...prev].slice(0, 80));
          refreshDashboard();
        }
      });
      ws.onopen = () => setWsStatus("live");
      ws.onclose = () => {
        setWsStatus("reconnecting");
        retryTimer = setTimeout(connect, 4000);
      };
      ws.onerror = () => ws.close();
    };
    connect();
    return () => {
      clearTimeout(retryTimer);
      if (ws) ws.close();
    };
  }, [session, refreshDashboard]);

  // pending SOAR approvals poll (TenantAdmin/SOCAnalyst)
  useEffect(() => {
    if (!session) return;
    const load = async () => {
      try {
        const data = await api.approvals(session.tenantId);
        setApprovals(data.approvals || []);
      } catch {
        /* auditor may lack permission */
      }
    };
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, [session]);

  if (!session) {
    return <Login onLogin={(s) => setSession(s)} />;
  }

  const openEntity = (ip, alert) => {
    setDrawerEntity(ip);
    setDrawerAlert(alert || null);
  };

  const resolveApproval = async (id, approve) => {
    try {
      if (approve) await api.approve(session.tenantId, id, session.userId);
      else await api.reject(session.tenantId, id, session.userId);
      setApprovals((prev) => prev.filter((a) => a.approvalId !== id));
      showToast(approve ? "Containment approved and executed" : "Approval rejected");
    } catch (err) {
      showToast(err.message);
    }
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* top bar */}
      <header className="flex items-center justify-between px-5 py-3 border-b border-soc-border bg-soc-panel">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-soc-cyan to-soc-violet flex items-center justify-center font-bold text-soc-bg text-sm">
            P22
          </div>
          <div>
            <h1 className="text-sm font-bold leading-tight">P22 Enterprise NDR</h1>
            <p className="text-[10px] text-soc-dim">
              tenant <span className="text-soc-cyan font-mono">{session.tenantId}</span> · {session.role} {session.userId}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 text-[11px]">
          <span className={wsStatus === "live" ? "text-soc-green" : "text-soc-amber"}>
            <span className="w-1.5 h-1.5 rounded-full bg-current inline-block mr-1 live-dot" />
            {wsStatus}
          </span>
          {dashboard && (
            <span className="text-soc-dim">
              {dashboard.router?.fastBenignRate != null &&
                `${(dashboard.router.fastBenignRate * 100).toFixed(0)}% fast-path`}
            </span>
          )}
          <Btn onClick={() => setSession(null)}>Sign out</Btn>
        </div>
      </header>

      <div className="flex flex-1">
        {/* sidebar */}
        <nav className="w-52 shrink-0 border-r border-soc-border bg-soc-panel py-3">
          {NAV.map((n) => (
            <button
              key={n.id}
              onClick={() => setTab(n.id)}
              className={`w-full text-left px-4 py-2.5 text-sm transition ${
                tab === n.id ? "text-soc-cyan bg-soc-cyan/5 border-r-2 border-soc-cyan" : "text-soc-dim hover:text-soc-text"
              }`}
            >
              <span className="mr-2">{n.icon}</span>
              {n.label}
            </button>
          ))}
          {approvals.length > 0 && (
            <div className="mt-4 px-4">
              <p className="text-[10px] uppercase tracking-wide text-soc-amber mb-1.5">
                Pending approvals ({approvals.length})
              </p>
              {approvals.slice(0, 3).map((a) => (
                <div key={a.approvalId} className="rounded border border-soc-amber/40 bg-soc-amber/5 p-2 mb-1.5">
                  <p className="text-[11px] text-soc-text truncate">{a.targetIp}</p>
                  <p className="text-[10px] text-soc-dim truncate">{a.reason}</p>
                  <div className="flex gap-1 mt-1.5">
                    <button onClick={() => resolveApproval(a.approvalId, true)} className="flex-1 text-[10px] py-1 rounded bg-soc-green/20 text-soc-green hover:bg-soc-green/30">
                      Approve
                    </button>
                    <button onClick={() => resolveApproval(a.approvalId, false)} className="flex-1 text-[10px] py-1 rounded bg-soc-red/20 text-soc-red hover:bg-soc-red/30">
                      Reject
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </nav>

        {/* main content */}
        <main className="flex-1 p-4 space-y-4 overflow-y-auto">
          {tab === "overview" && (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                <Kpi label="Alerts (session)" value={liveAlerts.length || dashboard?.recentAlerts?.length || 0} tone="text-soc-amber" />
                <Kpi label="Open incidents" value={dashboard?.risk?.openIncidents ?? 0} tone="text-soc-red" />
                <Kpi label="Tracked entities" value={dashboard?.risk?.trackedEntities ?? 0} tone="text-soc-cyan" />
                <Kpi
                  label="Deep-scan rate"
                  value={dashboard?.router?.deepScanRate != null ? `${(dashboard.router.deepScanRate * 100).toFixed(0)}%` : "—"}
                  tone="text-soc-violet"
                />
              </div>
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                <LiveThreatStream
                  tenant={session.tenantId}
                  liveAlerts={liveAlerts}
                  onSelectFlow={(a) => openEntity(a.srcIp, a)}
                />
                <HostLeaderboard
                  tenant={session.tenantId}
                  stats={dashboard?.risk}
                  onSelectEntity={(ip) => openEntity(ip, null)}
                />
              </div>
              <AttackGraph graph={dashboard ? { nodes: dashboard.assets || [], edges: graphEdges(dashboard) } : null} onSelectEntity={(n) => openEntity(n.id, null)} />
            </>
          )}

          {tab === "crypto" && <CryptoPosture tenant={session.tenantId} refreshTick={refreshTick} />}

          {tab === "shadowai" && <ShadowAi tenant={session.tenantId} />}

          {tab === "fleet" && (
            <SensorFleet
              tenant={session.tenantId}
              isAdmin={["SuperAdmin", "TenantAdmin"].includes(session.role)}
            />
          )}
        </main>
      </div>

      {/* investigation drawer */}
      {drawerEntity && (
        <HostDrawer
          tenant={session.tenantId}
          entityIp={drawerEntity}
          alert={drawerAlert}
          onClose={() => {
            setDrawerEntity(null);
            setDrawerAlert(null);
            setRefreshTick((t) => t + 1);
          }}
          onAction={(msg) => {
            showToast(msg);
            refreshDashboard();
          }}
        />
      )}

      {/* toast */}
      {toast && (
        <div className="fixed bottom-5 right-5 z-50 rounded-lg border border-soc-cyan/50 bg-soc-panel px-4 py-3 text-xs text-soc-text shadow-2xl">
          {toast}
        </div>
      )}
    </div>
  );
}

function graphEdges(dashboard) {
  // dashboard bundles alert stream; derive edges from recent alerts' src->dst
  const edges = {};
  for (const alert of dashboard.recentAlerts || []) {
    const key = `${alert.srcIp}|${alert.dstIp}`;
    edges[key] = edges[key] || {
      src: alert.srcIp,
      dst: alert.dstIp,
      kind: alert.dstInternal ? "east-west" : "north-south",
      port: alert.dstPort,
      count: 0,
      bytes: alert.bytesC2S || 0,
      risk: 0,
      lastTs: alert.timestamp,
      user: alert.userId || "",
      sni: alert.sni || "",
    };
    edges[key].count += 1;
    edges[key].risk = Math.max(edges[key].risk, alert.threatScore || 0);
  }
  return Object.values(edges);
}

function Kpi({ label, value, tone }) {
  return (
    <div className="rounded-lg border border-soc-border bg-soc-panel p-3">
      <p className="text-[11px] uppercase tracking-wide text-soc-dim">{label}</p>
      <p className={`text-2xl font-bold font-mono mt-1 ${tone}`}>{value}</p>
    </div>
  );
}
