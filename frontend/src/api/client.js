// P22 NDR SOC console API client (REST + WebSocket)
const BASE = "";

let token = null;
let tenantId = "default";

export function setAuth(nextToken, nextTenant) {
  token = nextToken;
  tenantId = nextTenant;
}
export function getAuth() {
  return { token, tenantId };
}

async function request(method, path, body) {
  const headers = { "Content-Type": "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;
  const resp = await fetch(BASE + path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (resp.status === 401) {
    token = null;
    window.dispatchEvent(new Event("p22-logout"));
    throw new Error("Session expired — please sign in again");
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
  return data;
}

export const api = {
  login: (userId, role, tenant) =>
    request("POST", "/api/v1/soc/auth/login", { userId, role, tenantId: tenant }),

  dashboard: (tenant) => request("GET", `/api/v1/soc/dashboard?tenantId=${tenant}`),
  alerts: (tenant, limit = 100) =>
    request("GET", `/api/v1/soc/alerts?tenantId=${tenant}&limit=${limit}`),
  leaderboard: (tenant) => request("GET", `/api/v1/soc/hosts/leaderboard?tenantId=${tenant}`),
  attackGraph: (tenant) => request("GET", `/api/v1/soc/attack-graph?tenantId=${tenant}`),
  entity: (tenant, ip) => request("GET", `/api/v1/soc/entities/${ip}?tenantId=${tenant}`),
  incident: (tenant, id) => request("GET", `/api/v1/soc/incidents/${id}?tenantId=${tenant}`),
  feedback: (tenant, payload) =>
    request("POST", `/api/v1/soc/feedback?tenantId=${tenant}`, payload),
  contain: (tenant, payload) => request("POST", `/api/v1/soc/contain?tenantId=${tenant}`, payload),
  approvals: (tenant) => request("GET", `/api/v1/soc/approvals?tenantId=${tenant}`),
  approve: (tenant, id, analyst) =>
    request("POST", `/api/v1/soc/approvals/${id}/approve?tenantId=${tenant}`, { analyst }),
  reject: (tenant, id, analyst) =>
    request("POST", `/api/v1/soc/approvals/${id}/reject?tenantId=${tenant}`, { analyst }),
  cryptoPosture: (tenant) => request("GET", `/api/v1/soc/crypto-posture?tenantId=${tenant}`),
  shadowAi: (tenant) => request("GET", `/api/v1/soc/shadow-ai?tenantId=${tenant}`),
  sensors: (tenant) => request("GET", `/api/v1/soc/sensors?tenantId=${tenant}`),
  licenseUsage: (tenant) => request("GET", `/api/v1/soc/license/usage?tenantId=${tenant}`),
  enrollmentToken: (tenant, site) =>
    request("POST", `/api/v1/soc/sensors/enrollment-token?tenantId=${tenant}`, {
      tenantId: tenant, siteId: site, sensorCount: 10,
    }),
  pcap: (tenant, flowId) =>
    request("GET", `/api/v1/soc/pcap/${flowId}?tenantId=${tenant}&seconds=120`),
};

export function openAlertSocket(tenant, onEvent) {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const host = window.location.host; // always same-origin (dev proxy + prod)
  const ws = new WebSocket(`${proto}://${host}/api/v1/soc/ws/${tenant}?token=${token || ""}`);
  ws.onmessage = (event) => {
    try {
      onEvent(JSON.parse(event.data));
    } catch {
      /* ignore malformed frames */
    }
  };
  return ws;
}
