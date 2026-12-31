import React, { useState } from "react";
import { api, setAuth } from "../api/client";

export default function Login({ onLogin }) {
  const [userId, setUserId] = useState("analyst1");
  const [role, setRole] = useState("SOCAnalyst");
  const [tenant, setTenant] = useState("default");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const result = await api.login(userId, role, tenant);
      setAuth(result.access_token, tenant);
      onLogin({ userId, role, tenantId: tenant });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-soc-bg">
      <div className="w-[400px] rounded-xl border border-soc-border bg-soc-panel p-8 shadow-2xl">
        <div className="flex items-center gap-3 mb-1">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-soc-cyan to-soc-violet flex items-center justify-center font-bold text-soc-bg">
            P22
          </div>
          <div>
            <h1 className="text-lg font-bold">P22 Enterprise NDR</h1>
            <p className="text-xs text-soc-dim">Multi-Tenant SOC Console</p>
          </div>
        </div>
        <form onSubmit={submit} className="mt-6 space-y-4">
          <Field label="User">
            <input
              className="input"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="analyst1"
            />
          </Field>
          <Field label="Role">
            <select className="input" value={role} onChange={(e) => setRole(e.target.value)}>
              {["SuperAdmin", "TenantAdmin", "SOCAnalyst", "Auditor"].map((r) => (
                <option key={r}>{r}</option>
              ))}
            </select>
          </Field>
          <Field label="Tenant">
            <input className="input" value={tenant} onChange={(e) => setTenant(e.target.value)} />
          </Field>
          {error && <p className="text-xs text-soc-red">{error}</p>}
          <button
            type="submit"
            disabled={busy}
            className="w-full py-2.5 rounded-lg bg-soc-cyan text-soc-bg font-semibold text-sm hover:bg-cyan-300 transition disabled:opacity-50"
          >
            {busy ? "Signing in..." : "Sign in to console"}
          </button>
        </form>
        <p className="mt-4 text-[11px] text-soc-dim leading-relaxed">
          JWT RBAC: SuperAdmin, TenantAdmin, SOCAnalyst, Auditor. Tenant isolation enforced on
          every route and WebSocket room.
        </p>
      </div>
    </div>
  );
}

function Field({ label, children }) {
  return (
    <label className="block">
      <span className="text-[11px] uppercase tracking-wide text-soc-dim">{label}</span>
      <div className="mt-1">{children}</div>
    </label>
  );
}
