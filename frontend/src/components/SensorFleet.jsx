import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { Panel, Empty, Btn, ScoreBar } from "./ui";

/** Sensor fleet health + tenant onboarding (enrollment token + one-line install) + license meter. */
export default function SensorFleet({ tenant, isAdmin }) {
  const [fleet, setFleet] = useState(null);
  const [license, setLicense] = useState(null);
  const [enrollment, setEnrollment] = useState(null);
  const [error, setError] = useState("");

  const load = async () => {
    try {
      const [f, l] = await Promise.all([api.sensors(tenant), api.licenseUsage(tenant)]);
      setFleet(f);
      setLicense(l);
      setError("");
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    load();
    const t = setInterval(load, 10000);
    return () => clearInterval(t);
  }, [tenant]);

  const createToken = async () => {
    try {
      const result = await api.enrollmentToken(tenant, "hq");
      setEnrollment(result);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <Panel title="Sensor Fleet & Onboarding" right={<Btn onClick={load}>Refresh</Btn>}>
      {error && <p className="text-xs text-soc-red mb-2">{error}</p>}

      <div className="grid grid-cols-2 gap-2 mb-3">
        <div className="rounded bg-soc-panel2 border border-soc-border p-2">
          <p className="text-[10px] uppercase text-soc-dim">Fleet</p>
          <p className="text-lg font-bold font-mono text-soc-text">
            {fleet?.online ?? 0}
            <span className="text-soc-dim text-sm"> / {fleet?.total ?? 0} online</span>
          </p>
        </div>
        <div className="rounded bg-soc-panel2 border border-soc-border p-2">
          <p className="text-[10px] uppercase text-soc-dim">License</p>
          {license?.licensed ? (
            <div className="mt-1 space-y-1">
              <Meter label="Gbps" value={license.usage?.throughputGbps?.current} max={license.usage?.throughputGbps?.licensed} />
              <Meter label="Sensors" value={license.usage?.sensors?.active} max={license.usage?.sensors?.licensed} />
              <p className="text-[10px] text-soc-dim">
                {license.license.tier} · {license.license.daysRemaining}d left
              </p>
            </div>
          ) : (
            <p className="text-xs text-soc-amber mt-1">Evaluation mode</p>
          )}
        </div>
      </div>

      {fleet?.sensors?.length > 0 ? (
        <div className="space-y-1.5 mb-3 max-h-40 overflow-y-auto">
          {fleet.sensors.map((s) => (
            <div key={s.sensorId} className="flex items-center gap-2 rounded bg-soc-panel2 border border-soc-border px-2 py-1.5">
              <span className={`w-2 h-2 rounded-full ${s.online ? "bg-soc-green live-dot" : "bg-soc-red"}`} />
              <span className="font-mono text-[11px] text-soc-text/90 truncate flex-1">{s.sensorId}</span>
              <span className="text-[10px] text-soc-dim">{s.interface}</span>
              <span className="text-[10px] font-mono text-soc-dim w-16 text-right">{(s.throughputGbps || 0).toFixed(2)} Gbps</span>
              <span className={`text-[10px] font-mono w-16 text-right ${(s.droppedPackets || 0) > 0 ? "text-soc-red" : "text-soc-green"}`}>
                {s.droppedPackets || 0} drop
              </span>
            </div>
          ))}
        </div>
      ) : (
        <Empty text="No sensors enrolled yet — generate an enrollment token below." />
      )}

      {isAdmin && (
        <div className="border-t border-soc-border pt-3">
          <div className="flex items-center gap-2">
            <Btn tone="success" onClick={createToken}>
              Generate Enrollment Token
            </Btn>
            <span className="text-[10px] text-soc-dim">1-line curl | bash onboarding</span>
          </div>
          {enrollment && (
            <div className="mt-2 rounded bg-soc-bg border border-soc-border p-2">
              <p className="text-[10px] text-soc-dim mb-1">
                token expires in {enrollment.expiresIn}s · max {enrollment.maxSensors} sensors
              </p>
              <code className="block text-[10px] font-mono text-soc-green break-all whitespace-pre-wrap">
                {enrollment.oneLineInstall}
              </code>
            </div>
          )}
        </div>
      )}
    </Panel>
  );
}

function Meter({ label, value, max }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-[10px] text-soc-dim w-12">{label}</span>
      <div className="flex-1">
        <ScoreBar value={value || 0} max={max || 1} tone={(value || 0) / (max || 1) > 0.85 ? "red" : "cyan"} />
      </div>
      <span className="text-[10px] font-mono text-soc-dim w-20 text-right">
        {(value || 0).toFixed(1)} / {max}
      </span>
    </div>
  );
}
