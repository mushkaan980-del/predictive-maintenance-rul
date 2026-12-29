import { useEffect, useState } from "react";

const API = "http://127.0.0.1:4000/api";
const ORDER = { critical: 0, warning: 1, healthy: 2 };
const CAP = 125; // largest RUL the model predicts
const pct = (cycles) => `${(cycles / CAP) * 100}%`;
const engineName = (r) => r.details?.engine_id ?? r.filename;

const extraCss = `
.panel { background: #fff; padding: 16px; margin-top: 24px; overflow-x: auto; }
.row { display: grid; grid-template-columns: 90px 1fr 50px; gap: 12px; align-items: center; margin: 14px 0; }
.limit { position: absolute; top: -6px; bottom: -6px; border-left: 2px dashed #566673; }
table { width: 100%; border-collapse: collapse; text-align: left; }
th, td { padding: 8px; border-bottom: 1px solid #d5dde3; }
td.tone { color: var(--tone); font-weight: 600; }
`;

// Results arrive newest first, so keep the first one seen for each engine
function latestPerEngine(results) {
  const engines = new Map();
  for (const r of results) {
    if (!engines.has(engineName(r))) engines.set(engineName(r), r);
  }
  return [...engines.values()].sort(
    (a, b) => ORDER[a.status] - ORDER[b.status] || a.rul - b.rul
  );
}

function Bar({ r }) {
  return (
    <div className="track">
      <div className="range" style={{ left: pct(r.rul_low), width: pct(r.rul_high - r.rul_low) }} />
      <div className="mark" style={{ left: pct(r.rul) }} />
    </div>
  );
}

export default function App() {
  const [results, setResults] = useState([]);
  const [message, setMessage] = useState("");

  async function load() {
    try {
      const response = await fetch(`${API}/results`);
      setResults(await response.json());
      setMessage("");
    } catch {
      setMessage("Can’t reach the server. Start Express, then reload.");
    }
  }

  useEffect(() => { load(); }, []);

  async function upload(event) {
    const input = event.target;
    const file = input.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch(`${API}/upload`, { method: "POST", body: form });
      if (response.ok) await load();
      else setMessage(`Upload of ${file.name} failed. Check the file and the API.`);
    } catch {
      setMessage("Upload failed. Check that the servers are running.");
    }
    input.value = "";
  }

  const engines = latestPerEngine(results);
  const alerts = results.filter((r) => r.status !== "healthy");
  const count = (status) => engines.filter((e) => e.status === status).length;

  return (
    <main>
      <style>{extraCss}</style>
      <div className="top">
        <div>
          <h1>Engine health</h1>
          <p>{count("critical")} critical, {count("warning")} warning, {count("healthy")} healthy</p>
        </div>
        <label className="upload">
          Upload engine CSV
          <input type="file" accept=".csv" onChange={upload} />
        </label>
      </div>
      {message && <p role="status">{message}</p>}

      <section className="grid">
        {engines.map((r) => (
          <article key={engineName(r)} className={`engine ${r.status}`}>
            <header>
              <h2>{engineName(r)}</h2>
              <span className="status">{r.status}</span>
            </header>
            <p className="rul"><strong>{r.rul}</strong> cycles left</p>
            <Bar r={r} />
            <p className="meta">Range {r.rul_low} to {r.rul_high}. Health {r.health_score} of 100.</p>
          </article>
        ))}
      </section>

      <section className="panel">
        <h2>Remaining useful life</h2>
        <p>Dashed lines mark the critical (15) and warning (40) limits.</p>
        {engines.map((r) => (
          <div key={engineName(r)} className={`row ${r.status}`}>
            <span>{engineName(r)}</span>
            <div style={{ position: "relative" }}>
              <Bar r={r} />
              <div className="limit" style={{ left: pct(15) }} />
              <div className="limit" style={{ left: pct(40) }} />
            </div>
            <span>{r.rul}</span>
          </div>
        ))}
      </section>

      <section className="panel">
        <h2>Alert log</h2>
        {alerts.length === 0 ? <p>No alerts.</p> : (
          <table>
            <thead>
              <tr><th>Time</th><th>Engine</th><th>Status</th><th>Cycles left</th><th>Main sensor</th></tr>
            </thead>
            <tbody>
              {alerts.map((r) => (
                <tr key={r._id} className={r.status}>
                  <td>{new Date(r.createdAt).toLocaleString()}</td>
                  <td>{engineName(r)}</td>
                  <td className="tone">{r.status}</td>
                  <td>{r.rul}</td>
                  <td>{r.details?.top_factors?.[0]?.feature ?? "not recorded"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}
