import { useEffect, useState } from "react";

const API = "http://127.0.0.1:4000/api";
const ORDER = { critical: 0, warning: 1, healthy: 2 };

// Results arrive newest first, so keep the first one seen for each engine
function latestPerEngine(results) {
  const engines = new Map();
  for (const r of results) {
    const id = r.details?.engine_id ?? r.filename;
    if (!engines.has(id)) engines.set(id, { ...r, id });
  }
  return [...engines.values()].sort(
    (a, b) => ORDER[a.status] - ORDER[b.status] || a.rul - b.rul
  );
}

function EngineCard({ engine }) {
  const { id, status, rul, rul_low, rul_high, health_score } = engine;
  const pct = (cycles) => `${(cycles / 125) * 100}%`; // 125 is the model's cap
  return (
    <article className={`engine ${status}`}>
      <header>
        <h2>{id}</h2>
        <span className="status">{status}</span>
      </header>
      <p className="rul"><strong>{rul}</strong> cycles left</p>
      <div className="track" title="Likely range of remaining cycles">
        <div className="range" style={{ left: pct(rul_low), width: pct(rul_high - rul_low) }} />
        <div className="mark" style={{ left: pct(rul) }} />
      </div>
      <p className="meta">Range {rul_low} to {rul_high}. Health {health_score} of 100.</p>
    </article>
  );
}

export default function App() {
  const [results, setResults] = useState([]);
  const [message, setMessage] = useState("Loading engines…");
  const [busy, setBusy] = useState(false);

  async function load() {
    try {
      const response = await fetch(`${API}/results`);
      if (!response.ok) throw new Error();
      setResults(await response.json());
      setMessage("");
    } catch {
      setMessage("Can’t reach the server. Start Express on port 4000, then reload.");
    }
  }

  useEffect(() => { load(); }, []);

  async function upload(event) {
    const input = event.target;
    const file = input.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`${API}/upload`, { method: "POST", body: form });
      if (response.ok) await load();
      else setMessage(`${file.name} was rejected. Check its columns and values.`);
    } catch {
      setMessage("Upload failed. Check that both servers are running.");
    }
    setBusy(false);
    input.value = "";
  }

  const engines = latestPerEngine(results);
  const count = (status) => engines.filter((e) => e.status === status).length;

  return (
    <main>
      <div className="top">
        <div>
          <h1>Engine health</h1>
          <p>{count("critical")} critical, {count("warning")} warning, {count("healthy")} healthy</p>
        </div>
        <label className="upload">
          {busy ? "Uploading…" : "Upload engine CSV"}
          <input type="file" accept=".csv" onChange={upload} disabled={busy} />
        </label>
      </div>
      {message && <p role="status">{message}</p>}
      {!message && engines.length === 0 && <p>No engines yet. Upload a CSV to see its health.</p>}
      <section className="grid">
        {engines.map((engine) => <EngineCard key={engine.id} engine={engine} />)}
      </section>
    </main>
  );
}
