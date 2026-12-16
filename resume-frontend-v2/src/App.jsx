import { useEffect, useRef, useState } from "react";
import { analyzeResume, fetchHealth } from "./api";
import Dashboard from "./components/Dashboard";
import UploadForm from "./components/UploadForm";

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [hadJD, setHadJD] = useState(false);
  const controller = useRef(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealthError(true));
  }, []);

  async function handleAnalyze(request) {
    controller.current = new AbortController();
    setError(null);
    setLoading(true);
    setHadJD(Boolean(request.jdText.trim()));
    try {
      setResult(await analyzeResume({ ...request, signal: controller.current.signal }));
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="brand"><div className="logo">R</div>Resume Intelligence</div>
        <div className="small muted hide-mobile">
          <span className="status-dot" style={{ background: health ? "var(--green)" : healthError ? "var(--red)" : "var(--amber)" }} />
          {health ? `API ${health.version} · ${health.embedding_model.split("/").pop()} · ${health.role_model}` : healthError ? "Backend offline" : "Connecting…"}
        </div>
      </header>

      <main>
        {loading && (
          <div className="card" style={{ maxWidth: 520, margin: "60px auto", textAlign: "center" }}>
            <div className="spinner" />
            <p style={{ marginTop: 16 }}>Analyzing resume…</p>
            <p className="small faint">Parsing → skill extraction → scoring → role classification{hadJD ? " → semantic matching" : ""}</p>
            <button className="btn" style={{ marginTop: 16 }} onClick={() => controller.current?.abort()}>Cancel</button>
          </div>
        )}

        {!loading && error && (
          <div className="notice error" style={{ maxWidth: 680, margin: "0 auto 20px" }}>
            <strong>Analysis failed.</strong> {error}
          </div>
        )}

        {!loading && !result && <UploadForm onAnalyze={handleAnalyze} llmConfigured={health?.llm_configured} />}
        {!loading && result && <Dashboard result={result} onReset={() => { setResult(null); setError(null); }} />}
      </main>

      <footer className="small faint" style={{ textAlign: "center", padding: "24px 16px" }}>
        Resumes are processed in memory and never stored. Scores are explainable heuristics, not an official ATS score.
      </footer>
    </>
  );
}
