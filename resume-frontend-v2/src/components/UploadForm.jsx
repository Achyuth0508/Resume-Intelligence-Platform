import { useRef, useState } from "react";

const MAX_MB = 5;

export default function UploadForm({ onAnalyze, llmConfigured }) {
  const [file, setFile] = useState(null);
  const [jd, setJd] = useState("");
  const [useLLM, setUseLLM] = useState(true);
  const [drag, setDrag] = useState(false);
  const [fileError, setFileError] = useState(null);
  const inputRef = useRef(null);

  function accept(candidate) {
    if (!candidate) return;
    if (!candidate.name.toLowerCase().endsWith(".pdf")) {
      setFileError("Please choose a PDF file.");
      return;
    }
    if (candidate.size > MAX_MB * 1024 * 1024) {
      setFileError(`The file is larger than ${MAX_MB} MB.`);
      return;
    }
    setFileError(null);
    setFile(candidate);
  }

  function submit(event) {
    event.preventDefault();
    if (file) onAnalyze({ file, jdText: jd, useLLM });
  }

  return (
    <form onSubmit={submit} style={{ maxWidth: 680, margin: "0 auto" }}>
      <div style={{ textAlign: "center", marginBottom: 32 }}>
        <h1 style={{ fontSize: 34, letterSpacing: "-0.02em", marginBottom: 10 }}>Resume Intelligence Platform</h1>
        <p className="muted">
          NLP skill extraction with evidence levels, embedding-based requirement matching, an ML role classifier
          and explainable scoring. LLM insights are optional.
        </p>
      </div>

      <div className="card stack">
        <div>
          <span className="field-label">Resume (PDF, text-based, max {MAX_MB} MB)</span>
          <div
            className={`dropzone ${drag || file ? "active" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); accept(e.dataTransfer.files[0]); }}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
          >
            {file ? (
              <>
                <strong>{file.name}</strong>
                <div className="small faint">{(file.size / 1024).toFixed(1)} KB · click to replace</div>
              </>
            ) : (
              <>
                <strong>Drop a PDF here or click to browse</strong>
                <div className="small faint">Processed in memory; nothing is stored on the server</div>
              </>
            )}
            <input ref={inputRef} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => accept(e.target.files[0])} />
          </div>
          {fileError && <p className="small" style={{ color: "var(--red)", marginTop: 6 }}>{fileError}</p>}
        </div>

        <div>
          <span className="field-label">Job description (optional — enables job compatibility, skill gaps and requirement matching)</span>
          <textarea value={jd} onChange={(e) => setJd(e.target.value)} placeholder="Paste the full job description…" maxLength={15000} />
          <div className="small faint" style={{ textAlign: "right" }}>{jd.length.toLocaleString()} / 15,000</div>
        </div>

        <label className="check">
          <input type="checkbox" checked={useLLM} onChange={(e) => setUseLLM(e.target.checked)} />
          Generate LLM insights with Gemini
          {!llmConfigured && <span className="faint small">(no API key configured on the server)</span>}
        </label>

        <button className="btn primary" type="submit" disabled={!file}>Analyze resume</button>
      </div>
    </form>
  );
}
