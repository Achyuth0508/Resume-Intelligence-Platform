const BASE = import.meta.env.VITE_API_BASE || "";

async function parseError(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  } catch {
    return `Request failed with status ${response.status}`;
  }
  return `Request failed with status ${response.status}`;
}

export async function analyzeResume({ file, jdText, useLLM, signal }) {
  const form = new FormData();
  form.append("file", file);
  if (jdText.trim()) form.append("jd_text", jdText.trim());
  form.append("use_llm", useLLM ? "true" : "false");
  let response;
  try {
    response = await fetch(`${BASE}/api/analyze`, { method: "POST", body: form, signal });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Cannot reach the backend. Start it with: uvicorn app.api:app --port 8000");
  }
  if (!response.ok) throw new Error(await parseError(response));
  return response.json();
}

export async function fetchHealth() {
  const response = await fetch(`${BASE}/api/health`);
  if (!response.ok) throw new Error("Backend unavailable");
  return response.json();
}
