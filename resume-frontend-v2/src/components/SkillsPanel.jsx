import { useState } from "react";
import { Card, Empty, Tag } from "./ui";

const CATEGORY_LABELS = {
  languages: "Languages", ml: "Machine learning", deep_learning: "Deep learning", nlp: "NLP", genai: "LLMs / GenAI",
  cv: "Computer vision", data: "Data tools", databases: "Databases", cloud_devops: "Cloud & DevOps", mlops: "MLOps",
  web: "Web & APIs", cs_fundamentals: "CS fundamentals",
};

export default function SkillsPanel({ skills }) {
  const [filter, setFilter] = useState("all");
  const items = skills.items.filter((s) => filter === "all" || s.level === filter);

  return (
    <div className="stack">
      <Card title="Extracted skills" aside={
        <div className="row">
          {["all", "demonstrated", "listed"].map((f) => (
            <button key={f} className={`tag ${filter === f ? "blue" : "neutral"}`} style={{ cursor: "pointer" }} onClick={() => setFilter(f)}>{f}</button>
          ))}
        </div>
      }>
        {items.length === 0 ? <Empty>No skills in this view.</Empty> : (
          <table>
            <thead><tr><th>Skill</th><th>Category</th><th>Evidence</th><th className="hide-mobile">Supporting text</th></tr></thead>
            <tbody>
              {items.map((s) => (
                <tr key={s.name}>
                  <td><strong>{s.name}</strong>{s.inferred_from && <div className="small faint">inferred from {s.inferred_from}</div>}</td>
                  <td className="muted">{CATEGORY_LABELS[s.category] || s.category}</td>
                  <td>
                    <Tag tone={s.level === "demonstrated" ? "green" : "amber"}>{s.level}</Tag>
                    <div className="small faint">{s.sections.join(", ")}</div>
                  </td>
                  <td className="hide-mobile">{s.evidence[0] ? <div className="quote">{s.evidence[0]}</div> : <span className="faint small">only in a skills/summary list</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      <div className="grid-2">
        <Card title="By category">
          {Object.entries(skills.by_category).map(([category, names]) => (
            <div key={category} style={{ marginBottom: 10 }}>
              <div className="small muted" style={{ marginBottom: 4 }}>{CATEGORY_LABELS[category] || category}</div>
              <div className="row">{names.map((n) => <Tag key={n}>{n}</Tag>)}</div>
            </div>
          ))}
        </Card>
        <Card title="Filtered & unrecognised">
          <p className="small muted" style={{ marginBottom: 8 }}>Mentions excluded by context rules (negation / “currently learning”):</p>
          {skills.excluded.length ? skills.excluded.map((e, i) => (
            <div key={i} style={{ marginBottom: 8 }}><Tag tone="red">{e.skill}</Tag> <span className="small faint">{e.reason}</span><div className="quote">{e.context}</div></div>
          )) : <p className="small faint">None.</p>}
          <p className="small muted" style={{ margin: "12px 0 8px" }}>Skills-section terms not in the taxonomy (candidates for extending it):</p>
          {skills.unrecognized_terms.length ? <div className="row">{skills.unrecognized_terms.map((t) => <Tag key={t}>{t}</Tag>)}</div> : <p className="small faint">None.</p>}
        </Card>
      </div>

      <Card title="Discovered by the NER model" aside={<Tag tone="blue">fine-tuned DistilBERT</Tag>}>
        <p className="small muted" style={{ marginBottom: 10 }}>
          Skill spans tagged by the trained token-classification model that the taxonomy does not contain. Shown for review only; they do not affect any score.
        </p>
        {skills.model_discovered?.length ? (
          <table>
            <thead><tr><th>Term</th><th>Confidence</th><th className="hide-mobile">Context</th></tr></thead>
            <tbody>
              {skills.model_discovered.map((d) => (
                <tr key={d.term}>
                  <td><strong>{d.term}</strong><div className="small faint">{d.section}</div></td>
                  <td className="mono">{d.confidence.toFixed(2)}</td>
                  <td className="hide-mobile"><div className="quote">{d.context}</div></td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="small faint">No additional skills found beyond the taxonomy, or the model is not installed.</p>}
      </Card>
    </div>
  );
}
