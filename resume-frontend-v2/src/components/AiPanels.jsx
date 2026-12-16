import { Card, Empty, Tag } from "./ui";

function LLMStatus({ llm }) {
  if (llm.status === "ok") return null;
  const text = {
    skipped: "LLM insights were not requested for this analysis.",
    disabled: llm.message,
    error: llm.message,
  }[llm.status];
  return <div className={`notice ${llm.status === "error" ? "error" : "info"}`}>{text}</div>;
}

export function InterviewPanel({ templates, llm }) {
  const questions = [
    ...llm.interview_questions.map((q) => ({ ...q, source: "llm" })),
    ...templates,
  ];
  return (
    <Card title="Interview preparation" aside={<span className="small faint">every question cites the resume line or JD requirement it comes from</span>}>
      {questions.length === 0 ? <Empty>Not enough project or experience evidence to generate questions.</Empty> : (
        <ol className="stack" style={{ marginLeft: 18 }}>
          {questions.map((q, i) => (
            <li key={i}>
              <div className="row" style={{ marginBottom: 4 }}>
                <Tag tone={q.source === "llm" ? "blue" : "neutral"}>{q.source === "llm" ? "Gemini" : "template"}</Tag>
                <Tag>{q.topic}</Tag>
                <Tag tone={q.difficulty === "advanced" ? "red" : q.difficulty === "intermediate" ? "amber" : "green"}>{q.difficulty}</Tag>
              </div>
              <p>{q.question}</p>
              <div className="quote">{q.based_on}</div>
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}

export function InsightsPanel({ llm }) {
  if (llm.status !== "ok") {
    return <Card title="AI insights"><LLMStatus llm={llm} /></Card>;
  }
  return (
    <div className="stack">
      <Card title="Summary" aside={<Tag tone="blue">{llm.model}</Tag>}>
        <p>{llm.summary}</p>
      </Card>
      <div className="grid-2">
        <Card title="Recommendations">
          {llm.recommendations.length === 0 ? <Empty>None returned.</Empty> : llm.recommendations.map((r, i) => (
            <div key={i} className="component">
              <div className="row" style={{ justifyContent: "space-between" }}><strong>{r.title}</strong><Tag tone={r.priority === "high" ? "red" : r.priority === "medium" ? "amber" : "neutral"}>{r.priority}</Tag></div>
              <p className="muted" style={{ marginTop: 4 }}>{r.detail}</p>
              <div className="quote">Based on: {r.grounded_in}</div>
            </div>
          ))}
        </Card>
        <div className="stack">
          <Card title="Bullet rewrites" aside={<span className="small faint">[placeholders] = numbers only you can fill in</span>}>
            {llm.bullet_rewrites.length === 0 ? <Empty>None passed validation.</Empty> : llm.bullet_rewrites.map((b, i) => (
              <div key={i} className="component">
                <div className="quote" style={{ textDecoration: "line-through", opacity: 0.7 }}>{b.original}</div>
                <p style={{ marginTop: 6 }}>{b.suggestion}</p>
                <p className="small faint">{b.rationale}</p>
              </div>
            ))}
          </Card>
          <Card title="Missing competencies">
            {llm.competency_gaps.length === 0 ? <Empty>None.</Empty> : llm.competency_gaps.map((g, i) => (
              <div key={i} className="component">
                <strong>{g.skill}</strong>
                <p className="small muted">{g.why_it_matters}</p>
                <p className="small">How to demonstrate: {g.how_to_demonstrate}</p>
              </div>
            ))}
          </Card>
        </div>
      </div>
      {llm.removed_by_guardrails.length > 0 && (
        <Card title="Removed by guardrails">
          <ul style={{ marginLeft: 18 }} className="small muted">{llm.removed_by_guardrails.map((r, i) => <li key={i}>{r}</li>)}</ul>
        </Card>
      )}
    </div>
  );
}
