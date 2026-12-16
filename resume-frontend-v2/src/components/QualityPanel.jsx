import { Card, ComponentBreakdown, Empty, Tag, scoreColor } from "./ui";

const SIGNAL_LABELS = {
  names_technologies: "Technologies named",
  quantified_outcome: "Quantified outcome",
  evaluation_or_deployment: "Evaluation / deployment",
  explains_implementation: "Implementation verbs",
  sufficient_detail: "Enough detail",
};

export default function QualityPanel({ quality }) {
  return (
    <div className="stack">
      <div className="grid-2">
        <Card title={`Quality score ${quality.score.toFixed(1)} / 100`}>
          <ComponentBreakdown components={quality.components} />
          {quality.missing_sections.length > 0 && (
            <div className="notice info" style={{ marginTop: 12 }}>Missing sections: {quality.missing_sections.join(", ")}</div>
          )}
        </Card>
        <Card title="Projects">
          {quality.projects.length === 0 ? <Empty>No projects section detected.</Empty> : quality.projects.map((p) => (
            <div key={p.title} className="component">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <strong>{p.title}</strong>
                <span className="mono small" style={{ color: scoreColor(p.score * 100) }}>{Math.round(p.score * 5)}/5</span>
              </div>
              <div className="row" style={{ marginTop: 6 }}>
                {Object.entries(p.signals).map(([key, ok]) => <Tag key={key} tone={ok ? "green" : "neutral"}>{ok ? "✓" : "✗"} {SIGNAL_LABELS[key]}</Tag>)}
              </div>
              {p.issues.length > 0 && <ul>{p.issues.map((i) => <li key={i}>{i}</li>)}</ul>}
            </div>
          ))}
        </Card>
      </div>

      <Card title="Bullets that need work" aside={<span className="small faint">{quality.bullet_count} bullets analysed</span>}>
        {quality.weak_bullets.length === 0 ? <Empty>No weak bullets detected.</Empty> : (
          <table>
            <thead><tr><th>Bullet</th><th>Issues</th><th>Score</th></tr></thead>
            <tbody>
              {quality.weak_bullets.map((b, i) => (
                <tr key={i}>
                  <td><div className="quote">{b.text}</div><div className="small faint">{b.section}</div></td>
                  <td><ul style={{ marginLeft: 16 }}>{b.issues.map((issue) => <li key={issue} className="small muted">{issue}</li>)}</ul></td>
                  <td className="mono" style={{ color: scoreColor(b.score * 100) }}>{b.score.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      {quality.strong_bullets.length > 0 && (
        <Card title="Strongest bullets">
          {quality.strong_bullets.map((b, i) => <div key={i} className="quote" style={{ marginBottom: 8 }}>{b.text}</div>)}
        </Card>
      )}
    </div>
  );
}
