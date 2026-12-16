import { Bar, Card, ComponentBreakdown, Empty, Tag } from "./ui";

const STATUS_TONE = { demonstrated: "green", listed: "amber", related: "blue", missing: "red", strong: "green", partial: "amber", weak: "red" };

export default function JobMatchPanel({ match }) {
  if (!match) return <Card><Empty>Paste a job description on the upload screen to enable job matching.</Empty></Card>;
  const gaps = match.skills.filter((s) => s.learning_priority);

  return (
    <div className="stack">
      <div className="grid-2">
        <Card title={`Compatibility ${match.score.toFixed(1)} / 100`} aside={<Tag tone="blue">{match.band}</Tag>}>
          <ComponentBreakdown components={match.components} />
        </Card>
        <div className="stack">
          <Card title="Learning priorities">
            {gaps.length === 0 ? <Empty>No skill gaps against this job description.</Empty> : (
              <div className="stack" style={{ gap: 8 }}>
                {gaps.map((g) => (
                  <div key={g.skill} className="row" style={{ justifyContent: "space-between" }}>
                    <span><strong>{g.skill}</strong> <span className="small faint">{g.priority}{g.related_to ? ` · you have ${g.related_to}` : ""}</span></span>
                    <Tag tone={g.learning_priority === "high" ? "red" : g.learning_priority === "medium" ? "amber" : "neutral"}>{g.learning_priority}</Tag>
                  </div>
                ))}
              </div>
            )}
          </Card>
          <Card title="Section similarity to JD" aside={<span className="small faint mono">raw cosine</span>}>
            {Object.entries(match.section_similarity).sort((a, b) => b[1] - a[1]).map(([section, value]) => (
              <div key={section} style={{ marginBottom: 8 }}>
                <div className="row small" style={{ justifyContent: "space-between" }}><span>{section}</span><span className="mono">{value.toFixed(3)}</span></div>
                <Bar value={value * 100} color="var(--accent)" />
              </div>
            ))}
            <p className="small faint">Cosine similarity of mean-pooled sentence embeddings. Useful for comparison between sections, not as a percentage match.</p>
          </Card>
        </div>
      </div>

      <Card title="Skill requirements">
        <table>
          <thead><tr><th>Skill</th><th>Priority</th><th>Status</th><th className="hide-mobile">Evidence</th></tr></thead>
          <tbody>
            {match.skills.map((s) => (
              <tr key={s.skill}>
                <td><strong>{s.skill}</strong><div className="small faint">mentioned {s.jd_mentions}× in JD</div></td>
                <td className="muted">{s.priority}</td>
                <td><Tag tone={STATUS_TONE[s.status]}>{s.status}</Tag>{s.related_to && <div className="small faint">via {s.related_to}</div>}</td>
                <td className="hide-mobile">{s.evidence[0] ? <div className="quote">{s.evidence[0]}</div> : <span className="small faint">—</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>

      <Card title="Requirement-level semantic matching" aside={<span className="small faint">best-matching resume sentence per JD requirement</span>}>
        <table>
          <thead><tr><th>JD requirement</th><th>Best resume evidence</th><th>Cosine</th></tr></thead>
          <tbody>
            {match.requirements.map((r, i) => (
              <tr key={i}>
                <td>{r.requirement}<div className="small faint">{r.priority}</div></td>
                <td><div className="quote">{r.evidence}</div><div className="small faint">{r.evidence_section}</div></td>
                <td><span className="mono">{r.similarity.toFixed(2)}</span><div><Tag tone={STATUS_TONE[r.status]}>{r.status}</Tag></div></td>
              </tr>
            ))}
          </tbody>
        </table>
        {match.jd_unrecognized_terms.length > 0 && (
          <p className="small muted" style={{ marginTop: 10 }}>JD terms outside the skill taxonomy: {match.jd_unrecognized_terms.join(", ")}</p>
        )}
      </Card>
    </div>
  );
}
