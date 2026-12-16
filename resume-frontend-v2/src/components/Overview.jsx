import { Bar, Card, ScoreRing, Tag } from "./ui";

export default function Overview({ result, goTo }) {
  const { quality, role, job_match: match, skills } = result;
  const topRole = role.predictions[0];
  const missingRequired = match ? match.skills.filter((s) => s.priority === "required" && s.status === "missing") : [];

  return (
    <div className="stack">
      <div className="grid-2">
        <Card title="Resume quality" aside={<Tag>job-independent heuristic</Tag>}>
          <div className="row" style={{ gap: 20 }}>
            <ScoreRing score={quality.score} label="/ 100" />
            <div className="stack" style={{ flex: 1, gap: 8 }}>
              {quality.components.map((c) => (
                <div key={c.name}>
                  <div className="row small" style={{ justifyContent: "space-between" }}>
                    <span>{c.name.replace("_", " ")}</span><span className="mono">{c.score.toFixed(0)}</span>
                  </div>
                  <Bar value={c.score} />
                </div>
              ))}
              <button className="btn small" onClick={() => goTo("quality")}>See reasons →</button>
            </div>
          </div>
        </Card>

        <Card title="Job compatibility" aside={match && <Tag tone="blue">{match.band}</Tag>}>
          {match ? (
            <div className="row" style={{ gap: 20 }}>
              <ScoreRing score={match.score} label="/ 100" />
              <div className="stack" style={{ flex: 1, gap: 8 }}>
                <span className="small muted">{match.required_skill_count} required · {match.preferred_skill_count} preferred skills extracted</span>
                {missingRequired.length > 0 ? (
                  <div className="row">{missingRequired.slice(0, 6).map((s) => <Tag key={s.skill} tone="red">{s.skill}</Tag>)}</div>
                ) : (
                  <span className="small" style={{ color: "var(--green)" }}>All required skills present</span>
                )}
                <button className="btn small" onClick={() => goTo("match")}>Requirement-level evidence →</button>
              </div>
            </div>
          ) : (
            <p className="muted">Add a job description to compute job-specific compatibility, skill gaps and semantic requirement matching.</p>
          )}
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Predicted role" aside={<Tag>{role.model}</Tag>}>
          <div className="stack" style={{ gap: 10 }}>
            {role.predictions.map((p) => (
              <div key={p.role}>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span style={{ fontWeight: p === topRole ? 700 : 400 }}>{p.role}</span>
                  <span className="mono small">{(p.probability * 100).toFixed(0)}%</span>
                </div>
                <Bar value={p.probability * 100} color="var(--accent)" />
              </div>
            ))}
            {role.supporting_terms.length > 0 && (
              <div className="small muted">Top contributing terms: {role.supporting_terms.map((t) => <code key={t} className="mono"> {t}</code>)}</div>
            )}
            <p className="small faint">{role.note}</p>
          </div>
        </Card>

        <Card title="Skill evidence">
          <div className="row" style={{ gap: 24, marginBottom: 12 }}>
            <div><div className="big-number" style={{ color: "var(--green)" }}>{skills.demonstrated_count}</div><div className="small muted">demonstrated in projects / experience</div></div>
            <div><div className="big-number" style={{ color: "var(--amber)" }}>{skills.listed_only_count}</div><div className="small muted">listed only</div></div>
          </div>
          <div className="row">
            {skills.items.slice(0, 14).map((s) => <Tag key={s.name} tone={s.level === "demonstrated" ? "green" : "amber"}>{s.name}</Tag>)}
          </div>
        </Card>
      </div>
    </div>
  );
}
