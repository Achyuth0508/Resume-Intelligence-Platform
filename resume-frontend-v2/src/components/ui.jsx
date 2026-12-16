export function scoreColor(score) {
  if (score >= 70) return "var(--green)";
  if (score >= 45) return "var(--amber)";
  return "var(--red)";
}

export function Card({ title, aside, children }) {
  return (
    <section className="card">
      {(title || aside) && (
        <div className="card-title">
          <h3>{title}</h3>
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

export function Tag({ tone = "neutral", children, title }) {
  return <span className={`tag ${tone}`} title={title}>{children}</span>;
}

export function Bar({ value, color }) {
  const width = Math.max(0, Math.min(100, value));
  return (
    <div className="bar">
      <div style={{ width: `${width}%`, background: color || scoreColor(value) }} />
    </div>
  );
}

export function ScoreRing({ score, label }) {
  const radius = 50;
  const circumference = 2 * Math.PI * radius;
  const color = scoreColor(score);
  return (
    <div className="score-ring">
      <svg width="120" height="120" viewBox="0 0 120 120">
        <circle cx="60" cy="60" r={radius} fill="none" stroke="var(--surface)" strokeWidth="9" />
        <circle
          cx="60" cy="60" r={radius} fill="none" stroke={color} strokeWidth="9" strokeLinecap="round"
          strokeDasharray={`${(score / 100) * circumference} ${circumference}`} transform="rotate(-90 60 60)"
        />
      </svg>
      <div className="value">
        <div>
          <div className="big-number" style={{ color }}>{Math.round(score)}</div>
          <div className="small faint">{label}</div>
        </div>
      </div>
    </div>
  );
}

const COMPONENT_LABELS = {
  structure: "Structure",
  bullet_impact: "Bullet impact",
  skill_evidence: "Skill evidence",
  project_depth: "Project depth",
  required_skills: "Required skills",
  preferred_skills: "Preferred skills",
  requirement_coverage: "Requirement coverage (semantic)",
};

export function ComponentBreakdown({ components }) {
  return (
    <div>
      {components.map((c) => (
        <div className="component" key={c.name}>
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
            <strong>{COMPONENT_LABELS[c.name] || c.name}</strong>
            <span className="mono small">
              <span style={{ color: scoreColor(c.score) }}>{c.score.toFixed(1)}</span>
              <span className="faint"> × weight {c.weight}</span>
            </span>
          </div>
          <Bar value={c.score} />
          <ul>{c.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
        </div>
      ))}
    </div>
  );
}

export function Empty({ children }) {
  return <div className="empty">{children}</div>;
}
