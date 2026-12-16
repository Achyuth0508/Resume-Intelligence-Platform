import { useState } from "react";
import { InsightsPanel, InterviewPanel } from "./AiPanels";
import JobMatchPanel from "./JobMatchPanel";
import Overview from "./Overview";
import QualityPanel from "./QualityPanel";
import SkillsPanel from "./SkillsPanel";

export default function Dashboard({ result, onReset }) {
  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "skills", label: "Skills", count: result.skills.items.length },
    { id: "match", label: "Job match", count: result.job_match ? `${Math.round(result.job_match.score)}` : null },
    { id: "quality", label: "Resume quality", count: result.quality.weak_bullets.length || null },
    { id: "interview", label: "Interview prep", count: result.interview_questions.length + result.llm.interview_questions.length },
    { id: "insights", label: "AI insights" },
  ];
  const [active, setActive] = useState("overview");

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 18 }}>
        <div>
          <h2 style={{ fontSize: 22 }}>Analysis report</h2>
          <p className="small faint">
            {result.resume.word_count} words · sections: {result.resume.sections_found.join(", ") || "none detected"} · {result.meta.processing_ms} ms
          </p>
        </div>
        <button className="btn" onClick={onReset}>← Analyze another</button>
      </div>

      <nav className="tabs" role="tablist">
        {tabs.map((tab) => (
          <button key={tab.id} role="tab" aria-selected={active === tab.id} className={`tab ${active === tab.id ? "active" : ""}`} onClick={() => setActive(tab.id)}>
            {tab.label}
            {tab.count ? <span className="count">{tab.count}</span> : null}
          </button>
        ))}
      </nav>

      {active === "overview" && <Overview result={result} goTo={setActive} />}
      {active === "skills" && <SkillsPanel skills={result.skills} />}
      {active === "match" && <JobMatchPanel match={result.job_match} />}
      {active === "quality" && <QualityPanel quality={result.quality} />}
      {active === "interview" && <InterviewPanel templates={result.interview_questions} llm={result.llm} />}
      {active === "insights" && <InsightsPanel llm={result.llm} />}

      <p className="small faint" style={{ marginTop: 28 }}>{result.meta.disclaimer}</p>
    </div>
  );
}
