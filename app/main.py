import argparse
import json
import sys
from pathlib import Path

from app.config import settings
from app.nlp.pdf_extraction import extract_text_from_pdf
from app.pipeline import AnalysisService


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume Intelligence Platform command-line analysis")
    parser.add_argument("--resume", required=True, type=Path, help="Path to a resume PDF or .txt file")
    parser.add_argument("--jd", type=Path, default=None, help="Path to a job description text file")
    parser.add_argument("--no-llm", action="store_true", help="Skip Gemini insights")
    parser.add_argument("--json", action="store_true", help="Print the full JSON report")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.resume.suffix.lower() == ".pdf":
        text = extract_text_from_pdf(str(args.resume), settings.max_pdf_pages)
    else:
        text = args.resume.read_text(encoding="utf-8")
    jd_text = args.jd.read_text(encoding="utf-8") if args.jd else None

    report = AnalysisService(settings).analyze(text, jd_text, use_llm=not args.no_llm)
    if args.json:
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
        return

    print(f"Resume quality score: {report.quality.score}/100")
    for component in report.quality.components:
        print(f"  {component.name:<16} {component.score:>5.1f}  x{component.weight:.2f}")
    top = report.role.predictions[0]
    print(f"Predicted role: {top.role} ({top.probability:.2f}); evidence terms: {', '.join(report.role.supporting_terms)}")
    demonstrated = [s.name for s in report.skills.items if s.level == "demonstrated"]
    print(f"Demonstrated skills ({len(demonstrated)}): {', '.join(demonstrated)}")
    if report.job_match:
        print(f"Job compatibility: {report.job_match.score}/100 ({report.job_match.band})")
        gaps = [s.skill for s in report.job_match.skills if s.status == "missing"]
        print(f"Missing job skills: {', '.join(gaps) or 'none'}")
    print(f"LLM insights: {report.llm.status}")


if __name__ == "__main__":
    main()
