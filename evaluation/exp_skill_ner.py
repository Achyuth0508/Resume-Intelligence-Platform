import json
import warnings

from common import DATASETS, load_jsonl, save_result

from app.ml.skill_ner import SkillNER
from app.nlp.skills import get_taxonomy

warnings.filterwarnings("ignore")
NER_DIR = DATASETS / "skill_ner"


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def rule_spans(taxonomy, text: str) -> set[tuple[int, int]]:
    return {(m.start, m.end) for m in taxonomy.find_mentions(text, "projects")}


def span_eval(records: list[dict], predictions: list[set], extra_terms: set[str]) -> dict:
    tp = fp = fn = 0
    extra_tp = extra_total = 0
    for record, predicted in zip(records, predictions):
        gold = {tuple(s) for s in record["spans"]}
        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        for span in gold:
            if record["text"][span[0]:span[1]] in extra_terms:
                extra_total += 1
                extra_tp += span in predicted
    result = prf(tp, fp, fn)
    if extra_total:
        result["recall_on_skills_outside_taxonomy"] = round(extra_tp / extra_total, 4)
        result["skills_outside_taxonomy"] = extra_total
    return result


def canonical(taxonomy, text: str) -> str:
    return taxonomy.lookup(text) or text.strip()


def evaluate() -> dict:
    taxonomy = get_taxonomy()
    ner = SkillNER()
    meta = json.loads((NER_DIR / "meta.json").read_text(encoding="utf-8"))
    extras = set(meta["extra_test_skills"])

    span_results = {}
    for name in ("test_seen_skills", "test_unseen_skills"):
        records = load_jsonl(NER_DIR / f"{name}.jsonl")
        texts = [r["text"] for r in records]
        ner_spans = [{(s.start, s.end) for s in spans} for spans in ner.predict(texts, min_confidence=0.0)]
        rules = [rule_spans(taxonomy, t) for t in texts]
        hybrid = [r | {s for s in n if not any(s[0] < e and b < s[1] for b, e in r)} for r, n in zip(rules, ner_spans)]
        span_results[name] = {
            "size": len(records),
            "rules": span_eval(records, rules, extras),
            "ner": span_eval(records, ner_spans, extras),
            "hybrid": span_eval(records, hybrid, extras),
        }

    handwritten = load_jsonl(DATASETS / "skill_extraction_eval.jsonl")
    counts = {m: [0, 0, 0] for m in ("rules", "ner", "hybrid")}
    examples = []
    ner_predictions = ner.predict([r["text"] for r in handwritten], min_confidence=0.0)
    for record, spans in zip(handwritten, ner_predictions):
        gold = set(record["gold"])
        rules = set(taxonomy.extract(record["text"], section=record["section"]))
        rule_mentions = taxonomy.find_mentions(record["text"], record["section"])
        ner_set = {canonical(taxonomy, s.text) for s in spans}
        extra = {
            canonical(taxonomy, s.text)
            for s in spans
            if not any(s.start < m.end and m.start < s.end for m in rule_mentions)
        }
        hybrid = rules | extra
        for method, predicted in (("rules", rules), ("ner", ner_set), ("hybrid", hybrid)):
            counts[method][0] += len(predicted & gold)
            counts[method][1] += len(predicted - gold)
            counts[method][2] += len(gold - predicted)
        if ner_set != gold and len(examples) < 10:
            examples.append({"text": record["text"], "gold": sorted(gold), "ner": sorted(ner_set), "rules": sorted(rules)})

    return {
        "model": "distilbert-base-cased fine-tuned for BIO skill tagging",
        "training_report": json.loads((ner_dir_report()).read_text(encoding="utf-8")),
        "span_level_synthetic": span_results,
        "handwritten_canonical": {
            "size": len(handwritten),
            "note": "NER spans are normalised to canonical names via the taxonomy; spans outside the taxonomy count as false positives here because gold labels only contain taxonomy skills. NER has no negation handling.",
            **{m: prf(*c) for m, c in counts.items()},
            "ner_disagreements": examples,
        },
    }


def ner_dir_report():
    from app.ml.skill_ner import MODEL_DIR

    return MODEL_DIR / "training_report.json"


if __name__ == "__main__":
    output = evaluate()
    save_result("skill_ner", output)
    for name, result in output["span_level_synthetic"].items():
        print(name)
        for method in ("rules", "ner", "hybrid"):
            print(f"  {method:<7}", result[method])
    print("handwritten (canonical)")
    for method in ("rules", "ner", "hybrid"):
        print(f"  {method:<7}", output["handwritten_canonical"][method])
    for e in output["handwritten_canonical"]["ner_disagreements"]:
        print("  ", e)
