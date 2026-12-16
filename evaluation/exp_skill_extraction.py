from common import DATASETS, load_jsonl, save_result

from app.nlp.skills import get_taxonomy

MODES = {
    "naive": "Case-insensitive substring match on canonical names (original approach)",
    "dictionary": "Word-boundary match on names and aliases, normalised to canonical skills",
    "contextual": "Dictionary + case rules for ambiguous names, section restrictions, overlap resolution and negation/aspiration filtering",
}


def evaluate() -> dict:
    taxonomy = get_taxonomy()
    records = load_jsonl(DATASETS / "skill_extraction_eval.jsonl")
    results = {}
    for mode, description in MODES.items():
        tp = fp = fn = 0
        errors = []
        for record in records:
            gold = set(record["gold"])
            predicted = set(taxonomy.extract(record["text"], section=record["section"], mode=mode))
            tp += len(gold & predicted)
            fp += len(predicted - gold)
            fn += len(gold - predicted)
            if predicted != gold and len(errors) < 8:
                errors.append({"text": record["text"], "false_positives": sorted(predicted - gold), "false_negatives": sorted(gold - predicted)})
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results[mode] = {
            "description": description,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "example_errors": errors,
        }
    return {"dataset": "skill_extraction_eval.jsonl", "sentences": len(records), "gold_mentions": sum(len(r["gold"]) for r in records), "metric": "micro-averaged over skill sets per sentence", "results": results}


if __name__ == "__main__":
    output = evaluate()
    save_result("skill_extraction", output)
    for mode, r in output["results"].items():
        print(f"{mode:<11} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")
