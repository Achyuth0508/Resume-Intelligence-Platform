from app.ml.skill_ner import SkillSpan, decode_spans, encode_with_labels
from app.pipeline import AnalysisService


class FakeNER:
    def predict(self, texts, min_confidence=0.6, batch_size=32):
        results = []
        for text in texts:
            spans = []
            for term in ("Polars", "FastAPI"):
                index = text.find(term)
                if index >= 0:
                    spans.append(SkillSpan(term, index, index + len(term), 0.95))
            results.append(spans)
        return results


class WordTokenizer:
    def __call__(self, text, return_offsets_mapping=True, truncation=True, max_length=128):
        offsets, ids, cursor = [(0, 0)], [0], 0
        for word in text.split():
            start = text.index(word, cursor)
            offsets.append((start, start + len(word)))
            ids.append(len(ids))
            cursor = start + len(word)
        offsets.append((0, 0))
        ids.append(0)
        return {"input_ids": ids, "offset_mapping": offsets}


def test_bio_labels_align_with_character_spans():
    encoded = encode_with_labels(WordTokenizer(), "Used Apache Spark daily", [[5, 17]])
    assert encoded["labels"] == [-100, 0, 1, 2, 0, -100]


def test_decode_spans_merges_inside_tokens():
    spans = decode_spans([0, 1, 2, 0, 1], [[0, 4], [5, 11], [12, 17], [18, 21], [22, 26]], [1, 0.9, 0.7, 1, 0.8])
    assert [s for s, _ in spans] == [(5, 17), (22, 26)]


def test_discovered_skills_are_additive_and_exclude_taxonomy_matches(test_settings, taxonomy, embedder, role_classifier, sample_resume_text):
    text = sample_resume_text.replace("using sentence-transformers", "using Polars and sentence-transformers")
    plain = AnalysisService(test_settings, taxonomy, lambda: embedder, role_classifier).analyze(text, use_llm=False)
    with_ner = AnalysisService(test_settings, taxonomy, lambda: embedder, role_classifier, skill_ner_factory=FakeNER).analyze(text, use_llm=False)
    assert [d.term for d in with_ner.skills.model_discovered] == ["Polars"]
    assert plain.skills.model_discovered == []
    assert with_ner.quality.score == plain.quality.score
    assert [s.name for s in with_ner.skills.items] == [s.name for s in plain.skills.items]
