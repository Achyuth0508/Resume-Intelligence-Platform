---
language: en
library_name: transformers
pipeline_tag: token-classification
base_model: distilbert-base-cased
tags:
- ner
- resume
- skills
---

# Resume skill NER (DistilBERT)

`distilbert-base-cased` fine-tuned for BIO token classification (`O`, `B-SKILL`, `I-SKILL`) to tag technical skills and tools in resume sentences.

It is used by the [Resume Intelligence Platform](https://github.com/Achyuth0508/Resume-Intelligence-Platform) to surface tools that are missing from its curated skill taxonomy. It does not affect any score there.

## Training
- Data: 4,000 synthetic resume-style sentences. Gold spans are known by construction, not produced by a rule-based extractor.
- 3 epochs, batch size 32, learning rate 5e-5, on CPU.

## Evaluation (span-level F1)

| Test set | Rules | This model |
|---|---|---|
| Seen skills, unseen sentence templates | 1.000 | 0.875 |
| Unseen skills (30 tools never shown in training) | 0.545 | 0.864 |
| 40 hand-written sentences | 0.964 | 0.720 |

## Limitations
- Trained on synthetic sentences only.
- Span boundaries can be loose, for example "Redis caching" instead of "Redis".
- No negation handling: "no experience with Kubernetes" is still tagged.
