import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.role_classifier import ARTIFACT_PATH, TFIDF_MODELS, train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and persist the role classifier on the synthetic corpus")
    parser.add_argument("--model", choices=TFIDF_MODELS, default="tfidf_logreg")
    args = parser.parse_args()
    classifier = train_and_save(args.model)
    print(f"Saved {classifier.kind} trained on {classifier.metadata['train_size']} examples to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
