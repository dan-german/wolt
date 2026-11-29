import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from extra.corpus_priors import TARGETS  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "tagger" / "data.jsonl"
LABELS = {
    "B-ADDITION": "ADDITION",
    "I-ADDITION": "ADDITION",
    "B-REMOVAL": "REMOVAL",
    "I-REMOVAL": "REMOVAL",
}


def main() -> None:
    counts = {target: Counter() for target in TARGETS}

    with DATA.open(encoding="utf-8") as file:
        for line in file:
            datapoint = json.loads(line)
            for token, label in zip(datapoint["tokens"], datapoint["label"]):
                bucket = LABELS.get(label)
                if bucket and token in counts:
                    counts[token][bucket] += 1

    print(f"{'token':10} {'ADDITION':>10} {'REMOVAL':>10}")
    for target in TARGETS:
        print(
            f"{target:10}"
            f" {counts[target]['ADDITION']:10,}"
            f" {counts[target]['REMOVAL']:10,}"
        )


if __name__ == "__main__":
    main()
