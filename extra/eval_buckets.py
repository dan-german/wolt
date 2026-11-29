"eval classify_option's bucket against gemini labels"

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analyzer import classify_option, tokenize  # noqa: E402

from extra.metrics import (
    BUCKETS,
    INDEXED_BUCKETS,
    bucket_metrics,
    column_total,
    safe_div,
)  # noqa: E402

from extra.paths import LABELS_PATH  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=LABELS_PATH)
    parser.add_argument("--include-size", action="store_true")
    return parser.parse_args()


def load_groups(path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# --- evaluation -------------------------------------------------------------
def evaluate(groups: list[dict], include_size: bool):
    """
    classify every option; return (confusion, errors, used, size_skipped).
    confusion maps (expected_bucket, classified_bucket) -> count.
    """
    confusion = Counter()
    errors = []
    used_groups = 0
    size_skipped = 0

    for group in groups:
        if "size" in tokenize(group["group"]) and not include_size:
            size_skipped += 1
            continue

        used_groups += 1
        for option, label in zip(group["options"], group["labels"]):
            bucket, _, _ = classify_option(
                option["name"],
                group["group"],
                group.get("type", ""),
                group.get("min", 0),
            )
            classified_bucket = bucket.name.lower()
            expected_bucket = label["bucket"]
            confusion[(expected_bucket, classified_bucket)] += 1

            if expected_bucket != classified_bucket:
                errors.append({
                    "group": group["group"],
                    "value": option["name"],
                    "price": option["price"],
                    "expected": expected_bucket,
                    "classified": classified_bucket,
                })

    return confusion, errors, used_groups, size_skipped


def print_summary(used_groups: int, total: int, size_skipped: int) -> None:
    print("BUCKET EVALUATION")
    print(f"  groups:        {used_groups:,}")
    print(f"  values:        {total:,}")
    print(f"  size skipped:  {size_skipped:,}")


def print_confusion_matrix(confusion: Counter) -> None:
    print("\nCONFUSION MATRIX (rows = label, columns = classifier)")
    print(f"{'':<12}" + "".join(f"{b:>12}" for b in BUCKETS))
    for expected in BUCKETS:
        cells = "".join(
            f"{confusion[(expected, classified)]:>12,}"
            for classified in BUCKETS)
        print(f"{expected:<12}{cells}")


def print_accuracy(confusion: Counter, total: int) -> None:
    correct = sum(confusion[(b, b)] for b in BUCKETS)
    print(f"\naccuracy: {correct / total:.4f}")


def print_per_bucket(confusion: Counter) -> None:
    print("\nPER BUCKET")
    for bucket in BUCKETS:
        m = bucket_metrics(confusion, bucket)
        print(f"  {bucket:<10} "
              f"precision {m['precision']:.4f}  "
              f"recall {m['recall']:.4f}  "
              f"f1 {m['f1']:.4f}  "
              f"(tp={m['tp']:,}, fp={m['fp']:,}, fn={m['fn']:,})")


def print_false_index_rate(confusion: Counter) -> None:
    """share of 'addition'/'removal' predictions that were wrong"""
    indexed = sum(column_total(confusion, b) for b in INDEXED_BUCKETS)
    correct = sum(confusion[(b, b)] for b in INDEXED_BUCKETS)
    false_indexed = indexed - correct
    rate = safe_div(false_indexed, indexed)
    print(f"\nfalse-index rate: {false_indexed:,} / {indexed:,} = {rate:.4f}")


def print_false_positives(errors: list[dict]) -> None:
    for kind in INDEXED_BUCKETS:
        rows = [e for e in errors if e["classified"] == kind]
        print(f"\nFALSE {kind.upper()}S ({len(rows):,})")
        for e in rows:
            print(f"  {e['group']!r} -> {e['value']!r} "
                  f"(label={e['expected']}, price={e['price']})")


def main() -> None:
    args = parse_args()
    groups = load_groups(args.input)
    confusion, errors, used_groups, size_skipped = evaluate(
        groups, args.include_size)

    total = sum(confusion.values())
    if not total:
        raise SystemExit("no values selected")

    print_summary(used_groups, total, size_skipped)
    print_confusion_matrix(confusion)
    print_accuracy(confusion, total)
    print_per_bucket(confusion)
    print_false_index_rate(confusion)
    print_false_positives(errors)


if __name__ == "__main__":
    main()
