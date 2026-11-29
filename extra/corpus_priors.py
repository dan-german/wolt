import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import loader  # noqa: E402
from src.analyzer import Bucket, classify_option  # noqa: E402

TARGETS = ("onion", "onions", "cola", "lettuce", "water")


def main() -> None:
    counts = {target: Counter() for target in TARGETS}

    for dish in loader.load_dishes().values():
        for group in dish.option_groups.values():
            for option in group.options.values():
                bucket, _, key_tokens = classify_option(
                    option.name, group.name, group.type, group.min
                )
                if bucket is Bucket.NEITHER:
                    continue

                for target in TARGETS:
                    if target in key_tokens:
                        counts[target][bucket] += 1

    print(f"{'token':10} {'ADDITION':>10} {'REMOVAL':>10}")
    for target in TARGETS:
        print(
            f"{target:10}"
            f" {counts[target][Bucket.ADDITION]:10,}"
            f" {counts[target][Bucket.REMOVAL]:10,}"
        )


if __name__ == "__main__":
    main()
