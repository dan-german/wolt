"""print groups where gemini's bucket differs from classify_option"""

import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import classify_option

from extra.records import GroupRecord, is_size_group, load_labels

VALUE_WIDTH = 44


@dataclass
class Row:
    name: str
    gemini_bucket: str
    classifier_bucket: str

    @property
    def agrees(self) -> bool:
        return self.gemini_bucket == self.classifier_bucket


def build_rows(group: GroupRecord) -> list[Row]:
    rows = []
    for option, label in zip(group.options, group.labels):
        bucket, _key, _ = classify_option(
            option.name, group.name, group.type, group.min)
        rows.append(Row(
            name=option.name,
            gemini_bucket=label.bucket,
            classifier_bucket=bucket.name.lower(),
        ))
    return rows


def print_group(index: int, group: GroupRecord, rows: list[Row]) -> None:
    disagreements = sum(not row.agrees for row in rows)
    print(f"\n[{index}] {group.name}  ({disagreements} disagreements)")
    print(
        f"    {'':2}{'value':<{VALUE_WIDTH}}  "
        f"{'gemini':<10} {'classifier':<10}")
    for row in rows:
        mark = " " if row.agrees else "*"
        short_row_name = textwrap.shorten(
            row.name, width=VALUE_WIDTH, placeholder="...")
        print(
            f"    {mark} {short_row_name:<{VALUE_WIDTH}}  "
            f"{row.gemini_bucket:<10} {row.classifier_bucket:<10}"
        )


def main() -> None:
    labels = load_labels()
    audited = [group for group in labels if not is_size_group(group)]
    mismatched = []
    for group in audited:
        rows = build_rows(group)
        if not all(row.agrees for row in rows):
            mismatched.append((group, rows))

    for index, (group, rows) in enumerate(mismatched, 1):
        print_group(index, group, rows)

    mismatched_values = sum(
        not row.agrees for _, rows in mismatched for row in rows
    )
    print(
        f"\nTOTAL - GROUPS: {len(audited):,} | "
        f"MISMATCHED GROUPS: {len(mismatched):,} | "
        f"MISMATCHED VALUES: {mismatched_values:,}"
    )


if __name__ == "__main__":
    main()
