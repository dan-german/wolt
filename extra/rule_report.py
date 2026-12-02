import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.analyzer as analyzer
from src.analyzer import Bucket, strip_quantities, tokenize

from extra.metrics import score_confusion
from extra.records import (
    GroupRecord,
    OptionRecord,
    is_size_group,
    load_labels,
)


def classify_v0(_: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v0: classify by the first token of the option value.

    no / without / remove -> removal
    otherwise             -> addition

    no group context and no NEITHER predictions, so default is ADDITION
    """
    tokens = tokenize(option.name)
    if tokens and tokens[0] in analyzer.REMOVAL_PREFIX:
        return Bucket.REMOVAL
    return Bucket.ADDITION


def classify_v1(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v1: v0 plus an explicit removal-group fallback.

    if v0 returns addition but the group name starts with a removal marker,
    return removal. The current check uses REMOVAL_PREFIX, so it also includes
    groups starting with "no".

    example:
        group "remove" -> "avocado" -> removal
    """
    bucket = classify_v0(group, option)
    if bucket is Bucket.ADDITION:
        group_tokens = tokenize(group.name)
        if group_tokens and group_tokens[0] in analyzer.REMOVAL_PREFIX:
            return Bucket.REMOVAL
    return bucket


def classify_v2(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v2: v1 plus skipping no-target responses.

    return NEITHER when the value:
    - has no tokens,
    - consists only of response tokens (thanks, please, ok, yes, no, etc...),
    - or is only a bare removal marker such as "without"
    """
    tokens = tokenize(option.name)

    if not tokens or set(tokens) <= analyzer.RESPONSE_TOKENS:
        return Bucket.NEITHER

    if tokens[0] in analyzer.REMOVAL_PREFIX and not tokens[1:]:
        return Bucket.NEITHER

    return classify_v1(group, option)


def classify_v3(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v3: v2 plus mandatory declines.

    "no x" in a required group declines the group's own offer ("no drink",
    "no dip") and is NEITHER. "without x" stays REMOVAL, because it names an
    ingredient the dish normally includes ("without milk", "without cheese").
    a 1 line check that can reliably distinguish "up-sell/offer" groups from 
    "ingredient removal" groups.
    """
    bucket = classify_v2(group, option)
    if bucket is not Bucket.REMOVAL:
        return bucket
    tokens = tokenize(option.name)
    if group.min >= 1 and tokens[0] == "no":
        return Bucket.NEITHER
    return bucket


# this is good enough for now, the rest are overly complex.
def classify_v4(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v4: v3 plus quantity-only skipping.

    strip quantity and size expressions before classification. If nothing
    remains, return NEITHER. Otherwise continue with v3.
    """
    if not tokenize(strip_quantities(option.name)):
        return Bucket.NEITHER

    return classify_v3(group, option)


GENERIC_VALUES = {
    "normal", "standard", "plain", "nothing", "none", "regular", "default",
    "well", "mild", "small", "medium", "large", "hello", "aside", "weather",
    "cutting",
}
GENERIC_PHRASES = {
    "no product", "no option", "no need", "check comment", "sauce separately",
    "sauce for the dish", "cheese is ok", "i warmly wish",
    "not warmly welcomed", "anything else",
}


def classify_v5(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v5: v4 plus affirmative answers.

    if v4 returns NEITHER, the value starts with a positive response
    (yes/ok/okay) in a required group (min >= 1), return ADDITION. this
    resolves the bucket only; the addition key would come from the group
    target.
    """
    bucket = classify_v4(group, option)
    tokens = tokenize(option.name)

    if (
        bucket is Bucket.NEITHER
        and tokens
        and tokens[0] in analyzer.POSITIVE_RESPONSE_TOKENS
        and group.min >= 1
    ):
        return Bucket.ADDITION

    return bucket


def is_generic(name: str) -> bool:
    """return True for values that are generic defaults or no-target phrases"""
    tokens = tokenize(name)
    return (
        (len(tokens) == 1 and tokens[0] in GENERIC_VALUES)
        or " ".join(tokens) in GENERIC_PHRASES
    )


def is_decline(name: str) -> bool:
    """return True for decline phrases such as "doesn't want dipping" """
    tokens = tokenize(name)
    return "want" in tokens and any(
        token in {"doesn", "don", "dont", "no"} for token in tokens[:3])


def classify_v6(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v6: v5 plus generic/no-target addition skipping.

    if v5 returns ADDITION and the value is a generic default or a decline
    phrase, return NEITHER. generic values are defined by GENERIC_VALUES and
    GENERIC_PHRASES; declines are phrases such as "doesn't want dipping".
    """
    bucket = classify_v5(group, option)
    if bucket is Bucket.ADDITION and (
            is_generic(option.name) or is_decline(option.name)):
        return Bucket.NEITHER
    return bucket


def classify_v7(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v7: v5 plus generic/no-target skipping in any bucket.

    applies the same generic/decline skip as v6 to removals as well. This
    supersedes v6; it starts from v5 and skips any non-NEITHER result
    """
    bucket = classify_v5(group, option)
    if bucket is not Bucket.NEITHER and (
            is_generic(option.name) or is_decline(option.name)):
        return Bucket.NEITHER
    return bucket


def is_count(name: str) -> bool:
    """return True for numeric bit counts such as "8 bits"."""
    tokens = tokenize(name)
    return (
        len(tokens) == 2
        and tokens[0].isdigit()
        and tokens[1] in {"bit", "bits"}
    )


def classify_v8(group: GroupRecord, option: OptionRecord) -> Bucket:
    """
    v8: v7 plus numeric bit-count skipping.

    if the result is indexed and the value is a numeric count ending in
    bit/bits, return NEITHER. this covers counts that strip_quantities does
    not remove
    """
    bucket = classify_v7(group, option)
    if bucket is not Bucket.NEITHER and is_count(option.name):
        return Bucket.NEITHER
    return bucket


WEIGHTS: dict[str, Callable[[GroupRecord], int]] = {
    "definitions": lambda group: 1,
    "items": lambda group: group.unique_items,
    "restaurants": lambda group: group.unique_restaurants,
}


def evaluate(name: str, classify, groups: list[GroupRecord], unit: str = "definitions"):
    """eval one classifier variant and return its bucket metrics."""
    matrix = Counter()
    weight_of = WEIGHTS[unit]

    for group in groups:
        if is_size_group(group):
            continue

        weight = weight_of(group)

        for option, label in zip(group.options, group.labels):
            pred = classify(group, option).name.lower()
            matrix[(label.bucket, pred)] += weight

    scored = score_confusion(matrix)
    return {
        "name": name,
        **scored,
        "total": sum(matrix.values()),
        "false_indexed": (
            scored["metrics"]["addition"]["fp"]
            + scored["metrics"]["removal"]["fp"]
        )
    }


def print_counts(results, title: str, note: str) -> None:
    print(f"\n{title} — COUNTS ({note})")
    header = (
        f"{'variant':<24}"
        f"{'n':>9}"
        f"{'addTP':>9}"
        f"{'addFP':>9}"
        f"{'addFN':>9}"
        f"{'remTP':>9}"
        f"{'remFP':>9}"
        f"{'remFN':>9}"
        f"{'falseIdx':>11}"
    )
    print(header)
    print("-" * len(header))

    for result in results:
        add = result["metrics"]["addition"]
        rem = result["metrics"]["removal"]
        print(
            f"{result['name']:<24}"
            f"{result['total']:>9,}"
            f"{add['tp']:>9,}"
            f"{add['fp']:>9,}"
            f"{add['fn']:>9,}"
            f"{rem['tp']:>9,}"
            f"{rem['fp']:>9,}"
            f"{rem['fn']:>9,}"
            f"{result['false_indexed']:>11,}"
        )


def print_metrics(results, title: str, note: str) -> None:
    print(f"\n{title} — METRICS ({note})")
    header = (
        f"{'variant':<24}"
        f"{'acc':>8}"
        f"{'addP':>8}"
        f"{'addR':>8}"
        f"{'remP':>8}"
        f"{'remR':>8}"
        f"{'false-idx':>11}"
    )
    print(header)
    print("-" * len(header))

    for result in results:
        add = result["metrics"]["addition"]
        rem = result["metrics"]["removal"]
        print(
            f"{result['name']:<24}"
            f"{result['accuracy']:>8.4f}"
            f"{add['precision']:>8.4f}"
            f"{add['recall']:>8.4f}"
            f"{rem['precision']:>8.4f}"
            f"{rem['recall']:>8.4f}"
            f"{result['false_index_rate']:>11.4f}"
        )


if __name__ == "__main__":
    groups = load_labels()

    Variant = tuple[str, Callable[[GroupRecord, OptionRecord], Bucket]]

    VARIANTS: list[Variant] = [
        ("v0 value markers", classify_v0),
        ("v1 group fallback", classify_v1),
        ("v2 no-target", classify_v2),
        ("v3 group declines", classify_v3),
        ("v4 strip quantities", classify_v4),
        ("v5 affirmatives", classify_v5),
        ("v6 generic values", classify_v6),
        ("v7 generic any bucket", classify_v7),
        ("v8 count words", classify_v8),
    ]

    VIEWS = (
        ("PRECISION", "definitions", "one per unique group definition"),
        ("IMPACT", "items", "weighted by unique items"),
        ("BRANDS", "restaurants", "weighted by unique restaurants"),
    )

    for title, unit, note in VIEWS:
        results = [
            evaluate(name, variant, groups, unit)
            for name, variant in VARIANTS
        ]
        print_metrics(results, title, note)
        print_counts(results, title, note)


"""
units    count
l        937
ml       622
cl       491
pcs/pc   529
g        390
cm       248
pieces   93
tk       42
st       33
kpl      33
oz       16
grams    17
kg       12
mm        7
dl        4
gr        3
liters    2
"""
