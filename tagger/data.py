"""
create data.jsonl
render query templates with slots from our corpus.
a template is a sequence of segments: Role slots and literal text pieces.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analyzer import Bucket, classify_option, strip_quantities, tokenize, normalize  # noqa: E402
from src.loader import load_dishes  # noqa: E402


class Role(str, Enum):
    SUBJECT = "SUBJECT"
    ADDITION = "ADDITION"
    REMOVAL = "REMOVAL"


BIOS = [
    "O",
    "B-SUBJECT",
    "I-SUBJECT",
    "B-ADDITION",
    "I-ADDITION",
    "B-REMOVAL",
    "I-REMOVAL",
]


S, A, R = Role.SUBJECT, Role.ADDITION, Role.REMOVAL
BUCKET_ROLE = {Bucket.REMOVAL: R, Bucket.ADDITION: A}

SERVICE_WORDS = frozenset({
    "cutlery", "chopsticks", "napkins", "straws", "packaging", "bag",
})
CUES = frozenset({
    "no", "without", "with", "extra", "double", "lots",
    "plus", "minus", "add", "remove", "hold", "skip",
    "leave", "instead", "but", "and", "or", "on", "in", "from", "to",
})
SUBJECT_CUES = frozenset({"with", "and", "or", "no", "without"})

Segment = Role | str
Template = tuple[Segment, ...]

TEMPLATES: tuple[Template, ...] = (
    # removal
    *((S, cue, R) for cue in (
        "with no", "without", "no", "minus", "remove", ", remove", ", no",
    )),
    (S, "no", R, ",", "thanks"),
    (S, "no", R, "please"),
    ("no", R),
    ("no", R, "on my", S),
    ("no", R, "in my", S),
    ("remove the", R, "from my", S),
    ("could you leave the", R, "off my", S),
    ("i dont want", R, "on my", S),
    ("no", R, ",", "please"),
    ("hold the", R),
    ("skip the", R),

    (S, "with", A, ",", "and", A),
    *((S, c1, A, c2, A)
      for c1 in ("with", "with extra", "and", "add", ",")
      for c2 in ("with", "and", "and extra", ",")),
    *((S, c1, A, c2, A, c3, A)
      for c1 in ("with", "with extra", "and", ",")
      for c2 in ("with", "and", "and extra", ",")
      for c3 in ("with", "and", ",")),

    # addition
    *((S, cue, A) for cue in (
        "and", "with", "with extra", "with lots of",
        "with double", "plus", "yes", "add", ", add",
    )),
    (S, ",", "and", A),
    (S, "with", A, "please"),
    (S, "with", A, "on the side"),
    ("add", A, "to my", S),
    ("add", A, "on my", S),
    ("extra", A, "on my", S),

    # mixed
    *((S, c1, R, c2, A)
      for c1 in ("with no", "without", "no", "minus")
      for c2 in ("with", "with extra", "and", "and extra", ",")),
    *((S, c1, R, c2, R)
      for c1 in ("with no", "without", "no", "minus")
      for c2 in ("and", "or", ",")),
    *((S, c1, R, c2, R, c3, R)
      for c1 in ("with no", "without", "no", "minus")
      for c2 in ("and", "or", ",")
      for c3 in ("and", "or", ",")),
    *((S, c1, R, c2, R, c3, A)
      for c1 in ("with no", "without", "no", "minus")
      for c2 in ("and", "or", ",")
      for c3 in ("with", "and", ",")),
    *((S, c1, A, c2, A, c3, R)
      for c1 in ("with", "with extra", "and")
      for c2 in ("and", "and extra", ",")
      for c3 in ("and no", "without", "no")),
    *((S, c1, A, c2, R)
      for c1 in ("with", "with extra", "add", ", add")
      for c2 in (
          "and no", "without", "but no", "but without",
          ", no", ", without", ", remove", "remove",
      )),
    (S, "no", R, ",", R, ",", R),
    (S, "with", A, "and no", R),
    (S, "with no", R, "but", A),
    (S, "with", A, "instead of", R),
    (S, "with", A, "but without", R),
    (S, "with no", R, ",", R),
    (S, "no", R, "no", R),

    # plain orders
    (S,),
    *((lead, S) for lead in ("a", "an", "the",
      "do you have", "can i get", "i want a", "i want")),
    (S, "please"),
)


@dataclass
class Datapoint:
    tokens: list[str]
    label: list[str]

    @classmethod
    def from_dict(cls, data: dict) -> Datapoint:
        return cls(tokens=data["tokens"], label=data["label"])


def clean_name(name: str) -> str:
    """normalize text and drop quantities, pure numbers, and single-letter tokens"""
    toks = normalize(strip_quantities(name)).split()
    return " ".join(t for t in toks if not t.isdigit() and len(t) > 1)


def is_valid_span(text: str, max_len: int, banned: frozenset[str]) -> bool:
    words = text.lower().split()
    return 1 <= len(words) <= max_len and banned.isdisjoint(words)


def build_corpus_pools() -> dict[Role, list[str]]:
    """build sorted, deduplicated candidate pools per role from the dish corpus"""
    pools: dict[Role, set[str]] = {role: set() for role in Role}

    for dish in load_dishes("all").values():
        subject = clean_name(dish.name)
        if is_valid_span(subject, max_len=4, banned=SERVICE_WORDS | SUBJECT_CUES):
            pools[S].add(subject)

        for group in dish.option_groups.values():
            for option in group.options.values():
                bucket, key, _ = classify_option(
                    option.name, group.name, group.type, group.min
                )
                role = BUCKET_ROLE.get(bucket)
                key = clean_name(key)
                if role and is_valid_span(key, max_len=3, banned=CUES):
                    pools[role].add(key)

    return {role: sorted(values) for role, values in pools.items()}


def bio_tags(count: int, role: Role | None) -> list[str]:
    if role is None:
        return ["O"] * count
    return [f"B-{role.value}", *(f"I-{role.value}" for _ in range(count - 1))]


def render(template: Template, pools: dict[Role, list[str]], rng: random.Random) -> Datapoint:
    datapoint = Datapoint([], [])
    used: set[str] = set()

    for seg in template:
        if isinstance(seg, Role):
            candidates = [v for v in pools[seg] if v not in used] or pools[seg]
            value = rng.choice(candidates)
            used.add(value)
            seg_tokens = value.split()
            role: Role | None = seg
        else:
            seg_tokens = tokenize(seg, punctuation=True)
            role = None

        datapoint.tokens.extend(seg_tokens)
        datapoint.label.extend(bio_tags(len(seg_tokens), role))

    return datapoint


def modifier_spans(datapoint: Datapoint) -> list[tuple[str, str]]:
    """return (role, value) for every addition/removal span in a datapoint"""
    spans = []
    role = None
    buffer = []

    for token, label in zip(
        datapoint.tokens + [""],
        datapoint.label + ["O"],
    ):
        if label.startswith("I-") and label[2:] == role:
            buffer.append(token)
            continue

        if role in ("ADDITION", "REMOVAL"):
            spans.append((role, " ".join(buffer)))

        role = label[2:] if label != "O" else None
        buffer = [token] if label != "O" else []

    return spans


def print_modifier_report(
    additions: Counter,
    removals: Counter,
    limit: int = 40,
) -> None:
    total_add = sum(additions.values())
    total_rem = sum(removals.values())
    both = len(set(additions) & set(removals))

    print(
        f"\nmodifier spans: {total_add + total_rem:,}"
        f" (addition {total_add:,}, removal {total_rem:,})"
    )
    print(
        f"unique options: addition {len(additions):,},"
        f" removal {len(removals):,}, both {both:,}"
    )

    for title, counts in (
        ("most-used addition options", additions),
        ("most-used removal options", removals),
    ):
        print(f"\n{title}")
        print(f"{'option':30} {'add':>7} {'rem':>7} {'add%':>7}")
        for value, _ in counts.most_common(limit):
            add = additions[value]
            rem = removals[value]
            print(
                f"{value[:30]:30} {add:7,} {rem:7,}"
                f" {add / (add + rem):7.1%}"
            )


if __name__ == "__main__":
    pools = build_corpus_pools()
    rng = random.Random(42)
    out_path = Path(__file__).resolve().parent / "data.jsonl"
    additions = Counter()
    removals = Counter()

    with out_path.open("w", encoding="utf-8") as f:
        for _ in range(30_000):
            dp = render(rng.choice(TEMPLATES), pools, rng)
            for role, value in modifier_spans(dp):
                if role == "ADDITION":
                    additions[value] += 1
                else:
                    removals[value] += 1
            f.write(json.dumps(asdict(dp)) + "\n")

    print_modifier_report(additions, removals)
