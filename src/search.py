import math
from dataclasses import dataclass, field
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import Query, classify_option, normalize, EXTRA_CUES
from src.index import Index, OptionLocation, OptionKey
from src.loader import Dish


@dataclass
class Result:
    restaurant: str
    name: str
    dish_id: str
    additions: list[str]
    removals: list[str]

    def __repr__(self) -> str:
        lines = [f"{self.restaurant} | {self.name}"]
        lines += [f"  + {item}" for item in self.additions]
        lines += [f"  - {item}" for item in self.removals]
        return "\n".join(lines)


@dataclass
class OptionMatch:
    key: OptionKey
    location: OptionLocation
    remaining_toks: int


@dataclass
class ModEval:
    """how one side of a query (additions or removals) fits a single dish"""
    rank: tuple[int, ...]
    matched: list[OptionMatch]
    mentioned: list[OptionKey] = field(default_factory=list)

    def labels(self, dish: Dish) -> list[str]:
        return [
            *[f"{' '.join(sorted(k))} (mentioned in dish!)" for k in self.mentioned],
            *[option_name(dish, m.location) for m in self.matched],
        ]


@dataclass
class _ScoredDish:
    doc_id: str
    bm25_score: float
    adds: ModEval
    rems: ModEval


def bm25(query_tokens: list[str], index: Index,
         saturation: float = 1.2, length_influence: float = 0.75):
    total_docs = len(index.doc_info)
    scores: dict[str, float] = {}

    for token in set(query_tokens):
        postings = index.dish_postings.get(token)
        if not postings:
            continue
        n = len(postings)
        idf = math.log(1 + (total_docs - n + 0.5) / (n + 0.5))

        for doc_id, tf in postings.items():
            length = index.doc_info[doc_id].length
            norm = 1 - length_influence + length_influence * length / index.avgdl
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (saturation + 1) \
                / (tf + saturation * norm)

    return sorted(scores.items(), key=lambda pair: -pair[1])


def is_option_in_dish_content(doc_id: str, key: OptionKey, index: Index) -> bool:
    return all(doc_id in index.dish_postings.get(tok, ()) for tok in key)


def dish_ids_by_any_option(
    index: Index,
    add_keys: list[OptionKey],
    rem_keys: list[OptionKey]
) -> set[str]:
    dish_ids: set[str] = set()

    for key in rem_keys:
        dish_ids.update(index.removals.matching_dishes(key))

    for key in add_keys:
        dish_ids.update(index.additions.matching_dishes(key))

    return dish_ids


def match_opt(
    options: dict[OptionKey, OptionLocation],
    q_key: OptionKey,
) -> OptionMatch | None:
    """the most specific option this dish offers for the requested key"""
    if not q_key:
        return None
    best = min((key for key in options if q_key <= key), key=len, default=None)
    if best is None:
        return None
    # for: q="tomato", dish="tomato sauce", delta = 2 - 1 = 1. lower is better
    return OptionMatch(best, options[best], len(best) - len(q_key))


def option_name(dish: Dish, location: OptionLocation) -> str:
    group_id, option_id = location
    return dish.option_groups[group_id].options[option_id].name


GENERIC_BRAND_WORDS = {
    "ravintola", "restaurant", "restaurang", "cafe", "pizzeria",
    "pizza", "sushi", "burger", "grill", "kebab", "thai",
    "bar", "pub", "r", "the", "la", "da",
}


def chain_key(restaurant: str) -> str:
    tokens = normalize(restaurant).split()
    if not tokens:
        return restaurant
    if tokens[0] in GENERIC_BRAND_WORDS:
        return " ".join(tokens[:2])
    return tokens[0]


Candidate = tuple[str, float]  # (dish_id, score) pair


def eval_adds(
    doc_id: str,
    options: dict[OptionKey, OptionLocation],
    q_adds: list[tuple[OptionKey, bool]],
    index: Index,
) -> ModEval:
    """content first unless explicitly asked for extra, then add-on option"""
    matched: list[OptionMatch] = []
    content: list[OptionKey] = []
    missing = 0

    for key, is_extra in q_adds:
        if not is_extra and is_option_in_dish_content(doc_id, key, index):
            content.append(key)
        elif m := match_opt(options, key):
            matched.append(m)
        else:
            missing += 1

    rank = (missing, len(matched), sum(m.remaining_toks for m in matched))
    return ModEval(rank, matched, content)


def eval_rems(
    doc_id: str,
    options: dict[OptionKey, OptionLocation],
    q_rems: list[OptionKey],
    index: Index,
) -> ModEval | None:
    """real removal option first, then a dish that never mentions it."""
    matched: list[OptionMatch] = []

    for key in q_rems:
        if m := match_opt(options, key):  # found a removal
            matched.append(m)
        # mentioned but can't remove
        elif is_option_in_dish_content(doc_id, key, index):
            return None

    rank = (-len(matched), sum(m.remaining_toks for m in matched))
    return ModEval(rank, matched)


def get_scored_dishes(query: Query, index: Index):
    def create_opt_key(text: str) -> OptionKey:
        return set(classify_option(text)[2]) or None

    q_adds: list[tuple[OptionKey, bool]] = []
    for a in query.additions:
        if k := create_opt_key(a):
            q_adds.append((k, a.split()[0] in EXTRA_CUES))

    q_rems = [k for r in query.removals if (k := create_opt_key(r))]

    candidates: list[Candidate] = []
    if query.subject:
        candidates = bm25(query.subject, index)
    else:
        candidates = [
            (doc_id, 0.0)
            for doc_id in dish_ids_by_any_option(
                index, [k for k, _ in q_adds], q_rems
            )
        ]

    scored: list[_ScoredDish] = []
    for doc_id, bm25_score in candidates:
        info = index.doc_info[doc_id]
        if (rems := eval_rems(doc_id, info.removals, q_rems, index)) is None:
            continue
        adds = eval_adds(doc_id, info.additions, q_adds, index)
        scored.append(_ScoredDish(doc_id, bm25_score, adds, rems))

    scored.sort(key=lambda d: (d.rems.rank, d.adds.rank, -d.bm25_score))
    return scored


def search(
    dish_map: dict[str, Dish],
    index: Index,
    query: Query,
    limit: int = 10,
) -> list[Result]:
    score_dishes = get_scored_dishes(query, index)
    results: list[Result] = []
    seen_chains = set()
    for item in score_dishes:
        dish = dish_map.get(item.doc_id)

        # we dedup same-chain items for a nicer presentation
        chain = chain_key(dish.restaurant)
        if chain in seen_chains:
            continue
        seen_chains.add(chain)

        results.append(
            Result(
                restaurant=dish.restaurant,
                name=dish.name,
                dish_id=dish.id,
                additions=item.adds.labels(dish),
                removals=item.rems.labels(dish),
            )
        )
        if len(results) >= limit:
            break

    return results
