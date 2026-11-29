import math
from dataclasses import dataclass
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import Query, classify_option, normalize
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
    extra_toks: int


@dataclass
class _ScoredDish:
    missing_rems: int
    extra_rems: int
    missing_adds: int
    extra_adds: int
    bm25_score: float
    doc_id: str
    matched_adds: list[OptionMatch]
    matched_rems: list[OptionMatch]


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


def dish_ids_by_any_option(index: Index, add_keys: list[OptionKey], rem_keys: list[OptionKey]) -> set[str]:
    dish_ids: set[str] = set()

    for key in rem_keys:
        dish_ids.update(index.removals.matching_dishes(key))

    for key in add_keys:
        dish_ids.update(index.additions.matching_dishes(key))

    return dish_ids


def match_opts(
    option_location_map: dict[OptionKey, OptionLocation],
    query_option_keys: list[OptionKey],
) -> list[OptionMatch]:
    """returns one (key, location) per requested modifier the dish offers"""
    matched = []

    for q_option_key in query_option_keys:
        if not q_option_key:
            continue
        min_subset_opt_key_in_dish = min(
            (key for key in option_location_map if q_option_key <= key),
            key=len,
            default=None
        )
        if min_subset_opt_key_in_dish:
            # for: q="tomato", dish="tomato suace", delta = 2 - 1 = 1. lower is better
            extra = len(min_subset_opt_key_in_dish) - len(q_option_key)
            matched.append(OptionMatch(min_subset_opt_key_in_dish,
                           option_location_map[min_subset_opt_key_in_dish], extra))
    return matched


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


def get_scored_dishes(query: Query, index: Index):
    def create_opt_key(text: str) -> OptionKey:
        # Same builder as build_index: do not re-tokenize ad hoc here.
        _, _, key_tokens = classify_option(text)
        return set(key_tokens) or None

    q_add_keys = [k for a in query.additions if (k := create_opt_key(a))]
    q_rem_keys = [k for r in query.removals if (k := create_opt_key(r))]

    candidates: list[Candidate] = []
    if query.subject:
        candidates = bm25(query.subject, index)
    else:
        candidates = [
            (doc_id, 0.0)
            for doc_id in dish_ids_by_any_option(index, q_add_keys, q_rem_keys)
        ]

    scored: list[_ScoredDish] = []

    for doc_id, bm25_score in candidates:
        dish_info = index.doc_info[doc_id]
        matched_adds = match_opts(dish_info.additions, q_add_keys)
        matched_rems = match_opts(dish_info.removals, q_rem_keys)
        missing_rem_count = len(q_rem_keys) - len(matched_rems)
        missing_add_count = len(q_add_keys) - len(matched_adds)
        extra_rem_toks = sum(m.extra_toks for m in matched_rems)
        extra_add_toks = sum(m.extra_toks for m in matched_adds)
        scored_dish = _ScoredDish(
            missing_rem_count,
            extra_rem_toks,
            missing_add_count,
            extra_add_toks,
            bm25_score,
            doc_id,
            matched_adds,
            matched_rems
        )
        scored.append(scored_dish)

    scored.sort(
        key=lambda item: (item.missing_rems, item.extra_rems,
                          item.missing_adds, item.extra_adds,
                          -item.bm25_score)
    )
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
                additions=[option_name(dish, m.location)
                           for m in item.matched_adds],
                removals=[option_name(dish, m.location)
                          for m in item.matched_rems],
            )
        )
        if len(results) >= limit:
            break

    return results
