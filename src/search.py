import math
from dataclasses import dataclass, field
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import Query, classify_option, normalize, EXTRA_CUES
from src.index import Index, OptionKey, DishID, OptionInvertedIndex, OptionDisplayNames
from src.loader import Dish


@dataclass
class Result:
    restaurant: str
    name: str
    dish_id: DishID
    additions: list[str]
    removals: list[str]

    def __repr__(self) -> str:
        lines = [f"{self.restaurant} | {self.name}"]
        lines += [f"  + {item}" for item in self.additions]
        lines += [f"  - {item}" for item in self.removals]
        return "\n".join(lines)


@dataclass
class OptionMatch:
    display_name: str

    # this means "how many tokens are redundant".
    # for query "tomato", "tomato sauce" results in 1 leftover toks.
    # we rank these lower than when there are 0 leftover toks.
    leftover_toks: int


@dataclass
class ModEvaluation:
    penalties: tuple[int, ...]
    addons: list[OptionMatch]
    included: list[OptionKey] = field(default_factory=list)

    def labels(self) -> list[str]:
        return [
            *[f"{' '.join(sorted(k))} (mentioned in dish!)" for k in self.included],
            *[m.display_name for m in self.addons],
        ]


@dataclass
class _ScoredDish:
    doc_id: DishID
    bm25_score: float
    adds: ModEvaluation
    rems: ModEvaluation


def bm25(query_tokens: list[str], index: Index,
         saturation: float = 1.2, length_influence: float = 0.75):
    total_docs = len(index.doc_info)
    scores: dict[DishID, float] = {}

    for token in set(query_tokens):
        postings = index.dish_inverted_index.get(token)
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


def find_dish_ids_by_any_option(
        index: Index,
        add_keys: list[OptionKey],
        rem_keys: list[OptionKey]
) -> set[DishID]:
    def dishes_by_opt_key(option_inverted_index: OptionInvertedIndex, q_opt_key: OptionKey) -> set[DishID]:
        if not q_opt_key:
            return set()
        return {
            dish_id
            for key, dish_ids in option_inverted_index.items()
            if q_opt_key <= key
            for dish_id in dish_ids
        }

    dish_ids: set[DishID] = set()
    for key in rem_keys:
        dish_ids.update(dishes_by_opt_key(index.removals_inverted_index, key))
    for key in add_keys:
        dish_ids.update(dishes_by_opt_key(index.additions_inverted_index, key))
    return dish_ids


def find_option_in_dish(
        dish_options: OptionDisplayNames,
        query_opt_key: OptionKey
) -> OptionMatch | None:
    # when requesting "tomato", returning "tomato sauce" is ok,
    # but we prioritize shorter options.
    if not query_opt_key:
        return None
    best = min((key for key in dish_options if query_opt_key <= key),
               key=len, default=None)
    if best is None:
        return None
    return OptionMatch(dish_options[best], len(best) - len(query_opt_key))


def is_option_in_dish_content(doc_id: DishID, key: OptionKey, index: Index) -> bool:
    return all(doc_id in index.dish_inverted_index.get(tok, ()) for tok in key)


def eval_adds(
    doc_id: DishID,
    dish_options: OptionDisplayNames,
    query_options: list[tuple[OptionKey, bool]],
    index: Index,
) -> ModEvaluation:
    addons: list[OptionMatch] = []
    included: list[OptionKey] = []
    unmatched_count = 0
    not_included_count = 0

    for query_opt, is_extra in query_options:
        is_included = is_option_in_dish_content(doc_id, query_opt, index)
        matching_option = find_option_in_dish(dish_options, query_opt)

        if not is_extra and is_included:
            included.append(query_opt)
            continue

        if matching_option is None:
            unmatched_count += 1
            continue

        addons.append(matching_option)
        if is_included:
            included.append(query_opt)
        else:
            # we penalize when:
            #   1. only an add-on can satisfy our addition request
            #   2. our "extra" addition request target was not already included in the dish
            not_included_count += 1

    penalties = (
        unmatched_count,
        not_included_count,
        sum(m.leftover_toks for m in addons)
    )
    return ModEvaluation(penalties, addons, included)


def eval_rems(
    doc_id: DishID,
    dish_options: OptionDisplayNames,
    q_opts: list[OptionKey],
    index: Index,
) -> ModEvaluation | None:
    matching_removals: list[OptionMatch] = []

    for opt in q_opts:
        # removal found
        if matched_option := find_option_in_dish(dish_options, opt):
            matching_removals.append(matched_option)
        # mentioned but not found
        elif is_option_in_dish_content(doc_id, opt, index):
            return None

    penalties = (-len(matching_removals),
                 sum(m.leftover_toks for m in matching_removals))
    return ModEvaluation(penalties, matching_removals)


def get_scored_dishes(query: Query, index: Index):
    def create_opt_key(text: str) -> OptionKey | None:
        return frozenset(classify_option(text)[2]) or None

    q_adds: list[tuple[OptionKey, bool]] = []
    for a in query.additions:
        if k := create_opt_key(a):
            q_adds.append((k, a.split()[0] in EXTRA_CUES))

    q_rems = [k for r in query.removals if (k := create_opt_key(r))]

    candidates: list[tuple[DishID, float]] = []
    if query.subject:
        candidates = bm25(query.subject, index)
    else:
        candidates = [
            (doc_id, 0.0)
            for doc_id in find_dish_ids_by_any_option(
                index, [k for k, _ in q_adds], q_rems
            )
        ]

    scored_dishes: list[_ScoredDish] = []
    for doc_id, bm25_score in candidates:
        dish_info = index.doc_info[doc_id]
        if (matching_rems := eval_rems(doc_id, dish_info.removals, q_rems, index)) is None:
            continue
        matching_adds = eval_adds(doc_id, dish_info.additions, q_adds, index)
        scored_dishes.append(_ScoredDish(doc_id, bm25_score,
                                         matching_adds, matching_rems))

    scored_dishes.sort(key=lambda d: (
        d.rems.penalties, d.adds.penalties, -d.bm25_score))
    return scored_dishes


def search(
    dish_map: dict[DishID, Dish],
    index: Index,
    query: Query,
    limit: int = 10,
) -> list[Result]:
    GENERIC_BRAND_WORDS = {
        "ravintola", "restaurant", "restaurang", "cafe", "pizzeria",
        "pizza", "sushi", "burger", "grill", "kebab", "thai",
        "bar", "pub", "r", "the", "la", "da",
    }

    def chain_key(restaurant: str) -> str:
        tokens = normalize(restaurant).split()
        if tokens[0] in GENERIC_BRAND_WORDS:
            return " ".join(tokens[:2])
        return tokens[0]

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
                additions=item.adds.labels(),
                removals=item.rems.labels(),
            )
        )
        if len(results) >= limit:
            break

    return results
