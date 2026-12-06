from collections import Counter
from dataclasses import dataclass

from src.analyzer import Bucket, classify_option, tokenize
from src.loader import Dish


DishID = str
Token = str
DishInvertedIndex = dict[Token, dict[DishID, int]]
OptionKey = frozenset[Token]
OptionInvertedIndex = dict[OptionKey, set[DishID]]
OptionDisplayNames = dict[OptionKey, str]


@dataclass
class DocInfo:
    length: int
    additions: OptionDisplayNames
    removals: OptionDisplayNames


@dataclass
class Index:
    dish_inverted_index: DishInvertedIndex
    doc_info: dict[DishID, DocInfo]
    additions_inverted_index: OptionInvertedIndex
    removals_inverted_index: OptionInvertedIndex
    avgdl: float


def build_index(dishes: dict[DishID, Dish]) -> Index:
    dish_idx: DishInvertedIndex = {}
    doc_info: dict[DishID, DocInfo] = {}
    add_idx: OptionInvertedIndex = {}
    rem_idx: OptionInvertedIndex = {}
    total_length = 0

    for dish in dishes.values():
        dish_tokens = tokenize(dish.name + " " + dish.description)
        info = DocInfo(len(dish_tokens), {}, {})
        total_length += len(dish_tokens)

        for token, count in Counter(dish_tokens).items():
            dish_idx.setdefault(token, {})[dish.id] = count

        for group in dish.groups:
            for opt in group.options:
                bucket, _name, key_tokens = classify_option(
                    opt.name, group.name, group.min
                )
                if bucket is Bucket.NEITHER or not key_tokens:
                    continue

                opt_key = frozenset(key_tokens)
                # populate option display_names
                info_target = info.additions if bucket is Bucket.ADDITION else info.removals
                info_target.setdefault(opt_key, opt.name)
                opt_index = add_idx if bucket is Bucket.ADDITION else rem_idx
                opt_index.setdefault(opt_key, set()).add(dish.id)
        doc_info[dish.id] = info

    avgdl = total_length / max(len(doc_info), 1)
    return Index(dish_idx, doc_info, add_idx, rem_idx, avgdl)
