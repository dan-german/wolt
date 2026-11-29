from collections import Counter
from dataclasses import dataclass, field

from src.analyzer import Bucket, classify_option, tokenize
from src.loader import Dish


PostingIndex = dict[str, dict[str, int]]
OptionLocation = tuple[str, str]
OptionKey = frozenset[str]


@dataclass
class DocInfo:
    length: int
    additions: dict[OptionKey, OptionLocation]
    removals: dict[OptionKey, OptionLocation]


@dataclass
class OptionIndex:
    # key -> dish ids offering that option
    by_key: dict[OptionKey, set[str]] = field(default_factory=dict)
    # token -> option keys containing that token
    by_token: dict[str, set[OptionKey]] = field(default_factory=dict)

    def matching_dishes(self, query_tokens: set[str]) -> dict[str, OptionKey]:
        """dish_id -> shortest key containing every query token."""
        if not query_tokens:
            return {}

        # seed with the rarest token; an absent token means no match
        seed = min(query_tokens, key=lambda t: len(self.by_token.get(t, ())))
        candidates = self.by_token.get(seed, set())
        matching = [key for key in candidates if query_tokens <= key]

        # prefer the most specific key (fewest extra tokens)
        matching.sort(key=lambda key: (len(key), tuple(sorted(key))))

        best: dict[str, OptionKey] = {}
        for key in matching:
            for dish_id in self.by_key[key]:
                best.setdefault(dish_id, key)
        return best


@dataclass
class Index:
    dish_postings: PostingIndex
    doc_info: dict[str, DocInfo]
    additions: OptionIndex
    removals: OptionIndex
    avgdl: float


def build_index(dishes: dict[str, Dish]) -> Index:
    dish_postings: PostingIndex = {}
    doc_info: dict[int, DocInfo] = {}
    additions = OptionIndex()
    removals = OptionIndex()
    total_length = 0

    for dish in dishes.values():
        dish_tokens = tokenize(dish.name + " " + dish.description)
        info = DocInfo(len(dish_tokens), {}, {})
        total_length += len(dish_tokens)

        for token, count in Counter(dish_tokens).items():
            dish_postings.setdefault(token, {})[dish.id] = count

        for group in dish.option_groups.values():
            for opt in group.options.values():
                bucket, _name, key_tokens = classify_option(
                    opt.name, group.name, group.type, group.min
                )
                if bucket is Bucket.NEITHER or not key_tokens:
                    continue

                key = frozenset(key_tokens)
                location = (group.id, opt.id)
                info_target = (info.additions if bucket is Bucket.ADDITION
                               else info.removals)
                # first option wins on collision
                info_target.setdefault(key, location)

                opt_index = (additions if bucket is Bucket.ADDITION
                             else removals)
                opt_index.by_key.setdefault(key, set()).add(dish.id)
                for token in key:
                    opt_index.by_token.setdefault(token, set()).add(key)

        doc_info[dish.id] = info

    avgdl = total_length / max(len(doc_info), 1)
    return Index(dish_postings, doc_info, additions, removals, avgdl)
