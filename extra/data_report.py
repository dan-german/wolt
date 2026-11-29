"""
this script proves the following paragraph:

most duplicate group definitions occur within a single restaurant (X%),
and when they are duplicated between restaurants and cities 
it's mostly under the same item in the same chain.

so for rule classification correctness, we're relying on distinct groups.
for unique catalogue coverage we're relying on unique catalgue coverage.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import dataclass

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import loader
from src.analyzer import tokenize
from extra.group_sampler import (
    dish_signature,
    group_signature,
    GroupKey,
)

MAX_OPTIONS = 8

SAME_RESTAURANT = "same restaurant"
SAME_CITY_SAME_PREFIX = "same city, same prefix"
SAME_CITY_DIFFERENT_PREFIX = "same city, different prefix"
DIFFERENT_CITIES_SAME_PREFIX = "different cities, same prefix"
DIFFERENT_CITIES_DIFFERENT_PREFIX = "different cities, different prefix"


@dataclass
class GroupInstance:
    city: str
    restaurant_id: str
    restaurant_name: str
    dish_name: str


def format_options(options) -> str:
    names = [name for name, _price in options]
    shown = ", ".join(names[:MAX_OPTIONS])
    hidden = len(names) - MAX_OPTIONS
    if hidden > 0:
        shown += f" ... (+{hidden} more)"
    return shown


def restaurant_prefix(instances: list[GroupInstance]) -> str:
    """Return the shared token prefix of the restaurant names, if useful."""
    names = [tokenize(instance.restaurant_name) for instance in instances]
    prefix = []
    for tokens in zip(*names):
        are_all_identical = len(set(tokens)) == 1
        if not are_all_identical:
            break
        prefix.append(tokens[0])

    return " ".join(prefix)


def scope(instances: list[GroupInstance]) -> str:
    "returns the scope of where are the instances spread"
    # restaurant_id's are unique across cities
    restaurants = {instance.restaurant_id for instance in instances}
    if len(restaurants) == 1:
        return SAME_RESTAURANT

    cities = {instance.city for instance in instances}

    same_prefix = bool(restaurant_prefix(instances))
    if not same_prefix:
        return (SAME_CITY_DIFFERENT_PREFIX if len(cities) == 1
                else DIFFERENT_CITIES_DIFFERENT_PREFIX)
    return (SAME_CITY_SAME_PREFIX if len(cities) == 1
            else DIFFERENT_CITIES_SAME_PREFIX)


def print_duplicate(index: int, signature: GroupKey, entries: list[GroupInstance]) -> None:
    name, group_type, minimum, maximum, options = signature
    restaurant_counts = Counter(
        (instance.city, instance.restaurant_id, instance.restaurant_name)
        for instance in entries
    )
    cities = Counter(instance.city for instance in entries)

    print(f"\n[{index}] {len(entries):,} items | {scope(entries)}")
    print(f"    group:       {name}")
    print(f"    type:        {group_type} (min={minimum}, max={maximum})")
    print(f"    options:     {format_options(options)}")
    print(f"    restaurants: {len(restaurant_counts):,}")
    print("    cities:      " + ", ".join(
        f"{city} ({count:,})" for city, count in cities.most_common()))
    if len(restaurant_counts) > 1:
        prefix = restaurant_prefix(entries)
        print(f"    prefix:      {prefix or 'unknown'}")
    print("    restaurants containing it:")
    for city in sorted(cities):
        print(f"      {city}:")
        for (entry_city, _, restaurant), count in sorted(
                restaurant_counts.items(), key=lambda pair: pair[0][2]):
            if entry_city == city:
                print(f"        - {restaurant} ({count:,} items)")


def print_scope_summary(duplication_map: dict[GroupKey, list[GroupInstance]]) -> dict[str, (int, int)]:
    groups = Counter()
    items = Counter()
    for duplicates in duplication_map.values():
        if len(duplicates) < 2:
            continue
        label = scope(duplicates)
        groups[label] += 1
        items[label] += len(duplicates)

    res = {}
    for label in (
        SAME_RESTAURANT,
        SAME_CITY_SAME_PREFIX,
        SAME_CITY_DIFFERENT_PREFIX,
        DIFFERENT_CITIES_SAME_PREFIX,
        DIFFERENT_CITIES_DIFFERENT_PREFIX,
    ):
        res[label] = (groups[label], items[label])
    return res


def main() -> None:
    all_dishes = loader.load_dishes()

    all_options = [option for dish in all_dishes.values()
                   for group in dish.option_groups.values()
                   for option in group.options.values()]

    group_instance_count = 0
    duplicates_map: dict[GroupKey,
                         list[GroupInstance]] = defaultdict(list)
    for dish in all_dishes.values():
        for group in dish.option_groups.values():
            group_instance_count += 1
            duplicates_map[group_signature(group)].append(GroupInstance(
                dish.city, dish.restaurant_id, dish.restaurant, dish.name))

    duplicated_definitions = sum(
        1 for entries in duplicates_map.values() if len(entries) > 1)
    unique_dishes = {dish_signature(dish) for dish in all_dishes.values()}
    print(f"dishes: {len(all_dishes):,}")
    print(f"unique dishes: {len(unique_dishes):,}")
    print(f"options: {len(all_options):,}")
    print(f"group instances: {group_instance_count}")
    print(f"unique group definitions:     {len(duplicates_map):,}")
    print("duplicated definitions: " f"{duplicated_definitions}")

    scope_map = print_scope_summary(duplicates_map)
    for label, (group_count, item_count) in scope_map.items():
        print(f"    {label:<34} {group_count:>7,} groups "
              f"{item_count:>10,} items")

    same_restaurant_group_dups = scope_map[SAME_RESTAURANT][0]
    same_prefix_group_dups = scope_map[SAME_RESTAURANT][0] + \
        scope_map[SAME_CITY_SAME_PREFIX][0] + \
        scope_map[DIFFERENT_CITIES_SAME_PREFIX][0]
    print(f"{duplicated_definitions/len(duplicates_map)*100:.2f}% of groups duplicated")
    print(f"at least {same_restaurant_group_dups/duplicated_definitions*100:.2f}% of the duplicated groups are contained in the same restaurant")
    print(f"at most {same_prefix_group_dups/duplicated_definitions*100:.2f}% of the duplicated groups are contained in the same chain")


if __name__ == "__main__":
    main()

"""
duplicate groups by scope:
    same restaurant                      5,662 groups     77,475 items
    same city, same prefix               2,586 groups     66,757 items
    same city, different prefix            119 groups      5,455 items
    different cities, same prefix          120 groups      6,404 items
    different cities, different prefix      12 groups        700 items"""
