from extra.paths import GROUP_SAMPLES_PATH
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import loader  # noqa: E402
from src.analyzer import normalize  # noqa: E402
from src.loader import Dish, Group  # noqa: E402


GroupKey = tuple[str, str, int, int, tuple[str, ...]]


def group_signature(group: Group) -> GroupKey:
    return (
        normalize(group.name),
        group.type,
        group.min,
        group.max,
        tuple(sorted(normalize(option.name)
                     for option in group.options.values())),
    )


def dish_signature(dish: Dish) -> tuple:
    """Identify a dish by content, ignoring restaurant ids and branch copies."""
    return (
        normalize(dish.name),
        normalize(dish.description),
        tuple(sorted(
            group_signature(group)
            for group in dish.option_groups.values()
        )),
    )


def extract_unique_option_groups_by_content(
    groups: list[Group],
) -> dict[GroupKey, Group]:
    unique: dict[GroupKey, Group] = {}
    for group in groups:
        unique.setdefault(group_signature(group), group)
    print(f"TOTAL UNIQUE CONTENT GROUP INSTANCES: {len(unique):,}")
    return unique


if __name__ == "__main__":
    all_dishes = loader.load_dishes()
    all_groups = [group for dish in all_dishes.values()
                  for group in dish.option_groups.values()]

    # for every group definition, count the unique items and restaurants
    # that contain it.
    unique_items_by_group: dict[GroupKey, set[tuple]] = defaultdict(set)
    unique_restaurants_by_group: dict[GroupKey, set[str]] = defaultdict(set)
    for dish in all_dishes.values():
        dish_key = dish_signature(dish)
        for group in dish.option_groups.values():
            group_key = group_signature(group)
            unique_items_by_group[group_key].add(dish_key)
            unique_restaurants_by_group[group_key].add(dish.restaurant)

    deduped_groups = extract_unique_option_groups_by_content(
        all_groups).values()

    with GROUP_SAMPLES_PATH.open("w", encoding="utf-8") as out:
        for group in deduped_groups:
            group_key = group_signature(group)
            out.write(json.dumps({
                "group": group.name,
                "type": group.type,
                "min": group.min,
                "max": group.max,
                "unique_items": len(unique_items_by_group[group_key]),
                "unique_restaurants": len(unique_restaurants_by_group[group_key]),
                "options": [
                    {"name": option.name, "price": option.price}
                    for option in group.options.values()
                ]
            }, ensure_ascii=False) + "\n")
