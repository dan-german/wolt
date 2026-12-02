from pathlib import Path
from dataclasses import dataclass
import json
import pickle

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "menu_data"
CACHE_DIR = ROOT / ".cache"


@dataclass
class Option:
    id: str
    name: str
    group_id: str
    group_name: str
    price: float


@dataclass
class Group:
    id: str
    name: str
    type: str
    min: int
    max: int
    options: list[Option]


@dataclass
class Dish:
    id: str
    name: str
    restaurant: str
    restaurant_id: str
    city: str
    description: str
    groups: list[Group]


def _collect_groups(item: dict):
    # some menus repeat identical groups/options under the same id; keep one
    option_groups: dict[str, Group] = {}
    for group in item["options"]:
        option_values: dict[str, Option] = {}
        for option in group["values"]:
            option_values[option["id"]] = Option(option["id"],
                                                 option["name"],
                                                 group["id"],
                                                 group["name"],
                                                 option["price_eur"])
        option_groups[group["id"]] = Group(group["id"],
                                           group["name"],
                                           group["type"],
                                           group["min"],
                                           group["max"],
                                           list(option_values.values()))
    return list(option_groups.values())


CITY_FILES = {
    "tallinn": "tallinn.json",
    "helsinki": "helsinki.json",
    "stockholm": "stockholm.json"
}


def load_dishes(city: str = "all") -> dict[str, Dish]:
    if city == "all":
        paths = list(CITY_FILES.values())
    elif city in CITY_FILES:
        paths = [CITY_FILES[city]]
    else:
        raise ValueError(f"unknown city {city!r}; use one of "
                         f"{', '.join(CITY_FILES)} or 'all'")

    cache_path = CACHE_DIR / f"{city}_v2.pkl"
    fingerprint = tuple((DATA_DIR / p).stat().st_mtime_ns for p in paths)

    if cache_path.exists():
        cached_fingerprint, dishes = pickle.loads(cache_path.read_bytes())
        if cached_fingerprint == fingerprint:
            return dishes

    dishes = _load_dishes(paths)

    CACHE_DIR.mkdir(exist_ok=True)
    cache_path.write_bytes(pickle.dumps((fingerprint, dishes)))

    return dishes


def _load_dishes(paths: list[str]) -> dict[str, Dish]:
    dishes = {}

    for path in paths:
        data: dict = json.loads((DATA_DIR / path).read_text(encoding="utf-8"))

        for restaurants in data.values():
            for restaurant in restaurants:
                for category in restaurant["categories"]:
                    for item in category["items"]:
                        dishes[item["id"]] = Dish(
                            item["id"],
                            item["name"],
                            restaurant["name"],
                            restaurant["id"],
                            restaurant["city"],
                            item["description"] or "",
                            _collect_groups(item),
                        )

    return dishes
