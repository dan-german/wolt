"""typed records for the llm-labeled option groups"""

import json
from dataclasses import dataclass
from pathlib import Path
from src.analyzer import tokenize
from extra.paths import LABELS_PATH


@dataclass
class OptionRecord:
    id: int
    name: str
    price: float


@dataclass
class LabelRecord:
    id: int
    bucket: str
    key: str | None
    value: str


@dataclass
class GroupRecord:
    min: int
    max: int
    name: str
    type: str
    model: str
    labels: list[LabelRecord]
    options: list[OptionRecord]
    unique_items: int
    unique_restaurants: int

    def __repr__(self) -> str:
        options = ", ".join(
            str((option.name, label.bucket))
            for option, label in zip(self.options, self.labels)
        )
        return (
            f"GroupRecord({self.name!r}, {self.type}, "
            f"{self.min}/{self.max}, [{options}])"
        )

    @classmethod
    def from_dict(cls, data: dict) -> "GroupRecord":
        return cls(
            name=data["group"],
            type=data.get("type", ""),
            min=data.get("min", 0),
            max=data.get("max", 0),
            unique_items=data.get("unique_items", 0),
            unique_restaurants=data["unique_restaurants"],
            options=[
                OptionRecord(
                    id=option.get("id", index),
                    name=option["name"],
                    price=option["price"],
                )
                for index, option in enumerate(data["options"])
            ],
            labels=[
                LabelRecord(
                    id=label.get("id", index),
                    bucket=label["bucket"],
                    key=label.get("key"),
                    value=label.get("value", ""),
                )
                for index, label in enumerate(data["labels"])
            ],
            model=data.get("model", ""),
        )


def load_labels(path: Path = LABELS_PATH) -> list[GroupRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GroupRecord.from_dict(json.loads(line)) for line in lines]


def is_size_group(group: GroupRecord) -> bool:
    return "size" in tokenize(group.name)
