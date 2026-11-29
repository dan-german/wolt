import re
import unicodedata
from enum import Enum, auto
from dataclasses import dataclass


ARTICLES = {"a", "an", "the"}
ADDITION_PREFIX = {"add", "added", "extra", "more", "with"}
REMOVAL_PREFIX = {"no", "without", "remove"}
GROUP_REMOVAL_PREFIX = {"remove", "without"}
RESPONSE_TOKENS = {"no", "thanks", "thank",
                   "you", "please", "ok", "okay", "yes"}
POSITIVE_RESPONSE_TOKENS = {"yes", "ok", "okay"}


"""
units    count
l        937
ml       622
cl       491
pcs/pc   529
g        390
cm       248
pieces   93
tk       42
st       33
kpl      33
oz       16
grams    17
kg       12
mm        7
dl        4
gr        3
liters    2
"""

# regex for quantity removal
QUANTITY_RE = re.compile(
    r"\b(?:\d+\s*[x\u00d7]\s*)?\d+(?:[.,]\d+)?[\s-]*"
    r"(?:liters?|grams?|pieces?|pcs?|kpl|tk|cm|mm|oz|ml|cl|dl|kg|gr|g|l|st)\b\.?"
    r"(?:\s+of\b)?"
    r"|\b\d+\s*[x\u00d7]\b",
    re.IGNORECASE,
)


class Bucket(Enum):
    ADDITION = auto()
    REMOVAL = auto()
    NEITHER = auto()


def normalize(text: str) -> str:
    return " ".join(tokenize(text))


def tokenize(text: str, punctuation=False) -> list[str]:
    """
        lowercase, accent fold, ignore apostrophes and split by alphanumeric chunks.
        punctuation=True means punctuations are standalone tokens (the tagger needs it).
    """
    accent_split = unicodedata.normalize("NFD", text.lower())
    accent_folded = "".join(
        c for c in accent_split if not unicodedata.combining(c))
    accent_folded = accent_folded.replace("'", "").replace("\u2019", "")
    pattern = r"[a-z0-9]+|[^\w\s]" if punctuation else r"[a-z0-9]+"
    return re.findall(pattern, accent_folded)


def strip_quantities(text: str) -> str:
    "drop quantities and sizes"
    return QUANTITY_RE.sub(" ", text)


def strip_article(words: list[str]) -> list[str]:
    "drop one leading a / an / the"
    if words and words[0] in ARTICLES:
        return words[1:]
    return words


NONE: tuple[Bucket, str, list[str]] = (Bucket.NEITHER, "", [])


def classify_option(
    name: str,
    group_name: str = "",
    group_type: str = "",
    group_min: int = 0,
) -> tuple[Bucket, str, list[str]]:
    tokens = tokenize(name)
    # v2 - empty names or plain response values are ignored
    if not tokens or set(tokens) <= RESPONSE_TOKENS:
        return NONE

    prefix = tokens[0]
    if prefix in REMOVAL_PREFIX and not tokens[1:]:
        return NONE
    # v4 - pure quantity/size values are ignored
    stripped = tokenize(strip_quantities(name))
    if not stripped:
        return NONE

    group_toks = tokenize(group_name)
    # v0 - removal prefix conveys removal, else addition.
    if prefix in REMOVAL_PREFIX:
        bucket = Bucket.REMOVAL
        name_toks = strip_article(stripped[1:])
    else:
        bucket = Bucket.ADDITION
        if prefix in ADDITION_PREFIX:
            name_toks = strip_article(stripped[1:])
        else:
            name_toks = strip_article(stripped)
        # v1 additions in removal groups are actually removals
        if group_toks and group_toks[0] in REMOVAL_PREFIX:
            # todo: a removal-prefixed group with addition-prefixed options
            # don't appear in our corpus as of now, but they should be treated
            # like bugs and discared, because their presentation would be confusing
            # (e.g. removing: "Add lettuce")
            bucket = Bucket.REMOVAL
            name_toks = strip_article(stripped)
    # v3 - we make sure that our removal isn't just a mandatory decline.
    # "Choose a drink" -> "No drink"
    if bucket is Bucket.REMOVAL and prefix in REMOVAL_PREFIX:
        is_removal_group = group_toks and group_toks[0] in GROUP_REMOVAL_PREFIX
        if (
            not is_removal_group
            and group_type in {"bool", "choice"}
            and group_min >= 1
        ):
            return NONE

    return bucket, " ".join(name_toks), name_toks


@dataclass
class Query:
    subject: list[str]
    additions: list[str]
    removals: list[str]

    def __repr__(self):
        lines = [
            " ".join(self.subject),
            *[f"  + {a}" for a in self.additions],
            *[f"  - {r}" for r in self.removals],
        ]
        return "\n".join(lines)


# ****************** TESTS ******************
if __name__ == "__main__":
    assert classify_option("No Tomato") == (
        Bucket.REMOVAL, "tomato", ["tomato"])
    assert classify_option("Extra cheese") == (
        Bucket.ADDITION, "cheese", ["cheese"])
    assert classify_option("Add an avocado") == (
        Bucket.ADDITION, "avocado", ["avocado"])
    assert classify_option("Avocado") == (
        Bucket.ADDITION, "avocado", ["avocado"])
    assert classify_option("The Avocado") == (
        Bucket.ADDITION, "avocado", ["avocado"])
    assert classify_option("Avocado", "Remove from Big Mac") == (
        Bucket.REMOVAL, "avocado", ["avocado"])
    assert classify_option("Avocado", "Remove") == (
        Bucket.REMOVAL, "avocado", ["avocado"])
    assert classify_option("No Chicken", "Extra") == (
        Bucket.REMOVAL, "chicken", ["chicken"])
    assert classify_option("No thanks") == (Bucket.NEITHER, "", [])
    assert classify_option("Yes please") == (Bucket.NEITHER, "", [])
    assert classify_option("Water without gas") == (
        Bucket.ADDITION, "water without gas", ["water", "without", "gas"])
    assert classify_option("Add No Chicken Patty") == (
        Bucket.ADDITION, "no chicken patty", ["no", "chicken", "patty"])
    assert classify_option("") == (Bucket.NEITHER, "", [])
    assert classify_option("No") == (Bucket.NEITHER, "", [])
    assert classify_option("No Drink", "Choose Drink", "choice", 1) == (
        Bucket.NEITHER, "", [])
    assert classify_option(
        "No onions", "Remove from Big Mac", "choice", 1) == (
        Bucket.REMOVAL, "onions", ["onions"])
    assert classify_option(
        "No Drink", "Choose Drink", "multi_choice", 0) == (
        Bucket.REMOVAL, "drink", ["drink"])
    assert classify_option("Carbonated water 0.5 L") == (
        Bucket.ADDITION, "carbonated water", ["carbonated", "water"])
    assert classify_option("Without 113g of steak") == (
        Bucket.REMOVAL, "steak", ["steak"])
    assert classify_option("4 st.") == (Bucket.NEITHER, "", [])
    assert classify_option("7 Up") == (
        Bucket.ADDITION, "7 up", ["7", "up"])
    assert classify_option("Coca-Cola Original Taste 2 liters") == (
        Bucket.ADDITION, "coca cola original taste",
        ["coca", "cola", "original", "taste"])
    assert classify_option("small shawarma (160 grams)") == (
        Bucket.ADDITION, "small shawarma", ["small", "shawarma"])
    assert tokenize(strip_quantities("2 x 0.5 l water")) == ["water"]
