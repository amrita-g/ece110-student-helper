"""Four-band resistor color codes for standalone electronics questions."""
from decimal import Decimal
import re

COLORS = ("black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "gray", "white")
MULTIPLIERS = {-2: "silver", -1: "gold", **dict(enumerate(COLORS))}
TOLERANCE = {Decimal("1"): "brown", Decimal("2"): "red", Decimal("0.5"): "green",
             Decimal("0.25"): "blue", Decimal("0.1"): "violet", Decimal("0.05"): "gray",
             Decimal("5"): "gold", Decimal("10"): "silver"}
# Labs where resistor color codes are graded work (Lab 2 Pre-lab Deliverable 1:
# a table of resistor values and color codes), so the tutor does not convert them.
COLOR_CODES_GRADED_IN_LABS = {2}

COLOR_CODE_HINT = (
    "In Lab 2, the resistor color-code table is part of your pre-lab (Deliverable 1), "
    "so I won't convert values for you. The EGRWiki Resistor Color Codes page explains what each "
    "band means: the first two bands are digits, the third is the multiplier, and the fourth is "
    "the tolerance. Try one yourself, and ask your TA if you get stuck."
)

RESISTANCE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*(k|mega|m(?![a-z]))?\s*(?:[ΩΩ]|ohms?)\b", re.IGNORECASE)


def color_code_request(question):
    """True when the student asks about resistor color bands."""
    return bool(re.search(r"\b(?:colou?rs?|bands?)\b", question, re.IGNORECASE)) and bool(
        re.search(r"\bresistors?\b|\bohms?\b|[ΩΩ]|\d\s*k\b", question, re.IGNORECASE)
    )


def resistor_bands(question):
    if not re.search(r"\b(?:colou?rs?|bands?)\b", question, re.IGNORECASE):
        return None
    values = list(RESISTANCE.finditer(question))
    assumed_ohms = not values
    if assumed_ohms:
        # Ignore band counts and tolerance percentages when reading a bare value.
        text = re.sub(r"\b\d+\s*[- ]?bands?\b|\d+(?:\.\d+)?\s*%", "", question, flags=re.IGNORECASE)
        bare = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]|\s*(?:[kKmMμµ]\b|[ΩΩ]))", text, flags=re.IGNORECASE)
        if len(bare) != 1:
            return None
        number, scale = bare[0], None
    else:
        if len(values) != 1:
            return None
        number, scale = values[0].groups()
    factor = Decimal("0.001") if scale == "m" else {
        "": 1, "k": 1000, "m": 1000000, "mega": 1000000,
    }[(scale or "").lower()]
    value = Decimal(number) * factor
    if value <= 0 or re.search(r"\b(?:five|six|5|6)[ -]bands?\b", question, re.IGNORECASE):
        return None
    exponent = value.adjusted() - 1
    digits = value.scaleb(-exponent)
    if digits != digits.to_integral_value() or exponent not in MULTIPLIERS:
        return f"{value:g} Ω cannot be represented exactly by a standard four-band code with two significant digits."
    first, second = divmod(int(digits), 10)
    tolerance_match = re.search(r"(\d+(?:\.\d+)?)\s*%", question)
    tolerance = Decimal(tolerance_match[1]) if tolerance_match else Decimal("5")
    suffix = TOLERANCE.get(tolerance)
    lead = f"{value:g} Ω, four bands: **{COLORS[first]} – {COLORS[second]} – {MULTIPLIERS[exponent]}"
    if suffix is None:
        return lead + "** for the first three bands. Confirm the tolerance band with your TA."
    details = [] if tolerance_match else ["assuming ±5% tolerance"]
    if tolerance_match:
        details.append(f"±{tolerance:g}% tolerance")
    if assumed_ohms:
        details.insert(0, "assuming the value is in ohms")
    assumption = f" ({', '.join(details)})"
    return lead + f" – {suffix}**{assumption}."