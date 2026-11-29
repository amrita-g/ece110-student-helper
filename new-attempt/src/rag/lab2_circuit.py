"""Answer checker for the Lab 2 Figure 5 circuit (KVL / KCL exercise).

The student sends their four resistor values and the currents and/or voltages they
calculated themselves. The checker compares each value with the theoretical value and
replies only "correct" or "recheck" (with a hint). It never shows the correct values,
because the theoretical voltage and current tables are part of the graded Lab 2 assignment.

Figure 5: a 2 V source feeds R1, which connects to a junction. From the junction to
ground there are two branches: R2, and R3 in series with R4.

Example input:
    R1=100, R2=220, R3=470, R4=1k, i1=8.1 mA, v2=1.19 V
"""
import re

SUPPLY_VOLTS = 2.0
TOLERANCE = 0.03     # a value within 3% of theory counts as correct (allows for rounding)

RESISTOR = re.compile(
    r"\bR\s*([1-4])\s*(?:=|:|is\b)?\s*(\d+(?:\.\d+)?)\s*(k)?\s*(?:Ω|ohms?)?(?![\w.])",
    re.IGNORECASE,
)
STUDENT_VALUE = re.compile(
    r"\b([iv])\s*([1-4])\s*(?:=|:|is\b)?\s*(-?\d+(?:\.\d+)?)\s*(mA|µA|uA|A|mV|V)?(?![\w.])",
    re.IGNORECASE,
)
UNIT_SCALE = {"a": 1.0, "ma": 1e-3, "µa": 1e-6, "ua": 1e-6, "v": 1.0, "mv": 1e-3}
ALLOWED_UNITS = {"i": {"a", "ma", "µa", "ua"}, "v": {"v", "mv"}}
UNIT_LABELS = {"i": "A, mA, or µA", "v": "V or mV"}
CIRCUIT_TOPIC = re.compile(r"\b(?:kvl|kcl|kirchhoff\w*|figure\s*5)\b", re.IGNORECASE)

FORMAT_HELP = (
    "Send your four resistor values and the values you calculated, labeled like this:\n"
    "R1=100, R2=220, R3=470, R4=1k, i1=8.1 mA, v2=1.19 V\n"
    "(use k for kΩ, and include units for currents)."
)


def wants_circuit_check(question):
    """True when the student sent labeled Figure 5 values to be checked."""
    has_resistors = bool(RESISTOR.search(question))
    has_answers = bool(STUDENT_VALUE.search(question))
    return has_resistors and (has_answers or bool(CIRCUIT_TOPIC.search(question)))


def theoretical_values(r1, r2, r3, r4):
    """Nominal currents (A) and voltage drops (V) for Figure 5."""
    branch = r3 + r4
    parallel = 1 / (1 / r2 + 1 / branch)
    i1 = SUPPLY_VOLTS / (r1 + parallel)
    junction = SUPPLY_VOLTS - i1 * r1
    i2 = junction / r2
    i34 = junction / branch
    return {
        "i1": i1, "i2": i2, "i3": i34, "i4": i34,
        "v1": i1 * r1, "v2": junction, "v3": i34 * r3, "v4": i34 * r4,
    }


HINTS = {
    "i": "Find the equivalent resistance first: R2 is in parallel with the series pair R3 + R4, "
         "and that combination is in series with R1. Then use Ohm's law.",
    "v": "Use Ohm's law with the current through that resistor, and check that the drops around "
         "each loop add up to the 2 V supply (KVL).",
}


def check_figure_five(question):
    """Reply to a check request. Returns text that never contains the theoretical values."""
    resistors = {}
    for match in RESISTOR.finditer(question):
        label, number, kilo = match.groups()
        value = float(number) * (1000 if kilo else 1)
        if label in resistors and resistors[label] != value:
            return "I found two different values for R" + label + ". " + FORMAT_HELP
        resistors[label] = value
    if set(resistors) != set("1234"):
        return "I need all four resistor values, R1 through R4. " + FORMAT_HELP
    if min(resistors.values()) <= 0:
        return "Resistor values must be greater than zero. " + FORMAT_HELP
    if len(set(resistors.values())) != 4:
        return "Section 4.2 asks for four different resistor values. Please check your R1–R4."

    answers = {}
    for match in STUDENT_VALUE.finditer(question):
        kind, label, number, unit = match.groups()
        kind = kind.lower()
        if unit is None:
            if kind == "i":
                return f"What unit is i{label} in (A or mA)? " + FORMAT_HELP
            unit = "V"
        unit = unit.lower().replace("μ", "µ")
        if unit not in ALLOWED_UNITS[kind]:
            return f"Use {UNIT_LABELS[kind]} for {kind}{label}. The unit you supplied measures a different quantity."
        answers[f"{kind}{label}"] = float(number) * UNIT_SCALE[unit]
    if not answers:
        return (
            "Calculate the expected currents and voltage drops for your resistors first. "
            "Then send them (for example i1=… mA, v2=… V) and I'll tell you which ones are right.\n"
            + HINTS["i"]
        )

    theory = theoretical_values(*(resistors[n] for n in "1234"))
    lines, wrong_kinds = [], set()
    for name in sorted(answers, key=lambda n: (n[0], n[1])):
        expected = theory[name]
        if abs(answers[name] - expected) <= TOLERANCE * abs(expected):
            lines.append(f"- {name}: ✓ correct")
        else:
            lines.append(f"- {name}: ✗ recheck this one")
            wrong_kinds.add(name[0])
    reply = (
        "Here's how your values compare with the theory for Lab 2 Figure 5 (2 V supply), "
        "using the resistor values you gave:\n" + "\n".join(lines)
    )
    for kind in sorted(wrong_kinds):
        reply += "\nHint: " + HINTS[kind]
    reply += (
        "\nI don't show the correct values because the voltage and current tables are part of "
        "your graded assignment. (Source: Lab 2, Figure 5, p. 8, and section 6.5, p. 17.)"
    )
    return reply