"""Deterministic nominal-current calculation for ECE 110 Lab 2 Figure 5."""
import re
from difflib import SequenceMatcher

VALUE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s*(k\s*(?:Ω|ohms?)?|Ω|ohms?))?(?!\w|\.\d)", re.IGNORECASE)
VALUE_LIST = re.compile(r"[\s,;]*(?:and[\s,;]*)?", re.IGNORECASE)
MATH_REQUEST = re.compile(r"\b(?:calculat\w*|currents?|voltages?|drops?)\b", re.IGNORECASE)

CIRCUIT = re.compile(r"\b(?:kvl|kcl|kirchhoff\w*|figure\s+5)\b", re.IGNORECASE)
CIRCUIT_FOLLOWUP = re.compile(
    r"\b(?:(?:exp\w*|theoretical|nominal)\s+(?:branch\s+)?currents?|currents?\s+(?:measured|through\s+r[1-4]))\b",
    re.IGNORECASE,
)


def figure_five_currents(question):
    label = re.compile(r"\bR\s*([1-4])\s*(?:[:=]|is\b|equals\b)?\s*", re.IGNORECASE)
    labels = list(label.finditer(question))
    if labels:
        labeled = {}
        for mark in labels:
            value = VALUE.match(question, mark.end())
            if value is None:
                continue
            if mark[1] in labeled:
                return "I found more than one value for the same resistor. Please give one value each for R1–R4."
            labeled[mark[1]] = value[0].strip()
        if labeled:
            if set(labeled) != set("1234"):
                return "Please include a value for each resistor, R1 through R4."
            question = ", ".join(labeled[number] for number in "1234")
    matches = list(VALUE.finditer(question))
    explicit_units = {}
    if len(matches) > 4 and MATH_REQUEST.search(question):
        # A component named in the question is separate from a trailing
        # R1–R4 list. Its explicit unit can resolve that value in the list.
        tail = matches[-4:]
        gaps = [question[left.end():right.start()] for left, right in zip(tail, tail[1:])]
        if all(VALUE_LIST.fullmatch(gap) for gap in gaps) and not question[tail[-1].end():].strip(" ?.!,"):
            for match in matches[:-4]:
                if match[2]:
                    explicit_units[float(match[1])] = match[2]
            question = question[tail[0].start():]
            matches = list(VALUE.finditer(question))
    if not matches:
        return None
    spans = [question[:matches[0].start()], *(
        question[left.end():right.start()] for left, right in zip(matches, matches[1:])
    ), question[matches[-1].end():].rstrip("?.!")]
    list_only = all(VALUE_LIST.fullmatch(span) for span in spans)
    if not list_only and not MATH_REQUEST.search(question):
        return None
    if len(matches) != 4:
        return "Please send all four resistor values in R1–R4 order, with units where needed."
    units = [m[2] or explicit_units.get(float(m[1]), "") for m in matches]
    ambiguous = [f"R{i}" for i, (m, unit) in enumerate(zip(matches, units), 1)
                 if float(m[1]) == 10 and not unit]
    if ambiguous:
        return (
            f"For {', '.join(ambiguous)}, does 10 mean 10 Ω or 10 kΩ? "
            "The §4.2 parts list includes 10 kΩ. Send all four values in R1–R4 order, "
            "and include the units for any 10."
        )
    r1, r2, r3, r4 = (
        float(m[1]) * (1000 if unit.lower().startswith("k") else 1)
        for m, unit in zip(matches, units)
    )
    if min(r1, r2, r3, r4) <= 0:
        return "Please give four resistor values greater than zero."
    if len({r1, r2, r3, r4}) != 4:
        return "§4.2 asks for four different resistor values. Send the corrected values in R1–R4 order."
    parallel = 1 / (1 / r2 + 1 / (r3 + r4))
    i1 = 2 / (r1 + parallel)
    junction = 2 - i1 * r1
    i2 = junction / r2
    i34 = junction / (r3 + r4)
    return (
        f"Assuming the values are in R1–R4 order ({r1:g}, {r2:g}, {r3:g}, {r4:g} Ω), "
        "Lab 2 Figure 5 uses a 2 V supply. R1 feeds R2 in parallel with the series pair R3–R4.\n\n"
        f"Expected currents: R1 = {i1*1000:.2f} mA, R2 = {i2*1000:.2f} mA, "
        f"and R3 = R4 = {i34*1000:.2f} mA.\n"
        f"Expected voltage drops: R1 = {i1*r1:.3f} V, R2 = {junction:.3f} V, "
        f"R3 = {i34*r3:.3f} V, and R4 = {i34*r4:.3f} V.\n"
        f"KCL: the R1 current splits into R2 and R3–R4 at the {junction:.3f} V junction.\n"
        f"KVL: the drop across R1 ({i1*r1:.3f} V) plus the drop across either branch "
        f"({junction:.3f} V) equals 2 V.\n"
        "Source: Lab 2, Figure 5 (p. 8) and §6.5 (p. 17)."
    )


RESISTOR_SELECTION = re.compile(
    r"\b(?:which|what|how many)\b[^?.!]*\bresistors?\b"
    r"|\bresistors?\b[^?.!]*\b(?:choose|select|use)\b",
    re.IGNORECASE,
)


def resistor_selection(question, section, sources):
    """Answer the handout's explicit component-selection instructions."""
    topic = re.sub(
        r"\b[a-z]{6,}\b",
        lambda match: "resistor"
        if SequenceMatcher(None, match[0].casefold().rstrip("s"), "resistor").ratio() >= 0.88
        else match[0],
        question.splitlines()[0],
        flags=re.IGNORECASE,
    )
    if not RESISTOR_SELECTION.search(topic):
        return None

    def source_index(prefix, evidence):
        return next((
            i for i, source in enumerate(sources, 1)
            if source.get("section", "").startswith(prefix + " ")
            and evidence in " ".join(source["content"].split())
        ), None)

    if section == "4.3":
        ref = source_index("4.3", "a 220 Ω resistor")
        if ref:
            return f"Use the 220 Ω resistor in the Tinkercad Blink starter. [{ref}]"
    if section in {"4.2", "4.2.1", "4.2.2"}:
        voltage = source_index("4.2.1", "choose four (4) different resistors")
        current = source_index("4.2.2", "you will use the same circuit")
        if section == "4.2.2" and current:
            return f"Reuse all four resistors from §4.2.1. The current-measurement simulation uses the same circuit. [{current}]"
        if voltage:
            answer = (
                "Choose four different resistor values for R1–R4. "
                "The allowed values are 43 Ω, 100 Ω, 220 Ω, 470 Ω, 1 kΩ, 2 kΩ, "
                f"4.7 kΩ, 5.1 kΩ, 10 kΩ, and 20 kΩ. [{voltage}]"
            )
            if section == "4.2" and current:
                answer += f" Reuse all four for the current measurements in §4.2.2. [{current}]"
            return answer
    return None
