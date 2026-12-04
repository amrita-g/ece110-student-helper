"""Rule-based evidence checks that run before the model verifier.

qualifier_mismatch: a value in the draft must come from a passage sentence that
describes the SAME qualifier the student asked about. Example (T002): the student asks
for full-speed COUNTERCLOCKWISE; the servo passage says "1.7 ms ... CCW" and
"1.3 ms ... CW". A draft answering "1.3 ms" takes its value from a clockwise-only
sentence, so it fails, even though 1.3 ms appears in the cited passage.

Only contrastive qualifiers are checked, where swapping one for the other gives a
wrong answer: clockwise/counterclockwise, positive/negative, north/south,
forward/backward.
"""
import re

# Order matters: "counter-clockwise" must be read before "clockwise".
QUALIFIERS = [
    ("CCW", r"counter[\s-]*clockwise|\bccw\b"),
    ("CW", r"clockwise|\bcw\b"),
    ("POSITIVE", r"\bpositive\b"),
    ("NEGATIVE", r"\bnegative\b"),
    ("NORTH", r"\bnorth\b"),
    ("SOUTH", r"\bsouth\b"),
    ("FORWARD", r"\bforwards?\b"),
    ("BACKWARD", r"\bbackwards?\b"),
]
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?!\.\d)")


def qualifiers(text):
    """The set of qualifier labels in a piece of text."""
    found = set()
    text = text.lower()
    for label, pattern in QUALIFIERS:
        if re.search(pattern, text):
            found.add(label)
            text = re.sub(pattern, " ", text)   # so "counterclockwise" doesn't also count as "clockwise"
    return found


def sentences(context):
    """Passage text split into sentences and list lines (bullets, table rows)."""
    text = re.sub(r"^\[\d+\] Source:.*$", "\n\n", context, flags=re.MULTILINE)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)       # PDF line breaks inside a sentence
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z(•\-\d])|\n\n+|•", text)
    return [part.strip() for part in parts if part.strip()]


def numbers_in(text):
    return set(NUMBER.findall(re.sub(r"\[\d+\]", " ", text)))


def qualifier_mismatch(question, draft, context):
    """True if a value in the draft only appears in passage sentences about the OPPOSITE qualifier."""
    asked = qualifiers(question)
    if not asked:
        return False
    passage_sentences = sentences(context)
    for number in numbers_in(draft):
        token = re.compile(rf"(?<![\d.]){re.escape(number)}(?![\d])")
        about = [qualifiers(s) for s in passage_sentences if token.search(s)]
        about = [q for q in about if q]            # sentences that name some qualifier
        if about and not any(q & asked for q in about):
            return True                            # every such sentence is about something else
    return False


# Only units that can't be confused with ordinary words ("a", "in" and "g" are left out).
UNIT = r"\s*(ms|µs|μs|us|mv|ma|µa|ua|kω|kΩ|k\s*ohms?|ω|Ω|ohms?|hz|khz|v|%|inches)(?!\w)"
SAME_UNIT = {"μs": "µs", "us": "µs", "ua": "µa", "kΩ": "kω", "Ω": "ω", "ohm": "ω", "ohms": "ω", "inches": "in"}


def with_units(text):
    """(number, unit) pairs, e.g. "1.7 ms" -> ("1.7", "ms")."""
    pairs = set()
    for number, unit in re.findall(rf"(?<![\w.])(\d+(?:\.\d+)?){UNIT}", re.sub(r"\[\d+\]", " ", text), re.IGNORECASE):
        unit = re.sub(r"\s+", "", unit.lower())
        unit = "kω" if unit.startswith("kohm") else unit
        pairs.add((number, SAME_UNIT.get(unit, unit)))
    return pairs


def unit_mismatch(draft, context):
    """True if the draft gives a number with a unit, and the passages only give that number with other units."""
    in_passages = with_units(context)
    for number, unit in with_units(draft):
        passage_units = {u for n, u in in_passages if n == number}
        if passage_units and unit not in passage_units:
            return True
    return False


def focus_passages(question, chunks):
    """Highlight matching sentences while retaining full passages for verification."""
    stop = set("the what how why for with from when are part after which about does and this that".split())
    def terms(text):
        return set(re.findall(r"[a-z]{3,}", text.lower())) - stop

    query = terms(question)
    direction = qualifiers(question)
    ranked = []
    for index, chunk in enumerate(chunks, 1):
        if chunk.get("source", "").lower().endswith(".pptx"):
            title = chunk.get("section") or ""
            lines = [line.strip() for line in chunk["content"].splitlines() if line.strip()]
            body = "\n".join(lines)
            common = query & terms(title)
            if common and 0 < len(body) <= 1200:
                ranked.append((len(common) + 2, index, f"{title}\n{body}"))
                continue
        content = " ".join(chunk["content"].split())
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", content):
            common = query & terms(sentence)
            if not common or len(sentence) > 650:
                continue
            score = len(common) + 2 * bool(direction & qualifiers(sentence))
            ranked.append((score, index, sentence))
    ranked.sort(key=lambda item: (-item[0], item[1], len(item[2])))
    return "\n".join(
        f"[{i}] {s}" for _, i, s in ranked[:4]
    )


def labeled_evidence(question, chunks, submission):
    """Return an unambiguous handout instruction matching the requested artifact or symptom."""
    markers = r"(?:Deliverable|Checkpoint)\s*\(\d+\)" if submission else r"(?:Reminder|Warning|Caution)"
    pattern = re.compile(rf"^({markers}):\s*(.*?)(?<!\.)[.!](?=\s|$)", re.I | re.M | re.S)
    common = set("what when where which does that this from with have part prelab postlab assignment submit deliverable checkpoint upload screenshotting code".split())
    def keywords(text):
        return set(re.findall(r"[a-z]{4,}", text.lower())) - common
    query = keywords(question)
    matches = {}
    for i, chunk in enumerate(chunks, 1):
        for match in pattern.finditer(chunk["content"]):
            label, body = match.groups()
            body = " ".join(body.split())
            if len(body) > 320 or any(token in body for token in ("{", "}", ";")):
                continue
            overlap = query & keywords(body)
            if len(overlap) < (1 if submission else 2):
                continue
            if not submission and not re.search(r"\b(because|causes?|results? in|will result|prevents?|due to)\b", body, re.I):
                continue
            matches.setdefault((label, body), i)
    if len(matches) == 1:
        (label, body), source = next(iter(matches.items()))
        return f"{label}: {body}. [{source}]"
    return ""
