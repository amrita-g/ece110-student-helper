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


# ---------- pins, ports and serial lines ----------
# A wrong pin or port sends the student to the wrong hole on the board, so every one an answer names must
# come from the passage it cites, and that passage must be about the same device. G39 read the CX-Shield
# figure's list items "4." and "5." as "analog ports 4 and 5" for the RFID reader; T036 cited an XBee
# passage for "the RFID reader uses Serial2".

SERIAL_NAME = re.compile(r"\bserial\s*(\d)\b", re.I)
ANALOG_PIN = re.compile(r"\bA(\d{1,2})\b")               # case-sensitive: "a 5" is not a pin
# "pin 12", "pins 16 and 17", "the Analog ports, which are labeled as 4 and 5"
PIN_LIST = re.compile(
    r"\b(?:pins?|ports?)\b[\s,#:]*(?:(?:which|that)\s+are\s+)?(?:(?:labell?ed|numbered|marked)(?:\s+as)?\s*)?"
    r"((?:(?<!\d)\d{1,2}(?!\d)(?:\s*(?:,|and|or|&|-|to)\s*)?)+)", re.I)
NOT_A_PIN = re.compile(r"\s*(?:\.\d|v\b|volts?|ms|µs|us\b|%|k\b|kω|ω|ohms?|seconds?|inch|bits?|baud)", re.I)
# Words that put a number in a pin context in the passage: "pin 12", "Digital ports 11 and 12",
# "attach(11)", a serial port table row "Serial2 16 17", "Serial1 Rx (Pin 19)".
PIN_CONTEXT = (r"(?:pins?|ports?|tx|rx|serial\s*\d?|attach\s*\(|pinmode\s*\(|digital(?:write|read)\s*\(|"
               r"analog(?:write|read)\s*\()")
DEVICES = {
    "rfid": r"rfid", "xbee": r"xbee", "servo": r"servo", "lcd": r"lcd", "ping": r"\bping",
    "rgb": r"\brgb\b", "speaker": r"speaker|piezo", "hall": r"\bhall\b", "thermal": r"thermal|\bir\b",
    "colorpal": r"colorpal|color sensor", "potentiometer": r"potentiometer|\bpot\b",
}


def identifiers(sentence):
    """The pins and serial ports a sentence names, as ("serial", "2"), ("analog", "4") or ("pin", "12")."""
    found = {("serial", n) for n in SERIAL_NAME.findall(sentence)}
    found |= {("analog", n) for n in ANALOG_PIN.findall(sentence)}
    for match in PIN_LIST.finditer(sentence):
        if NOT_A_PIN.match(sentence, match.end(1)):   # "ports ... 0 to 5 volts" is a range, not pins
            continue
        found |= {("pin", n) for n in re.findall(r"\d{1,2}", match[1])}
    return found


def passage_has(identifier, passage):
    kind, number = identifier
    text = " ".join(passage.split())
    if kind == "serial":
        return bool(re.search(rf"\bserial\s*(?:port\s*)?{number}\b", text, re.I))
    if kind == "analog" and re.search(rf"\bA{number}\b", text):
        return True
    # The number appears after a pin word in the same clause (not a list item "4. These are the Analog ports").
    return bool(re.search(rf"{PIN_CONTEXT}[^.;\n]{{0,40}}?(?<![\d.]){number}(?![\d.]\d|\s*(?:v\b|volts?|ms|%))",
                          text, re.I))


def statements(passage):
    """A passage split into sentences and lines, each joined with the one before it ("5. These are the Servo
    ports. They correspond to Digital ports 11 and 12"). A line break inside wrapped prose (next line starts
    lowercase) doesn't split; table rows and slide bullets ("Lead 2: DATA - RFID header -> Serial1 Rx") do."""
    text = re.sub(r"(?<![.!?:])\n(?=[a-z(])", " ", passage)
    parts = [s for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]
    return [" ".join(parts[max(i - 1, 0):i + 1]) for i in range(len(parts))]


def about(text, devices):
    return not devices or any(re.search(DEVICES[d], text, re.I) for d in devices)


def unsupported_identifier(answer, passages):
    """A pin or serial port in the answer that no shown passage gives for that device, or "".
    Supported means some passage names the pin and (if the answer's sentence names a device) the device in
    the same sentence or table row. Any passage counts: the writer often cites the neighbouring passage.
    A passage that only lists the device elsewhere doesn't count ("serial communication (XBee, ColorPAL,
    RFID, etc.) ... Serial 2 is already dedicated to the XBee" doesn't put the RFID reader on Serial2)."""
    texts = [p["content"] if isinstance(p, dict) else p for p in passages]
    lines = [line for text in texts for line in statements(text)]
    # Each clause on its own: in "Serial 2 is for the XBee, while Serial 0 is reserved for the PC" the XBee
    # belongs to Serial 2 only.
    for sentence in re.split(r"(?<=[.!?])\s+|[,;]\s*(?:while|whereas|but|and|with)\s+|;\s*", answer):
        named = identifiers(re.sub(r"\[\d+\]", " ", sentence))
        affirmed = re.sub(r"\bnot\b[^.,;]{0,30}", " ", sentence)   # "should not be used for XBee" names no device
        devices = [d for d, pattern in DEVICES.items() if re.search(pattern, affirmed, re.I)]
        # A pin is also supported when a table row puts it next to another identifier from the same clause that
        # is supported for the device ("The XBee uses Serial2, on pins 16 and 17" <- row "Serial2 16 17").
        anchors = [i for i in named if any(passage_has(i, line) and about(line, devices) for line in lines)]
        for identifier in sorted(named):
            if identifier not in anchors and not any(
                    passage_has(identifier, line) and any(passage_has(a, line) for a in anchors) for line in lines):
                kind, number = identifier
                name = f"Serial{number}" if kind == "serial" else f"A{number}" if kind == "analog" else f"pin {number}"
                return f"{name}{' for the ' + ', '.join(devices) if devices else ''}"
    return ""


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
