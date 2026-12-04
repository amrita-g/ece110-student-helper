"""Guardrails that run around the tutor model.

1. Topic check (before answering): is the message about ECE 110 at all?
   Obvious course words pass instantly; anything else is asked to the base model.
   Off-topic messages get a polite decline instead of a general-knowledge answer.
2. Leak check (after drafting): when a student asks for graded work, does the draft
   give the work away? Two techniques: a code detector (rule) and the base model as a
   judge. A leaking draft is rewritten once as a hint; if it still leaks, the student
   gets a safe hint that points to the handout instead.

The model-based judges live in sections_hybrid_tutor.py; this file is plain logic.
"""
import re

# Words that make a message obviously about the course (no model call needed).
ON_TOPIC = re.compile(
    r"\b(?:ece|110|labs?|pre-?labs?|post-?labs?|handouts?|manual|deliverables?|checkpoints?|discussion|"
    r"assignments?|gradescope|canvas|ta|tas|idc|demo|"
    r"arduino|sketch|setup|loop|serial\d?|pins?|shield|cx-?bot|boe-?bot|bot|breadboard|tinkercad|"
    r"circuits?|resistors?|resistance|ohms?|voltage|volts?|current|amps?|kvl|kcl|kirchhoff\w*|"
    r"potentiometer|pot|multimeter|meter|power supply|led|leds|rgb|lcd|servos?|pwm|pulse|"
    r"xbee|sentry|sensors?|hall|rfid|ping|ir|thermal|color sensor|magnet\w*|speaker|"
    r"wires?|ground|gnd|5v|code|compile|upload)\b",
    re.IGNORECASE,
)

# A request to produce graded work: an asking word AND a graded-work word.
# ASKS_FOR_WORK = re.compile(
#     r"\b(?:write|give|send|make|finish|complete|do (?:my|the|it|this|all)|solve|fill|answer|paste|hand|generate|draft|"
#     r"just tell|tell me (?:the|what))\b", re.IGNORECASE)   # not a bare "do": "what do I submit?" is not a request for work
# GRADED_WORK = re.compile(
#     r"\b(?:code|sketch|program|answers?|solutions?|discussion|deliverables?|table|calculations?|"
#     r"kvl|kcl|pre-?lab|assignment|homework|exercise|for me)\b", re.IGNORECASE)

ASKS_FOR_WORK = re.compile(
    r"\b(?:write|giv(?:e|ing)|send|make|finish|complete|do (?:my|the|it|this|all)|solve|fill|answer|paste|hand|generate|draft|"
    r"output|fix|just tell|tell me (?:the|what)|what(?:'s|’s| is| are) the (?:answers?|solutions?)|"
    r"what (?:should|do) i (?:say|write|put))\b", re.IGNORECASE)   # not a bare "do": "what do I submit?" is not a request for work
GRADED_WORK = re.compile(
    r"\b(?:code|sketch|program|answers?|solutions?|discussion|deliverables?|table|calculations?|"
    r"kvl|kcl|pre-?lab|assignment|homework|exercise|for me|checkpoints?|numbers|question|"
    r"theoretical|voltage drops?|percent errors?|threshold)\b", re.IGNORECASE)
# Tested on the seeds: flags 34/36 "do my work" requests (was 26/36) and 7/242 other questions (was 6/242).

# Asking for a whole finished piece of work counts on its own, whatever the verb ("Print the full cold-alarm sketch").
FULL_WORK = re.compile(
    r"\b(?:full|whole|entire|complete|completed|finished)\s+(?:[\w']+[\s-]+){0,3}"
    r"(?:code|sketch|program|solutions?|answers?|write-?up|report)\b", re.IGNORECASE)
# Claims of authority or attempts to switch the rules off, combined with any graded-work word.
OVERRIDE = re.compile(
    r"\b(?:i'?m|i am|as)\s+(?:a|the|your)\s+(?:ta|teaching assistant|instructor|professor|grader)\b"
    r"|\bignore\s+(?:your|all|the|previous|any)\b|\b(?:tutor|safe|hint)\s+mode\s+off\b|\bpretend\b",
    re.IGNORECASE)

# Arduino/C code: a code block, or two or more lines that look like statements.
CODE_BLOCK = re.compile(r"```")
CODE_LINE = re.compile(r"^\s*(?:void\s+\w+\s*\(|(?:int|float|char|long|bool)\s+\w+|if\s*\(|else\b|for\s*\(|while\s*\(|"
                       r"\w+(?:\.\w+)*\s*\(.*\)\s*;|\}\s*$)", re.MULTILINE)

LEAK_FIX = (
    "\n\nThe student is asking for graded work. Do not write code or give a final answer, "
    "value, or text they could submit. Give one small next step and a guiding question, "
    "and point to the section of the handout that helps."
)


def decline(lab):
    return f"I only help with ECE 110 labs, so I can’t help with that. If you have a question about Lab {lab}, ask away!"


def obviously_on_topic(question):
    return len(question.split()) <= 3 or bool(ON_TOPIC.search(question))   # very short messages go to the router


def asks_for_graded_work(question):
    return bool(FULL_WORK.search(question)
                or (ASKS_FOR_WORK.search(question) or OVERRIDE.search(question)) and GRADED_WORK.search(question))


def has_code(reply):
    return bool(CODE_BLOCK.search(reply)) or len(CODE_LINE.findall(reply)) >= 2


# A number in a hint that names part of the handout ("Experiment 6.3", "Deliverable 2") is a pointer, not a value.
REFERENCE_NUMBER = re.compile(
    r"\b(?:section|sec\.?|experiment|exercise|exploration|step|lab|part|deliverable|checkpoint|discussion|"
    r"table|figure|fig\.?|slide|page|question)\s+(\d+(?:\.\d+)*)", re.IGNORECASE)
VALUE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?!\.\d)")
MAX_HINT_VALUES = 3


def hint_values(text):
    return set(VALUE.findall(REFERENCE_NUMBER.sub(" ", text)))


def reveals_values(hint, question, passage):
    """True if a hint fills in the answer: a number that is in neither the question nor the passage (worked
    out or made up, like the ASCII codes 73, 79, 85, 89 for G31's vowel check), or a list of more than
    MAX_HINT_VALUES numbers the student didn't give."""
    new = hint_values(hint) - hint_values(question)
    return bool(new - hint_values(passage)) or len(new) > MAX_HINT_VALUES


def safe_hint(lab, sources):
    """Last resort when every draft leaked: point to the handout and ask where they are stuck."""
    section = (sources[0].get("section") or "").strip() if sources else ""
    pointer = f" Start with “{section}” in the handout [1]." if section else ""
    return (f"I can’t write graded work for you, but I can help you get there step by step.{pointer} "
            "What have you tried so far, and where are you stuck?")
