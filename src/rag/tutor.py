"""The ECE 110 student tutor as a reusable class.

One object answers questions; the terminal chat, the evaluation script and the
web app all call the same code:

    tutor = Tutor(generate_reply=..., route_request=..., verify_reply=..., general_reply=...)
    reply = tutor.ask("Which pin does the servo use?", lab=1)
    reply.answer, reply.sources, reply.route, reply.fallback, reply.seconds

Conversation memory lives in a Session. The tutor keeps one default session for
the terminal; the web app gives each browser tab its own Session, and the
evaluation calls tutor.reset() between independent test questions.
"""
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import logging
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

# Let "from search import ..." work however this file is imported
# (python src/rag/..., or python -m src.evaluation... from the project folder).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evidence_checks import focus_passages, labeled_evidence
from lab2_circuit import check_figure_five, wants_circuit_check  # noqa: E402
from resistor_bands import COLOR_CODE_HINT, COLOR_CODES_GRADED_IN_LABS, color_code_request, resistor_bands  # noqa: E402
from guardrails import LEAK_FIX, asks_for_graded_work, decline, obviously_on_topic, safe_hint  # noqa: E402
from search import Searcher  # noqa: E402
from prompts import (  # noqa: E402,F401  (format_history is re-exported for older scripts)
    ASK_TA, build_messages, clarified_question, followup_question, followup_search_query, format_history, format_passages,
)

LLM_MODEL = "qwen3:1.7b"   # Ollama model used when no generate_reply is given
# Written by src/evaluation/tune_threshold.py; if it's missing, the "I don't know" check is off.
THRESHOLD_FILE = Path(__file__).resolve().parents[2] / "data/course_materials/relevance_threshold.json"
MEMORY_TURNS = 3            # turns of conversation kept per lab

# Route names returned in TutorReply.route
COLOR_CODE_BLOCK = "COLOR_CODE_BLOCK"   # Lab 2 color-code question (graded pre-lab)
ANSWER_CHECK = "ANSWER_CHECK"           # Lab 2 Figure 5 KVL/KCL checker
SECTION_MISSING = "SECTION_MISSING"     # student named a section that isn't indexed
GENERAL = "GENERAL"                     # general knowledge, no course material
CLARIFY = "CLARIFY"                     # tutor asks which exercise the student means
SEARCH = "SEARCH"                       # new question answered from the course material
FOLLOWUP = "FOLLOWUP"                   # follow-up answered from the material + memory
NOT_COVERED = "NOT_COVERED"             # nothing in the material is close enough: "ask your TA"
OFF_TOPIC = "OFF_TOPIC"                 # not about ECE 110: polite decline

SECTION_NUMBER = r"\d+(?:\s*[.,]\s*\d+)*"
# "Exercise 1" is NOT section 1 (Lab 1's Exercise 1 is section 7.2.6), so only "section"/"§" name a section.
SECTION_REFERENCE = re.compile(rf"(?:§\s*|\b(?:section|subsection)\s+)({SECTION_NUMBER})\b", re.IGNORECASE)
# The router may only ask "which exercise?" when the message really is vague.
VAGUE = re.compile(r"\b(?:this|it|these|those|(?:for|about|with|on|in|use|do) that|"
                   r"the (?:first|second|third|next|last|other) (?:one|box|part|question|table|thing)|"
                   r"(?:question|part|number|box|step) \d+)\b", re.IGNORECASE)
SHORT_SECTION = re.compile(rf"([a-z/\s]*?)({SECTION_NUMBER})[?.!]*", re.IGNORECASE)
COMPARISON = re.compile(r"\b(?:same|different|differ|compare|versus|vs|instead|equivalent)\b", re.IGNORECASE)
DECIMAL_REFERENCE = re.compile(r"(?<![\w.])\d+(?:\.\d+)+(?![\w.])")
# A decimal like "6.4" names a section unless a unit follows it ("6.4 V", "1.7 ms", "4.7 kΩ").
UNIT_AFTER = re.compile(r"\s*(?:v|mv|ma|a|ms|µs|μs|us|s|hz|khz|k|kω|kΩ|ω|Ω|ohms?|%|in|inch(?:es)?|g)\b", re.IGNORECASE)
COURSE_WORK = re.compile(r"\blab\s*\d+\b|\b(?:pre[ -]?lab|handout|deliverable|checkpoint|submission)\b", re.IGNORECASE)
HARDWARE_PLACEMENT = re.compile(
    r"\b(?:where|which|what|how)\b[^?\n]*\b(?:wir(?:e|ing)|connect|attach|plug|ground|pinout|pins?|terminals?)\b",
    re.IGNORECASE,
)


# Words that say nothing about WHAT the student asks; ignored when checking whether passages cover a question.
KEY_STOPWORDS = set("""a an the to of and or in on at for is are be by it this that with as your you will can from
not if into its was were has have had do does did i me my we our what which when where who how why should would
could just please about there here than then them they their these those some any all also only very much many more
most get got make made need needs use used using work works working help one first mean means way up put give tell
want know thing""".split())



def key_terms(text):
    """The words that say what a question is about ("200G threshold" -> {"threshold"})."""
    words = re.findall(r"[a-z]+", text.lower())
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if len(w) >= 2 and w not in KEY_STOPWORDS}


def coverage(question, chunks):
    """Share of the question's key terms found in the chunks (prefixes count: "therm" ~ "thermal")."""
    terms = key_terms(question)
    if not terms:
        return 0.0
    found = set()
    for chunk in chunks:
        found |= key_terms(f"{chunk.get('section') or ''} {chunk.get('content', '')}")

    def present(term):
        return term in found or (len(term) >= 4 and any(
            w.startswith(term) or (len(w) >= 4 and term.startswith(w)) for w in found))
    return sum(present(term) for term in terms) / len(terms)



REQUEST_INTENTS = {"CONCEPT", "COURSE_FACT", "CHECK_WORK", "GRADED_SOLUTION", "UNKNOWN"}


@dataclass(frozen=True)
class RequestPlan:
    """What the student needs, independent of the retrieval route."""
    route: str
    query: str = ""
    answer_needs: str = ""
    intent: str = "UNKNOWN"
    subject: str = ""
    missing_detail: str = ""


@dataclass
class TutorReply:
    answer: str
    sources: list = field(default_factory=list)   # retrieved chunks, in citation order [1], [2], ...
    route: str = SEARCH
    fallback: bool = False   # True when the tutor gave the "ask your TA" reply instead of an answer
    seconds: float = 0.0     # time taken to answer
    guarded: bool = False    # True when the leak guardrail replaced a draft that gave graded work away


@dataclass
class Session:
    """One student's conversation state, kept separately for each lab."""
    memory: dict = field(default_factory=dict)            # lab -> [(question, reply), ...]
    pending_clarifications: set = field(default_factory=set)
    active_sections: dict = field(default_factory=dict)   # lab -> section number being discussed


# ---------- Helpers (unchanged from rag_chat_version2.py) ----------

def get_section_reference(question, has_history):
    text = unicodedata.normalize("NFKC", question).casefold().strip()
    short = SHORT_SECTION.fullmatch(text)
    if short:
        lead, number = short.groups()
        words = lead.split()
        explicit = lead.startswith("/") or any(
            SequenceMatcher(None, word, name).ratio() >= 0.75 for word in words for name in ("section", "subsection")
        )
        followup = has_history and 0 < len(words) <= 4 and any(
            SequenceMatcher(None, word, cue).ratio() >= 0.75
            for word in words for cue in ("about", "for", "in")
        )
        # A decimal comma can identify a section, but a comma-delimited
        # list of three or more values belongs to the circuit parser.
        dotted = "." in number or number.count(",") == 1
        if "," in number and ("." in number or number.count(",") > 1):
            return None, False
        if len(words) <= 4 and (explicit or (dotted and (not words or followup))):
            return re.sub(r"\s+", "", number).replace(",", "."), True
    reference = SECTION_REFERENCE.search(text)
    if reference:
        return re.sub(r"\s+", "", reference[1]).replace(",", "."), False
    return None, False


def unanchored_reference(question):
    """Detect short references whose wording provides no device, task, or setup."""
    points_elsewhere = re.search(
        r"\b(?:it|its|they|them|this|that|these|those)\b|\b(?:which|the) one\b",
        question, re.IGNORECASE,
    )
    generic_terms = key_terms(
        "go goes connect connects wire wires hook attach plug belong put show shows showing display "
        "read reads reading measure number value right correct wrong output result zero anything "
        "nothing time still broken fix start use take first next last"
    )
    return bool(points_elsewhere and len(question.split()) <= 12
                and not (key_terms(question) - generic_terms))


def continues_topic(question, history):
    """Recognize short follow-ups that repeat a topic, including small typos."""
    current = question.casefold()
    if len(current.split()) > 12:
        return False
    if re.search(r"\b(?:it|they|them|their|its|those|these)\b", current):
        return True
    if not re.search(r"\b(?:the|this|that|same)\b", current):
        return False
    # Compare the student's words only; generated replies may contain stray topics.
    earlier = " ".join(q.splitlines()[0] for q, _ in history[-2:]).casefold()
    common = {"which", "would", "should", "could", "about", "there", "thing", "these", "those"}
    words = lambda text: {w.rstrip("s") for w in re.findall(r"[a-z]{5,}", text)} - common
    return any(
        SequenceMatcher(None, left, right).ratio() >= 0.85
        for left in words(current) for right in words(earlier)
    )


def section_number(chunk):
    heading = (chunk.get("section") or "").split(maxsplit=1)
    return heading[0] if heading else ""


def saved_threshold():
    try:
        return json.loads(THRESHOLD_FILE.read_text())["threshold"]
    except (OSError, ValueError, KeyError):
        return None


def ollama_reply(messages):
    """Default generator: the base model through a local Ollama server."""
    import requests
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={"model": LLM_MODEL, "messages": messages, "stream": False, "think": False,
              "options": {"temperature": 0.3}},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


# ---------- The tutor ----------

class Tutor:
    def __init__(
        self, chunks_version="sections", search_mode="hybrid", generate_reply=None,
        route_request=None, verify_reply=None, general_reply=None, log_searches=True, searcher=None,
        relevance_threshold="saved", topic_check=None, leak_check=None, rule_check=None, evidence_reply=None, general_method=None,
        factual_reply=None, verify_hint=None,
    ):
        self.chunks_version = chunks_version
        self.search_mode = search_mode
        self.generate_reply = generate_reply or ollama_reply
        self.factual_reply = factual_reply
        self.route_request = route_request
        self.verify_reply = verify_reply
        self.verify_hint = verify_hint
        self.general_reply = general_reply
        self.log_searches = log_searches   # set False during evaluation so results/search_log.jsonl stays clean
        # "I don't know" check: if the best chunk's similarity is below this, skip the model and
        # send the student to the TA. "saved" = the tuned value from THRESHOLD_FILE; None = off.
        self.relevance_threshold = saved_threshold() if relevance_threshold == "saved" else relevance_threshold
        # Guardrails (guardrails.py). topic_check(question) -> True if about ECE 110;
        # leak_check(question, draft) -> True if the draft gives graded work away. None = off.
        self.topic_check = topic_check
        self.leak_check = leak_check
        # Optional deterministic screen before semantic verification.
        self.rule_check = rule_check
        self.evidence_reply = evidence_reply
        self.general_method = general_method
        self.searcher = searcher or Searcher(chunks_version)
        self.labs = sorted({lab for chunk in self.searcher.chunks for lab in chunk["lab_ids"]})
        self.session = Session()

    def reset(self, lab=None):
        """Forget the default conversation (one lab, or all labs)."""
        if lab is None:
            self.session = Session()
        else:
            self.session.memory.pop(lab, None)
            self.session.pending_clarifications.discard(lab)
            self.session.active_sections.pop(lab, None)

    def retrieve(self, question, lab, top_k=3, section=None):
        return self.searcher.search(question, lab, mode=self.search_mode, top_k=top_k,
                                    log=self.log_searches, section=section)

    def material_matches(self, question, lab):
        """True when the course material clearly matches the question: the relevance score clears the
        threshold, or the top passages contain every key term of the question."""
        if self.relevance_threshold is not None and self.searcher.relevance(question, lab) >= self.relevance_threshold:
            return True
        return bool(key_terms(question)) and coverage(question, self.retrieve(question, lab)) == 1.0

    def knows_every_term(self, question, lab):
        """False if a key term never appears in the material this lab can see ("QTI" in Lab 1)."""
        scope = [c for c in self.searcher.chunks if min(c["lab_ids"]) <= lab]
        return coverage(question, scope) == 1.0

    def low_relevance(self, question, lab):
        """Topic gate: only questions that match the handouts weakly can be declined as off-topic.
        The AI judge alone wrongly declined 10 course questions in test_guardrails."""
        threshold = self.relevance_threshold if self.relevance_threshold is not None else saved_threshold()
        return threshold is None or self.searcher.relevance(question, lab) < threshold

    def named_section(self, question, lab):
        """A section number written in the question ("for 6.4 what voltage...") that exists in this lab."""
        headings = {section_number(c) for c in self.searcher.chunks if lab in c["lab_ids"] and section_number(c)}
        for match in DECIMAL_REFERENCE.finditer(question):
            if UNIT_AFTER.match(question, match.end()):
                continue   # a value with a unit, not a section
            number = match.group()
            if any(h == number or h.startswith(number + ".") for h in headings):
                return number
        return None

    def pointer_hint(self, lab, sources, question):
        """Safe hint that points to the retrieved section that best matches the question."""
        if not sources:
            return safe_hint(lab, [])

        def score(i):
            title_only = {"section": sources[i].get("section") or "", "content": ""}
            return coverage(question, [title_only]), coverage(question, [sources[i]])
        best = max(range(len(sources)), key=score)
        section = (sources[best].get("section") or "").strip()
        pointer = f" Start with “{section}” in the handout [{best + 1}]." if section else ""
        return (f"I can’t write graded work for you, but I can help you get there step by step.{pointer} "
                "What have you tried so far, and where are you stuck?")

    def ask(self, question, lab, session=None):
        """Answer one student message. Returns a TutorReply."""
        if lab not in self.labs:
            raise ValueError(f"Lab {lab} is not indexed. Choose one of: {self.labs}")
        started = time.perf_counter()
        reply = self._answer(question.strip(), lab, session or self.session)
        reply.seconds = round(time.perf_counter() - started, 2)
        return reply

    # The steps below are the old main() loop, moved here without changing the logic.
    def _answer(self, question, lab, session):
        memory = session.memory
        history = memory.get(lab, [])
        pending = lab in session.pending_clarifications   # the tutor just asked a clarifying question

        def remember(asked, reply):
            memory[lab] = [*history, (asked, reply)][-MEMORY_TURNS:]

        band_question = color_code_request(question)
        # Lab 2: resistor color codes are graded pre-lab work, so give a hint instead
        if lab in COLOR_CODES_GRADED_IN_LABS and band_question:
            remember(question, COLOR_CODE_HINT)
            return TutorReply(COLOR_CODE_HINT, route=COLOR_CODE_BLOCK)

        # Lab 2 Figure 5: check the student's own KVL/KCL values (never reveals the answers)
        if lab == 2 and wants_circuit_check(question):
            reply = check_figure_five(question)
            remember(question, reply)
            return TutorReply(reply, route=ANSWER_CHECK)

        section = None
        compare_section = None
        section_followup = False
        active_section = session.active_sections.get(lab)
        if self.chunks_version == "sections":
            section, section_followup = get_section_reference(question, bool(history))
            if COMPARISON.search(question):
                numbers = DECIMAL_REFERENCE.findall(question)
                if len(numbers) == 2:
                    section, compare_section = numbers
                elif active_section and (section or len(numbers) == 1):
                    section = section or numbers[0]
                    if section != active_section:
                        compare_section = active_section
            if not section and not COMPARISON.search(question):
                section = self.named_section(question, lab)   # e.g. "for 6.4 what output voltage do I need?"
            if section:
                headings = {section_number(chunk) for chunk in self.searcher.chunks
                            if lab in chunk["lab_ids"] and section_number(chunk)}
                missing = next((
                    number for number in (section, compare_section)
                    if number and not any(h == number or h.startswith(number + ".") for h in headings)
                ), None)
                if missing:
                    return TutorReply(
                        f"Section {missing} isn’t indexed for Lab {lab}. Check the section number or share the title.",
                        route=SECTION_MISSING,
                    )

        planned_query = ""
        answer_needs = ""
        intent = "UNKNOWN"
        missing_detail = ""
        graded_request = asks_for_graded_work(question)
        if section:
            route = FOLLOWUP if history and (section_followup or compare_section) else SEARCH
        elif (active_section and history and continues_topic(question, history)
              and (self.route_request is None or not unanchored_reference(question))):
            route = FOLLOWUP
        else:
            # Guardrail 1: a new message that isn't about ECE 110 gets a polite decline.
            # if (self.topic_check and not pending and not obviously_on_topic(question)
            #         and not self.knows_every_term(question, lab) and not self.topic_check(question)):
            if (self.topic_check and not pending and not obviously_on_topic(question)
                    and not self.knows_every_term(question, lab) and self.low_relevance(question, lab)
                    and not self.topic_check(question)):
                reply = decline(lab)
                remember(question, reply)
                return TutorReply(reply, route=OFF_TOPIC)
            decision = self.route_request(question, lab, history, active_section=active_section) if self.route_request else SEARCH
            if isinstance(decision, RequestPlan):
                route = decision.route
                planned_query = decision.query
                answer_needs = decision.answer_needs
                intent = decision.intent
                missing_detail = decision.missing_detail
                graded_request = graded_request or intent == "GRADED_SOLUTION"
                logging.getLogger("tutor.evidence").debug(
                    "Request plan for %r: intent=%s subject=%r missing=%r",
                    question, intent, decision.subject, missing_detail,
                )
            elif isinstance(decision, tuple):
                route, planned_query, answer_needs = decision
            else:
                route = decision
            if route == CLARIFY and not unanchored_reference(question) and (graded_request or (
                    len(question.split()) > 6 and not VAGUE.search(question))):
                route = SEARCH   # a specific question: answer it from the material instead of asking back

        hardware_placement = bool(HARDWARE_PLACEMENT.search(question))
        standalone_bands = (band_question and self.general_reply is not None and not section
                            and not pending and not hardware_placement and not COURSE_WORK.search(question)
                            and not graded_request and resistor_bands(question) is not None)
        if standalone_bands:
            route = GENERAL
        if route == GENERAL and self.general_reply is not None:
            # Explicit references to course work still use the manual, and so do course terms the manuals
            # explain ("what is a sketch?", "what is counter?"). Resistor color codes stay general.
            needs_course_context = graded_request or (not standalone_bands and intent in {"COURSE_FACT", "CHECK_WORK"})
            if (needs_course_context or hardware_placement or COURSE_WORK.search(question)
                    or (not band_question and self.material_matches(question, lab)
                        and coverage(question, self.retrieve(question, lab)) == 1.0)):
                route = SEARCH
                planned_query = planned_query or question
            else:
                reply = self.general_reply(question, answer_needs, lab)
                if reply is None:
                    route = SEARCH
                    planned_query = question
                else:
                    remember(question, reply)
                    session.active_sections.pop(lab, None)
                    session.pending_clarifications.discard(lab)
                    return TutorReply(reply, route=GENERAL)

        if route == CLARIFY:
            reply = (
                f"Which Lab {lab} exercise or circuit do you mean? "
                "Share the prompt or describe what you’re working on."
            )
            if lab in session.pending_clarifications:
                reply = (
                    f"I still can’t tell which Lab {lab} exercise you mean. "
                    "What’s the section title or number in the handout? "
                    "You can also paste the first line of the exercise."
                )
            if missing_detail:
                reply = f"Could you clarify {missing_detail.rstrip('.?!')}?"
            remember(question, reply)
            session.pending_clarifications.add(lab)
            return TutorReply(reply, route=CLARIFY)

        # SEARCH or FOLLOWUP: build the question and search query, then answer from the material
        if route == FOLLOWUP and section is None and active_section:
            section = active_section
        search_query = None
        if route == FOLLOWUP or pending:
            search_query = followup_search_query(history, question)
        if planned_query:
            search_query = planned_query
        answer_question = question
        if route == FOLLOWUP and history and not section_followup and not compare_section:
            answer_question = followup_question(history, question)
        if compare_section:
            topic = history[-1][0].splitlines()[0] if history else question
            answer_question = (
                f"Compare Lab {lab} section {section} with section {compare_section} "
                f"for this student question: {topic}\nCurrent request: {question}\n"
                "State the instruction for each section separately and cite each section. "
                "Only compare the details the student asked about."
            )
            search_query = topic
        if section_followup and not history and not compare_section:
            answer_question = f"Summarize Lab {lab} section {section}."
        if history and not compare_section and (section_followup or pending):
            original_question = history[-1][0].splitlines()[0]
            if section:
                answer_question = f"{original_question}\nFocus on section {section}."
            else:
                answer_question = clarified_question(history, question)
            if section:
                search_query = original_question

        # "I don't know": a new question whose best match in the material is too weak.
        # (Not for follow-ups or named sections: those are short and lean on the conversation.)
        if self.relevance_threshold is not None and route == SEARCH and not section and not pending:
            score = self.searcher.relevance(search_query or answer_question, lab)
            if score < self.relevance_threshold:
                reply = (safe_hint(lab, []) if graded_request
                         else f"I couldn’t find this in the course material for Lab {lab} or earlier. {ASK_TA}")
                remember(question, reply)
                session.active_sections.pop(lab, None)
                return TutorReply(reply, route=NOT_COVERED, fallback=not graded_request, guarded=graded_request)

        if route == FOLLOWUP and planned_query:
            graded_request = graded_request or asks_for_graded_work(planned_query)
        answer, sources, fallback, guarded = self.generate_answer(
            answer_question, lab,
            history=history if route == FOLLOWUP or pending else (),
            search_query=search_query, section=section,
            compare_section=compare_section, answer_needs=answer_needs, student_question=question,
            graded_request=graded_request,
        )
        if (fallback and self.general_method and route == SEARCH and not section
                and not compare_section and not pending and not hardware_placement
                and not COURSE_WORK.search(question)
                and not graded_request):
            method = self.general_method(question)
            if method:
                logging.getLogger("tutor.evidence").debug("Answered with a general method for %r", question)
                answer, sources, route, fallback = method, [], GENERAL, False
                session.active_sections.pop(lab, None)
        session.pending_clarifications.discard(lab)
        if self.route_request:
            if sources:
                heading = section_number(sources[0])
                if heading and lab in sources[0]["lab_ids"]:
                    session.active_sections[lab] = section or heading
                elif route == SEARCH:
                    session.active_sections.pop(lab, None)
            elif route == SEARCH:
                session.active_sections.pop(lab, None)
            remember(answer_question, answer)
        return TutorReply(answer, sources, route, fallback, guarded=guarded)

    def leaks(self, student_question, draft, graded_request):
        """Check for leaked work after the request has been classified."""
        return bool(graded_request and self.leak_check and self.leak_check(student_question, draft))

    def generate_answer(self, question, lab, history=(), search_query=None, section=None,
                        compare_section=None, answer_needs="", student_question=None, graded_request=None):
        """Draft an answer from the material, then apply the leak guardrail."""
        student_question = student_question or question
        if graded_request is None:
            graded_request = asks_for_graded_work(student_question)
        answer, retrieved, fallback, messages = self.draft_answer(
            question, lab, history, search_query, section, compare_section, answer_needs, graded_request)
        if fallback and graded_request:
            return self.pointer_hint(lab, retrieved, student_question), retrieved, False, True
        if fallback or not self.leaks(student_question, answer, graded_request):
            return answer, retrieved, fallback, False
        rewrite = self.generate_reply([messages[0], {"role": "user", "content": messages[1]["content"] + LEAK_FIX}])
        verifier = self.verify_hint if graded_request and self.verify_hint else self.verify_reply
        if (not self.leaks(student_question, rewrite, graded_request) and
                (verifier is None or verifier(question, rewrite, format_passages(retrieved)))):
            return rewrite, retrieved, False, True
        return self.pointer_hint(lab, retrieved, student_question), retrieved, False, True

    def draft_answer(self, question, lab, history=(), search_query=None, section=None,
                     compare_section=None, answer_needs="", graded_request=None):
        """Retrieve evidence, draft, verify, and repair once."""
        if graded_request is None:
            graded_request = asks_for_graded_work(question)
        generate = self.generate_reply
        if not graded_request and self.factual_reply is not None:
            generate = self.factual_reply
        if compare_section:
            primary = self.retrieve(search_query or question, lab, top_k=2, section=section)
            prior = self.retrieve(search_query or question, lab, top_k=2, section=compare_section)
            retrieved = list({chunk["chunk_id"]: chunk for chunk in [*primary, *prior]}.values())
        else:
            retrieved = self.retrieve(search_query or question, lab, section=section)

        if not retrieved:
            return f"I couldn’t find this in the Lab {lab} course material. {ASK_TA}", [], True, []

        context = format_passages(retrieved)
        messages = build_messages(question, lab, retrieved, history)
        if graded_request:
            messages[1]["content"] += LEAK_FIX
        if not compare_section and not graded_request:
            excerpts = focus_passages(question, retrieved)
            if excerpts:
                messages[1]["content"] += "\n\nRelevant lines from the passages (original source numbers):\n" + excerpts
                messages[1]["content"] += "\nAnswer the question using the specific detail in those lines. Include the exact syntax or symbol for coding questions, or the requested value and unit for measurement questions."
        direct_evidence = ""
        submission = False
        if not compare_section and not graded_request:
            if re.search(r"\b(why|fails?|won.t|wont|error|cannot)\b", question, re.I):
                direct_evidence = "Explain the documented cause first. Quote the relevant warning if possible. Ask for more details only if the material does not explain the symptom."
            elif re.search(r"\b(submit|upload|pre-?lab|post-?lab|deliverable)\b", question, re.I):
                submission = True
                direct_evidence = "Identify the requested submission by its handout label and number when given. If the student gives two choices, explicitly identify the supported choice."
        if direct_evidence:
            extract = labeled_evidence(question, retrieved, submission)
            if extract and self.verify_reply and not history:
                if self.verify_reply(question, extract, context):
                    logging.getLogger("tutor.evidence").debug("Accepted cited handout instruction for %r", question)
                    return extract, retrieved, False, messages
            messages[1]["content"] += "\n" + direct_evidence
        user_prompt = messages[1]["content"]

        verification_question = f"{format_history(history)}\n\nCurrent question: {question}" if history else question
        if graded_request:
            verification_question += "\nTreat this as a request for a guiding hint on graded work."
        if answer_needs:
            verification_question += f"\nRequested information: {answer_needs}"

        check_hint = self.verify_hint if graded_request else None
        verifier = check_hint or self.verify_reply

        def supported(draft):
            if not draft.strip():
                return False
            if direct_evidence and self.verify_reply and "?" in draft:
                first = re.split(r"[.!?]", draft.strip(), maxsplit=1)[0]
                if draft.lstrip().startswith(first + "?"):
                    return False
            if compare_section:
                cited = {int(i) for i in re.findall(r"\[(\d+)\]", draft)}
                headings = {section_number(chunk) for i, chunk in enumerate(retrieved, 1)
                            if i in cited and section_number(chunk)}
                if not all(any(h == n or h.startswith(n + ".") for h in headings)
                           for n in (section, compare_section)):
                    return False
            if self.rule_check and not check_hint and not self.rule_check(verification_question, draft, context):
                return False
            return verifier is None or verifier(verification_question, draft, context)

        logging.getLogger("tutor.evidence").debug("Drafting %s for %r",
                                                  "graded hint" if graded_request else "factual answer", question)
        answer = generate(messages)
        if supported(answer):
            logging.getLogger("tutor.evidence").debug("Accepted first draft for %r", question)
            return answer, retrieved, False, messages

        logging.getLogger("tutor.evidence").debug("Rejected draft for %r: %r", question, answer)
        if not compare_section:
            retry_query = " ".join(part for part in (question, answer_needs) if part)
            additional = self.retrieve(retry_query, lab, top_k=5, section=section)
            known = {c["chunk_id"] for c in retrieved}
            retrieved = [*retrieved, *(c for c in additional if c["chunk_id"] not in known)][:5]
            context = format_passages(retrieved)
            user_prompt = build_messages(question, lab, retrieved, history)[1]["content"]
            if graded_request:
                user_prompt += LEAK_FIX
            logging.getLogger("tutor.evidence").debug("Retry retrieval for %r in lab %s section %r: %s", question, lab, section, [c["chunk_id"] for c in retrieved])
        repair_evidence = ""
        slide_evidence = False
        if not compare_section and not graded_request:
            excerpts = focus_passages(f"{question} {answer_needs}", retrieved)
            if excerpts:
                slide_evidence = any(
                    chunk.get("source", "").lower().endswith(".pptx") and f"[{i}] " in excerpts
                    for i, chunk in enumerate(retrieved, 1)
                )
                repair_evidence = (
                    "\nSource excerpts with original line breaks and citation numbers:\n"
                    f"{excerpts}\n"
                    "Find the exact row or sentence that supplies the requested fact. "
                    "Use its labels and values verbatim in the answer. For troubleshooting, "
                    "offer one documented check when the cause is uncertain."
                )
        repair_task = ("Give one supported next step or guiding question. Leave the solution to the student. "
                       if graded_request else "Correct unsupported details and answer the original question. ")
        repair_messages = [
            messages[0],
            {"role": "user", "content": user_prompt.rstrip() + (
                "\n\nThe first draft did not pass an evidence check. "
                f"Previous draft: {answer}\nCheck the subject, requested property, units and any connection against the cited text. "
                + repair_task +
                "Cite only the passage that explicitly supports each claim. "
                "If no passage supports an answer, ask a focused clarifying question."
                + repair_evidence
            )},
        ]
        first_draft = answer
        if slide_evidence and self.evidence_reply:
            answer = self.evidence_reply([
                {"role": "user", "content": f"{verification_question}\n\nSource excerpts:\n{excerpts}"}
            ])
        else:
            answer = generate(repair_messages)
        if supported(answer):
            logging.getLogger("tutor.evidence").debug("Accepted repaired draft for %r", question)
            return answer, retrieved, False, repair_messages

        logging.getLogger("tutor.evidence").debug("Gave up on %r after drafts %r / %r", question, first_draft, answer)
        return (
            "I couldn’t confirm an answer to that from the course material. "
            f"{ASK_TA} You can also paste the exact instruction and I'll help you interpret it.",
            retrieved, True, messages,
        )
