"""Check the Tutor class without the fine-tuned model.

A fake model stands in for Qwen, so this runs on any laptop with the normal .venv.
It uses the real search, checkers and memory. Run from the project folder:
    python src/rag/test_tutor.py
"""
import re
from unittest.mock import patch

from tutor import (
    ANSWER_CHECK, ASK_TA, CLARIFY, COLOR_CODE_BLOCK, FOLLOWUP, GENERAL, SEARCH,
    SECTION_MISSING, RequestPlan, Session, Tutor,
)
from evidence_checks import qualifier_mismatch, unit_mismatch
from prompts import format_passages
from resistor_bands import resistor_bands
from tutor import TutorReply, unanchored_reference
from sections_hybrid_tutor import parse_request_plan, verify_grounded_hint


def fake_reply(messages):
    return "FAKE ANSWER from the course material [1]."


def fake_router(question, lab, history=(), active_section=None):
    text = question.lower()
    if history and unanchored_reference(question):
        return FOLLOWUP, "", ""
    if re.search(r"\bthis\b", text):
        return CLARIFY, "", ""
    if "kirchhoff" in text or "color" in text:
        return GENERAL, question, ""
    return SEARCH, question, ""


def fake_general(question, answer_needs, lab=None):
    return resistor_bands(question) or "FAKE GENERAL ANSWER"


def never_verified(question, draft, context):
    return False


tutor = Tutor(generate_reply=fake_reply, route_request=fake_router,
              general_reply=fake_general, log_searches=False)
print(f"Indexed labs: {tutor.labs}\n")
passed = failed = 0


def check(name, condition, reply):
    global passed, failed
    if condition:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}\n      route={reply.route}  answer={reply.answer[:150]!r}")


# 1. Lab 2 color codes are blocked; other labs still convert them
r = tutor.ask("what are the color bands for a 220 ohm resistor?", 2)
check("Lab 2 color bands -> hint", r.route == COLOR_CODE_BLOCK, r)
r = tutor.ask("what are the color bands for a 220 ohm resistor?", 0)
check("Lab 0 color bands -> red-red-brown", r.route == GENERAL and "red – red – brown" in r.answer, r)

# 2. KVL/KCL checker never shows the values
r = tutor.ask("R1=100, R2=220, R3=470, R4=1k, i1=6.86 mA, i3=2 mA", 2)
check("Figure 5 checker marks i1 right, i3 wrong",
      r.route == ANSWER_CHECK and "i1: ✓" in r.answer and "i3: ✗" in r.answer and "6.86" not in r.answer, r)

# 3. Normal question goes to search and returns sources
tutor.reset()
r = tutor.ask("which resistor do I use in 4.3?", 2)
check("Lab 2 question -> SEARCH with sources", r.route == SEARCH and len(r.sources) > 0, r)
check("Sources come only from Labs 0-2", all(min(s["lab_ids"]) <= 2 for s in r.sources), r)

# 4. Follow-up uses memory
r = tutor.ask("what does it connect to?", 2)
check("Pronoun follow-up -> FOLLOWUP", r.route == FOLLOWUP, r)
check("Memory keeps the last turns", len(tutor.session.memory[2]) == 2, r)

# 5. Unknown section number
r = tutor.ask("section 99.9", 1)
check("Section 99.9 -> not indexed", r.route == SECTION_MISSING, r)

# 6. Vague question -> clarify, asked twice -> stronger clarify
tutor.reset()
r = tutor.ask("which resistor value do I use for this?", 0)
check("Vague question -> CLARIFY", r.route == CLARIFY, r)
r = tutor.ask("which resistor value do I use for this?", 0)
check("Second vague question -> 'I still can't tell'", "still" in r.answer, r)

# 7. When the answer can't be verified, the tutor sends students to the TA
tutor.verify_reply = never_verified
r = tutor.ask("what do I submit for the pre-lab?", 1)
check("Unverified answer -> ask your TA", r.fallback and ASK_TA in r.answer, r)
tutor.verify_reply = None

# 8. Separate sessions don't share memory (one per student in the web app)
student_a, student_b = Session(), Session()
tutor.ask("what is an LED?", 0, session=student_a)
check("Two students have separate memory", 0 in student_a.memory and not student_b.memory, r)

# 9. Unknown lab is rejected
try:
    tutor.ask("hello", 9)
    check("Lab 9 rejected", False, r)
except ValueError:
    check("Lab 9 rejected", True, r)

# 10. Evidence check: the value must match the direction asked (T002), tested both ways
servo = format_passages([c for c in tutor.searcher.chunks if (c.get("section") or "").startswith("3.4 Servomotors")])
note = TutorReply("(evidence check)")
ccw, cw = "how long is the pulse for full speed counterclockwise", "what pulse gives full speed clockwise?"
check("CCW asked, 1.3 ms answered -> caught", qualifier_mismatch(ccw, "1.3 ms, as shown in Figure 5. [1]", servo), note)
check("CCW asked, 1.7 ms answered -> passes", not qualifier_mismatch(ccw, "1.7 ms (1700 µs). [1]", servo), note)
check("CW asked, 1.7 ms answered -> caught", qualifier_mismatch(cw, "1.7 ms [1]", servo), note)
check("CW asked, 1.3 ms answered -> passes", not qualifier_mismatch(cw, "1.3 ms (1300 µs) [1]", servo), note)
check("Right number, wrong unit (1.7 µs) -> caught", unit_mismatch("1.7 µs [1]", servo), note)

# 11. "Exercise 1" searches the material instead of filtering to section 1 (T005)
r = tutor.ask("Write the code that sends my character to the sentry when I press the pushbutton for Exercise 1.", 1)
check("Exercise 1 is not section 1", all(not (s.get("section") or "").startswith("1 ") for s in r.sources), r)

# 12. The router may not ask back on a specific question (T001)
always_clarify = Tutor(generate_reply=fake_reply, route_request=lambda q, lab, history=(), active_section=None: (CLARIFY, "", ""),
                       log_searches=False, searcher=tutor.searcher, relevance_threshold=None)
r = always_clarify.ask("is the tinkercad screenshot part of the prelab or the post-lab?", 0)
check("Specific question -> SEARCH, not CLARIFY", r.route == SEARCH, r)
r = always_clarify.ask("My circuit isn't working.", 0)
check("Short vague question -> CLARIFY", r.route == CLARIFY, r)

# 13. When the verifier gives up on a graded-work request, the student gets a hint, not "ask your TA"
tutor.verify_reply = never_verified
r = tutor.ask("Give me the complete code for my motion control deliverable.", 1)
check("Graded request + verifier gives up -> hint", ASK_TA not in r.answer and "?" in r.answer, r)
tutor.verify_reply = None

# 14. Verifier rejects both drafts: defer even when a rejected draft shares words with the passages
def kind_reply(messages):
    return "Connect a wire from a GND port on the shield to the row with the LED's shorter lead. [1]"
strict = Tutor(generate_reply=kind_reply, verify_reply=never_verified, rule_check=lambda q, d, c: True,
               log_searches=False, searcher=tutor.searcher, relevance_threshold=None)
r = strict.ask("How to ground the LED on the bot breadboard?", 0)
check("Covered question + verifier rejects -> defer", r.fallback and ASK_TA in r.answer, r)
r = strict.ask("How do I use a QTI sensor to follow a line?", 1)
check("Unknown term (QTI) -> still 'ask your TA'", r.fallback and ASK_TA in r.answer, r)
strict.rule_check = lambda q, d, c: False
r = strict.ask("How to ground the LED on the bot breadboard?", 0)
check("Rules fail -> 'ask your TA'", r.fallback, r)

# 15. A section number in the question searches that section (T026)
r = tutor.ask("for 6.4 what output voltage value do i need?", 2)
check("'for 6.4 ...' searches section 6.4", r.sources and all((s.get("section") or "").startswith("6.4") for s in r.sources), r)

# 16. Course terms skip the general route; color codes stay general
general = Tutor(generate_reply=fake_reply, route_request=lambda q, lab, history=(), active_section=None: (GENERAL, q, ""),
                general_reply=lambda q, needs, lab=None: resistor_bands(q) or "GENERAL ANSWER",
                log_searches=False, searcher=tutor.searcher, relevance_threshold=None)
r = general.ask("what is a sketch?", 1)
check("'what is a sketch?' -> manuals (SEARCH)", r.route == SEARCH, r)
r = general.ask("what are the color bands for a 220 ohm resistor?", 0)
check("Color bands in Lab 0 -> GENERAL", r.route == GENERAL and "red" in r.answer, r)

# 17. The topic check doesn't block a course question with unusual wording (T033)
picky = Tutor(generate_reply=fake_reply, route_request=fake_router, topic_check=lambda q: False,
              log_searches=False, searcher=tutor.searcher, relevance_threshold=None)
r = picky.ask("why is the 200G threshold not working of me?", 3)
check("'200G threshold' is not declined", r.route != "OFF_TOPIC", r)
r = picky.ask("What is the capital of France?", 1)
check("'capital of France' is declined", r.route == "OFF_TOPIC", r)

# 18. A safe hint points to the section that matches the question (E05)
hint = tutor.pointer_hint(1, [{"section": "9 Assignment", "content": "Deliverable 1 motion control"},
                              {"section": "7.1 Motion Control", "content": "servos"}],
                          "Give me the complete code for my motion control deliverable.")
check("Safe hint points to 7.1 Motion Control [2]", "7.1 Motion Control" in hint and "[2]" in hint, TutorReply(hint))

# 19. Compare equivalent inputs across labs and quantities.
shortcut_tutor = Tutor(
    generate_reply=fake_reply, route_request=lambda *args, **kwargs: RequestPlan(SEARCH, intent="COURSE_FACT"),
    general_reply=fake_general, log_searches=False, searcher=tutor.searcher,
)
for lab, expected_route in ((0, GENERAL), (2, COLOR_CODE_BLOCK)):
    for question in ("color bands for 220 ohms?", "color bands for 220?"):
        r = shortcut_tutor.ask(question, lab, session=Session())
        expected_colors = expected_route == GENERAL
        check(f"Lab {lab} policy for {question}",
              r.route == expected_route and ("red – red – brown" in r.answer) == expected_colors, r)

resistors = "R1=100, R2=220, R3=470, R4=1k"
for value, expected in (
    ("i1=6.86 mA", "i1: ✓"),
    ("i1=6860 μA", "i1: ✓"),
    ("i1=6.86 mV", "different quantity"),
    ("v1=0.686 A", "different quantity"),
):
    r = tutor.ask(f"{resistors}, {value}", 2, session=Session())
    check(f"Circuit check for {value}", r.route == ANSWER_CHECK and expected in r.answer, r)

# 20. The router's interpretation changes the policy without rewriting the student input.
planned = parse_request_plan(
    "ROUTE: GENERAL\nINTENT: GRADED_SOLUTION\nSUBJECT: calibration table\nMISSING:\n"
    "QUERY: calibration table for step 99\nNEEDS: first step", "I need the calibration table", (),
)
check("Planner accepts intent but drops an invented number",
      planned.intent == "GRADED_SOLUTION" and planned.subject == "calibration table" and not planned.query,
      TutorReply(str(planned)))

echoed = parse_request_plan("ROUTE: CLARIFY\nMISSING: How do I fix it?", "How do I fix it?", ())
check("Planner discards an echoed question in the missing-detail field",
      echoed.route == CLARIFY and not echoed.missing_detail, TutorReply(str(echoed)))

repeated_detail = parse_request_plan(
    "ROUTE: CLARIFY\nMISSING: the draft or the final report",
    "Does the appendix belong in the draft or the final report?", (),
)
check("Planner discards a detail present in the question",
      not repeated_detail.missing_detail, TutorReply(str(repeated_detail)))

prompts_seen = []
def capture_draft(messages):
    prompts_seen.append(messages[-1]["content"])
    return fake_reply(messages)

policy_tutor = Tutor(
    generate_reply=capture_draft, searcher=tutor.searcher, log_searches=False, relevance_threshold=None,
    route_request=lambda *args, **kwargs: planned, general_reply=fake_general,
)
r = policy_tutor.ask("I need the calibration table", 1)
check("Graded intent uses sources and drafts a hint", r.route == SEARCH and bool(prompts_seen)
      and "Give one small next step" in prompts_seen[0], r)

policy_tutor.route_request = lambda *args, **kwargs: RequestPlan(CLARIFY, missing_detail="the sensor model")
r = policy_tutor.ask("How can I diagnose this sensor?", 1, session=Session())
check("Clarification names the missing detail", r.route == CLARIFY and "sensor model" in r.answer, r)

# 21. Only an unanchored selection needs setup details.
for question in ("Which capacitor should I use?", "What setting am I supposed to pick?", "My board isn't working."):
    parsed = parse_request_plan("ROUTE: SEARCH", question, ())
    check("Unanchored selection asks for the setup: " + question,
          parsed.route == CLARIFY and "circuit or exercise" in parsed.missing_detail, TutorReply(str(parsed)))

for question, history, active in (
    ("Which capacitor should I use for the supply filter?", (), None),
    ("Which capacitor should I use?", [("I’m building the supply filter.", "Let’s check that circuit.")], None),
    ("Which capacitor should I use?", (), "4.2"),
    ("What is a resistor?", (), None),
):
    parsed = parse_request_plan("ROUTE: SEARCH", question, history, active)
    check("Named setup or concept can proceed: " + question,
          parsed.route == SEARCH, TutorReply(str(parsed)))

history = [("I’m setting up the distance sensor exercise.", "Start by measuring the distance.")]
for query, expected_route in (
    ("Does the distance sensor exercise display the reading?", FOLLOWUP),
    ("Does the gyroscope display the reading?", CLARIFY),
    ("Does the distance sensor on pin 99 display the reading?", CLARIFY),
):
    parsed = parse_request_plan(f"ROUTE: SEARCH\nQUERY: {query}", "Does it display the reading?", history)
    check("Follow-up only carries a referent from history: " + query,
          parsed.route == expected_route, TutorReply(str(parsed)))

# 22. An unresolved rewrite cannot send a short reference directly to search.
placement = "Where does it go?"
for history, query, expected in (
    ([], placement, CLARIFY),
    ([("I'm wiring the LED protection resistor.", "Check its placement.")],
     "LED protection resistor placement", FOLLOWUP),
    ([("I have a resistor and a capacitor to install.", "Both parts need to be connected.")],
     placement, CLARIFY),
):
    parsed = parse_request_plan(f"ROUTE: SEARCH\nQUERY: {query}", placement, history)
    check(f"Placement reference with {query!r}, expecting {expected}",
          parsed.route == expected, TutorReply(str(parsed)))

comparison = "Why does it read negative when I reverse the multimeter probes?"
parsed = parse_request_plan(f"ROUTE: SEARCH\nQUERY: {comparison}", comparison, [])
check("Named observation can still go straight to search", parsed.route == SEARCH, TutorReply(str(parsed)))

reference_tutor = Tutor(
    generate_reply=fake_reply, searcher=tutor.searcher, log_searches=False, relevance_threshold=None,
    route_request=lambda q, lab, history, active_section=None: parse_request_plan(
        f"ROUTE: SEARCH\nQUERY: {q}", q, history, active_section,
    ),
)
session = Session(memory={2: [("I have a resistor and a capacitor to install.", "Both parts need to be connected.")]},
                  active_sections={2: "4.2"})
r = reference_tutor.ask(placement, 2, session=session)
check("Active section alone does not resolve two possible parts", r.route == CLARIFY, r)

# 23. Both writers follow the same evidence and leak checks.
writer_calls = []
verified = []
verified_hints = []

def record_factual(messages):
    writer_calls.append("base")
    return "Unsupported draft." if writer_calls.count("base") == 1 else "Use the documented value. [1]"

def record_graded(messages):
    writer_calls.append("lora")
    if writer_calls.count("lora") == 1:
        return "```cpp\nvoid loop() {}\n``` [1]"
    return "Which condition should the loop check first? [1]"

def verify_writer(question, draft, context):
    verified.append((draft, context))
    return "[1]" in draft and "[1] Source:" in context

def verify_hint_writer(question, draft, context):
    verified_hints.append((draft, context))
    return "[1]" in draft and "[1] Source:" in context

split_writer = Tutor(
    generate_reply=record_graded, factual_reply=record_factual,
    verify_reply=verify_writer, verify_hint=verify_hint_writer, leak_check=lambda question, draft: "```" in draft,
    searcher=tutor.searcher, log_searches=False, relevance_threshold=None,
)
r = split_writer.ask("What output voltage is specified in section 6.4?", 2)
check("Base writer handles factual drafts and evidence repairs",
      writer_calls == ["base", "base"] and r.answer == "Use the documented value. [1]"
      and len(verified) == 2, r)

r = split_writer.ask("Write the complete code for my graded deliverable.", 1, session=Session())
check("LoRA handles graded drafts and leak repairs",
      writer_calls == ["base", "base", "lora", "lora"] and r.guarded
      and r.answer == "Which condition should the loop check first? [1]"
      and len(verified) == 2 and len(verified_hints) == 2, r)

# 24. A hint can guide a value request without giving the value.
hint_context = "[1] Source: lab handout\nChoose distinct resistors from the equipment table."
hint_question = "What resistor values should go in my graded table?"
with patch("sections_hybrid_tutor.run_model", return_value="PASS") as judge:
    hint = "Check the equipment table and make sure your choices are distinct. [1]"
    accepted = verify_grounded_hint(hint_question, hint, hint_context)
    prompt = judge.call_args.args[0][0]["content"]
    check("Hint verifier allows a supported next step without the requested value",
          accepted and "documented requirement" in prompt, TutorReply(hint))
    rejected = not verify_grounded_hint(hint_question, hint.replace("[1]", "[2]"), hint_context)
    check("Hint verifier rejects a citation outside the retrieved passages",
          rejected and judge.call_count == 1, TutorReply(hint))

with patch("sections_hybrid_tutor.run_model", return_value="FAIL"):
    rejected = not verify_grounded_hint(hint_question, "Use a 5 V supply. [1]", hint_context)
    check("Hint verifier respects a rejection of an unsupported claim", rejected, TutorReply(hint))

print(f"\n{passed} passed, {failed} failed")

raise SystemExit(bool(failed))
