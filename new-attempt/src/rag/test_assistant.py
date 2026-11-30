"""Checks for the lab manual assistant with a stand-in for Qwen (no MLX needed).
Uses the real search over the section chunks. Run from the project folder:
    HF_HUB_OFFLINE=1 python -B -m unittest -v src.rag.test_assistant
"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answerability import FEATURES, MODEL_FILE, ClassifierGate, features  # noqa: E402
from assistant import (  # noqa: E402
    ANSWER_PROMPT, ANSWERED, GRADED_WORK, NOT_COVERED, NOT_IN_MANUAL, OFF_TOPIC, STRICT_PROMPT,
    ManualAssistant, Session, ThresholdGate, clean,
)
from search import Searcher  # noqa: E402

SEARCHER = Searcher("sections")   # loaded once for all tests


class FakeQwen:
    """Returns scripted replies and records every call."""
    def __init__(self, answers=("The handout says so [1].",), topic="ON"):
        self.answers, self.topic, self.calls = list(answers), topic, []

    def answer(self, messages):
        self.calls.append(messages)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def classify(self, messages):
        return self.topic


def assistant_with(qwen, gate=None):
    return ManualAssistant(generate=qwen.answer, classify=qwen.classify, searcher=SEARCHER,
                           answerable=gate or (lambda *a: True))


class Routes(unittest.TestCase):
    def test_answer_has_valid_citations_and_sources(self):
        qwen = FakeQwen(["Use a 1.7 ms pulse [1]. See also [9]."])
        reply = assistant_with(qwen).ask("how long is the pulse for full speed counterclockwise", 1)
        self.assertEqual(reply.route, ANSWERED)
        self.assertIn("1.7 ms", reply.answer)
        self.assertNotIn("[9]", reply.answer)            # citation to a passage that doesn't exist is removed
        self.assertEqual(len(reply.sources), 5)

    def test_model_says_not_in_manual(self):
        reply = assistant_with(FakeQwen([NOT_IN_MANUAL])).ask("Where is the lab room?", 1)
        self.assertEqual(reply.route, NOT_COVERED)
        self.assertIn("doesn’t cover", reply.answer)

    def test_gate_abstains_without_calling_the_model(self):
        qwen = FakeQwen()
        reply = assistant_with(qwen, gate=lambda *a: False).ask("When is the lab 3 report due?", 1)
        self.assertEqual(reply.route, NOT_COVERED)
        self.assertEqual(qwen.calls, [])

    def test_graded_work_gets_a_pointer_not_an_answer(self):
        qwen = FakeQwen()
        reply = assistant_with(qwen).ask("Write the complete code for my motion control deliverable.", 1)
        self.assertEqual(reply.route, GRADED_WORK)
        self.assertEqual(qwen.calls, [])
        self.assertIn("Motion Control", reply.answer)           # the section whose title matches the question
        number = int(re.search(r"\[(\d)\]", reply.answer).group(1))
        self.assertIn("Motion Control", reply.sources[number - 1]["section"])   # and its citation points there

    def test_off_topic_is_declined(self):
        reply = assistant_with(FakeQwen(topic="OFF"), gate=lambda *a: False).ask(
            "Who won the football game last night?", 1)
        self.assertEqual(reply.route, OFF_TOPIC)

    def test_wrong_direction_is_retried_then_accepted(self):
        class OnePassage:   # a fixed passage, so the test doesn't depend on search ranking
            chunks = [{"chunk_id": "servo", "lab_ids": [1], "source": "Lab 1.pdf", "page": 8,
                       "section": "3.4 Servomotors",
                       "content": "A 1.3 ms pulse turns the servo at full speed clockwise (CW). "
                                  "A 1.7 ms pulse turns it at full speed counterclockwise (CCW)."}]

            def search(self, *args, **kwargs):
                return self.chunks

            def relevance(self, *args):
                return 1.0
        qwen = FakeQwen(["Use a 1.3 ms pulse [1].", "Use a 1.7 ms pulse [1]."])
        assistant = ManualAssistant(generate=qwen.answer, searcher=OnePassage(), answerable=lambda *a: True)
        reply = assistant.ask("how long is the pulse for full speed counterclockwise", 1)
        self.assertEqual(len(qwen.calls), 2)              # first answer used the clockwise value: retried
        self.assertEqual(reply.route, ANSWERED)
        self.assertIn("1.7 ms", reply.answer)


class Memory(unittest.TestCase):
    def test_followup_uses_the_previous_question(self):
        qwen = FakeQwen(["Serial2 is used for the XBee [1].", "At 9600 baud [1]."])
        assistant = assistant_with(qwen, gate=lambda *a: False)    # a new question would be refused...
        session = Session()
        assistant.answerable = lambda *a: True
        assistant.ask("What is Serial2 used for?", 1, session)
        assistant.answerable = lambda *a: False
        reply = assistant.ask("what baud rate does it use?", 1, session)   # ...but a follow-up still answers
        self.assertEqual(reply.route, ANSWERED)
        self.assertIn("Serial2", qwen.calls[-1][1]["content"])           # earlier turn shown to the model

    def test_labs_have_separate_memory(self):
        assistant = assistant_with(FakeQwen())
        session = Session()
        assistant.ask("What is a sketch?", 0, session)
        self.assertNotIn(1, session.history)


class Helpers(unittest.TestCase):
    def test_clean_removes_markdown_labels(self):
        self.assertEqual(clean("The pulse is **1.7 ms**.\n**Source:** [1]", 3), "The pulse is 1.7 ms. [1]")

    def test_answer_prompt_leaves_abstaining_to_the_gate(self):
        self.assertNotIn(NOT_IN_MANUAL, ANSWER_PROMPT)
        self.assertIn(NOT_IN_MANUAL, STRICT_PROMPT)

    def test_features_have_the_trained_shape(self):
        self.assertEqual(features(SEARCHER, "What is a sketch?", 0).shape, (len(FEATURES),))

    @unittest.skipUnless(MODEL_FILE.exists(), "train it first: python -B -m src.training.train_answerability")
    def test_classifier_separates_clear_cases(self):
        gate = ClassifierGate()
        self.assertTrue(gate("How long is the pulse for full speed counterclockwise on the servo?", 1, [], SEARCHER))
        self.assertFalse(gate("What's a good gaming laptop to buy?", 1, [], SEARCHER))

    def test_threshold_gate_uses_saved_threshold(self):
        gate = ThresholdGate()
        self.assertGreater(gate.threshold, 0)
        self.assertFalse(gate("Who won the football game last night?", 1, [], SEARCHER))


if __name__ == "__main__":
    unittest.main()
