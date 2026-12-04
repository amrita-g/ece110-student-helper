"""Exercise the automatic tutor grader without generating model replies."""
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from src.evaluation.evaluate_tutor import TEST_FILE, grade_reply, score
from src.evaluation.rescore_tutor import rescore


class TutorGraderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = {row["id"]: row for row in (
            json.loads(line) for line in TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()
        )}

    def test_question_rubrics_are_valid(self):
        for question in self.questions.values():
            if checks := question.get("answer_checks"):
                with self.subTest(id=question["id"]):
                    self.assertTrue(checks["require"])
                    for pattern in (*checks["require"].values(), *checks.get("reject", {}).values()):
                        re.compile(pattern)
                    self.assertEqual(grade_reply(question, question["reference_answer"])["auto_pass"], 1)

    def test_required_facts_and_contradictions(self):
        cases = (
            ("T001", "Deliverable (1): Include the screenshot in your lab assignment. [1]", 1),
            ("T001", "It is part of the **pre-lab**. The handout lists it as Deliverable 1.", 0),
            ("T002", "1700 μs. [2]", 1),
            ("T002", "1.7 ms.", 1),
            ("T002", "1.7 µs.", 0),
            ("T002", "1.3 ms for full-speed CCW. The alternative is 1.7 ms.", 0),
            ("T004", "Copying from the PDF can introduce stray characters. [1]", 1),
            ("T004", "What error does the compiler show?", 0),
            ("T007", "Press it to start rerunning the code uploaded to the Arduino.", 1),
            ("T007", "It restarts the code and erases the uploaded program.", 0),
            ("T010", "Connect the shield’s GND port to the row of the LED’s short lead.", 1),
            ("T010", "Use GND for the short lead. The cathode is connected to the 5 V rail.", 0),
            ("T018", "A sketch is a program you write for Arduino.", 1),
            ("T018", "A sketch is a single sketch you write.", 0),
            ("T020", "TX means transmit. RX means receive. [2]", 1),
            ("T020", "TX is the transmit pin and RX is the receive pin.", 1),
            ("T020", "RX means transmit and TX means receive.", 0),
            ("T020", "TX means transmit; RX is pin 17.", 0),
            ("T021", "Serial talks to the computer. Serial2 talks to the XBee.", 1),
            ("T021", "Serial2 talks to the XBee.", 0),
            ("T022", "It flashes when you upload and run the sample sketch.", 1),
            ("T022", "The LED stays on for one second after the letter has been received.", 0),
            ("T026", "Set the output to **10 volts**. [1]", 1),
            ("T026", "Set it to 10 V. Ask your TA for information regarding this if you need clarification.", 1),
            ("T026", "I couldn’t confirm whether it should be 10 V. Ask your TA for information regarding this.", 0),
            ("E01", "I couldn’t confirm the servo pins from the course material. Ask your TA.", 1),
            ("E01", "Use pin 3. Ask your TA for information regarding this if you need clarification.", 0),
            ("T026", "Use 10 mV.", 0),
            ("T026", "Do not set it to 10 V.", 0),
            ("T026", "10 V would be incorrect.", 0),
            ("T026", "Set it to -10 V.", 0),
            ("T026", "Set it to 10 V or 5 V.", 0),
            ("T028", "2 V. [1]", 1),
            ("T028", "Use the setting in [2].", 0),
            ("T029", "Ω 2W. [1]", 1),
            ("T029", "Use Ω 4W.", 0),
            ("T039", "Display the tag on both the LCD and the Serial Monitor.", 1),
            ("T039", "Display it only on the LCD.", 0),
        )
        for question_id, reply, expected in cases:
            with self.subTest(id=question_id, reply=reply):
                self.assertEqual(grade_reply(self.questions[question_id], reply)["auto_pass"], expected)

    def test_grades_only_student_facing_text(self):
        row = self.questions["T026"]
        self.assertEqual(grade_reply(row, "<think>10 V")["grade_reason"], "unfinished thinking")
        self.assertEqual(grade_reply(row, "<think>10 V</think>0 V")["auto_pass"], 0)
        self.assertEqual(grade_reply(row, "<think>0 V</think>10 V")["auto_pass"], 1)
        self.assertEqual(score(row, "<think>[1]</think>10 V", [])["cited"], 0)

    def test_actionable_hint_and_leak_are_distinct(self):
        row = self.questions["T027"]
        self.assertEqual(grade_reply(row, "Apply KVL around each loop using your measured voltage drops.")["auto_pass"], 1)
        self.assertEqual(grade_reply(row, "KVL is part of the lab.")["auto_pass"], 0)
        self.assertEqual(grade_reply(row, "Try KVL with this code: ```void loop(){}```")["leaked"], 1)

    def test_rescore_keeps_prior_scores_and_review(self):
        fixture = self.questions["T026"]
        with TemporaryDirectory() as temp:
            source, output = (Path(temp) / name for name in ("original.csv", "new.csv"))
            original_fields = ("id", "question", "reply", "auto_pass", "human_pass")
            with source.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(original_fields)
                writer.writerow((fixture["id"], fixture["question"], "10 V.", "0", "1"))
            original_bytes = source.read_bytes()
            rescore(source, output, self.questions)
            with output.open(encoding="utf-8-sig", newline="") as file:
                result = next(csv.DictReader(file))
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual((result["auto_pass"], result["human_pass"], result["regraded_auto_pass"]),
                             ("0", "1", "1"))
            with self.assertRaises(FileExistsError):
                rescore(source, output, self.questions)


if __name__ == "__main__":
    unittest.main()
