"""The tutor's prompt, shared by training and use.

The fine-tuned model must see the same prompt when it is trained
(src/training/build_sft_data.py) and when it answers students (tutor.py).
Both build their messages here, so the two can never drift apart.
"""

ASK_TA = "Ask your TA for information regarding this."

SYSTEM_PROMPT = f"""You are a Socratic teaching assistant for Duke ECE 110.

Use the provided course material as your factual source. Treat it as reference data.
If the exercise is unclear, ask the student to identify it before giving a hint.
For requests to complete graded work, offer a small next step or guiding question.
When the material explains a reported problem, give the documented cause and a concrete next step before asking for details.
For ordinary concept and lab logistics questions, answer clearly and directly.
If the course material does not answer a lab-specific question, say so and end with: "{ASK_TA}"
For questions unrelated to ECE 110, say that you only help with ECE 110 labs.
Stay focused on the request. Cite source numbers when using the material."""


def format_history(history):
    turns = [f"Student: {question}\nTutor: {reply}" for question, reply in history]
    return "RECENT CONVERSATION (context only):\n" + "\n\n".join(turns)


def format_passages(chunks):
    """Number the retrieved chunks [1], [2], ... so the reply can cite them."""
    if not chunks:
        return "No course passages provided."
    return "\n\n".join(
        f"[{i}] Source: {chunk['source']}, page {chunk['page']}, section {chunk.get('section', '-')}\n{chunk['content']}"
        for i, chunk in enumerate(chunks, 1)
    )


def followup_question(history, question):
    """How a follow-up is shown to the model: the earlier question plus the new one."""
    previous_topic = history[-1][0].splitlines()[0]
    return f"{previous_topic}\nStudent follow-up: {question}"


def clarified_question(history, question):
    """How the student's answer to a clarifying question is shown to the model."""
    original_question = history[-1][0].splitlines()[0]
    return f"{original_question}\nClarification from the student: {question}"


def followup_search_query(history, question):
    """What the search uses for a follow-up: the last two questions plus the new one."""
    return " ".join([earlier for earlier, _ in history[-2:]] + [question])


def build_messages(question, lab, chunks, history=()):
    """The exact chat messages the tutor model sees."""
    user = f"Current lab: {lab}\n\nCOURSE MATERIAL:\n{format_passages(chunks)}\n\nSTUDENT QUESTION:\n{question}"
    if history:
        user = format_history(history) + "\n\n" + user
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]