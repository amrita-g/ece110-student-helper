"""Small text helpers shared by the assistant and the evaluation scripts.

key_terms() and coverage() were moved here unchanged from the old tutor.py, so the
answerability features (src/evaluation/check_answerability.py) stay exactly the same.
"""
import re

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
