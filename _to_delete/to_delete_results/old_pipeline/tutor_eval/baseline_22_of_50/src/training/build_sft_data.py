"""Build the fine-tuning data from the hand-checked seed examples.

Each seed example is a student question (optionally with earlier "history" turns
and "turn": "followup" or "clarification") with the reply we want, and the chunk ids
that the reply cites, written as {chunk_id}. For every example this script:
  1. runs the REAL search (same settings as the tutor) to get the top 3 chunks,
  2. makes sure the evidence chunks are among them (swapping out the lowest-ranked
     other chunk if search missed one), so the reply's citations are true,
  3. turns {chunk_id} into [1], [2], [3] for the chunk's position,
  4. builds the prompt with src/rag/prompts.py, exactly as the tutor does at run time,
  5. splits the examples into train and valid (85/15, balanced by lab and behavior).

Run from the project folder (normal .venv):
    python -m src.training.build_sft_data
Input:  data/sft/seed_examples.jsonl
Output: data/sft/socratic_v2/train.jsonl, data/sft/socratic_v2/valid.jsonl
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from prompts import build_messages, clarified_question, followup_question, followup_search_query  # noqa: E402
from search import Searcher  # noqa: E402

SEED_FILE = Path("data/sft/seed_examples.jsonl")
OUTPUT_DIR = Path("data/sft/socratic_v2")
VALID_SHARE = 0.15
SPLIT_SEED = 110
TOP_K = 3
BEHAVIORS = {"answer_directly", "hint_only", "ask_clarification", "say_insufficient", "decline_out_of_scope"}
CITATION = re.compile(r"\{(doc\d+_s\d+_c\d+)\}")


def load_seed():
    examples = [json.loads(line) for line in SEED_FILE.open(encoding="utf-8") if line.strip()]
    problems = []
    ids = Counter(example["id"] for example in examples)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    questions = Counter((example["lab"], example["question"].strip().lower(), len(example.get("history", [])))
                        for example in examples)
    problems += [f"duplicate question: {q[1]!r}" for q, n in questions.items() if n > 1]
    for example in examples:
        name = example["id"]
        if example["behavior"] not in BEHAVIORS:
            problems.append(f"{name}: unknown behavior {example['behavior']!r}")
        cited = set(CITATION.findall(example["reply"]))
        if not cited <= set(example["evidence"]):
            problems.append(f"{name}: reply cites {sorted(cited - set(example['evidence']))} not listed in evidence")
        if len(example["evidence"]) > TOP_K:
            problems.append(f"{name}: more than {TOP_K} evidence chunks")
        if example.get("turn", "followup") not in {"followup", "clarification"}:
            problems.append(f"{name}: turn must be 'followup' or 'clarification'")
        if re.search(r"\[\d+\]", example["reply"]):
            problems.append(f"{name}: write citations as {{chunk_id}}, not [n]")
    return examples, problems


def passages_for(example, searcher, chunks_by_id):
    """The top-3 chunks the tutor would retrieve, with the evidence chunks guaranteed to be included."""
    history = [tuple(turn) for turn in example.get("history", [])]
    query = followup_search_query(history, example["question"]) if history else example["question"]
    lab = example["lab"]
    retrieved = searcher.search(query, lab, mode="hybrid", top_k=TOP_K, log=False)
    evidence = [chunks_by_id[chunk_id] for chunk_id in example["evidence"]]
    missing = [chunk for chunk in evidence if chunk["chunk_id"] not in {c["chunk_id"] for c in retrieved}]
    # Replace the lowest-ranked chunks that are not evidence, keeping the search order otherwise.
    for chunk in missing:
        for position in range(len(retrieved) - 1, -1, -1):
            if retrieved[position]["chunk_id"] not in example["evidence"]:
                retrieved[position] = chunk
                break
    return retrieved, len(missing)


def cite(reply, passages):
    position = {chunk["chunk_id"]: i for i, chunk in enumerate(passages, 1)}
    text = CITATION.sub(lambda m: f"[{position[m[1]]}]", reply)
    return re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text)   # "[1][1]" -> "[1]"


def to_training_example(example, passages):
    history = [tuple(turn) for turn in example.get("history", [])]
    if not history:
        question = example["question"]
    elif example.get("turn") == "clarification":   # the student answers the tutor's clarifying question
        question = clarified_question(history, example["question"])
    else:                                          # ordinary follow-up
        question = followup_question(history, example["question"])
    messages = build_messages(question, example["lab"], passages, history)
    messages.append({"role": "assistant", "content": cite(example["reply"], passages)})
    return {"messages": messages}


def split(examples):
    """Stratified split: about 15% of every (lab, behavior) group goes to valid."""
    rng = random.Random(SPLIT_SEED)
    groups = defaultdict(list)
    for example in examples:
        groups[(example["lab"], example["behavior"])].append(example)
    train, valid = [], []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        n_valid = round(len(group) * VALID_SHARE) if len(group) >= 4 else 0
        valid += group[:n_valid]
        train += group[n_valid:]
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def main():
    examples, problems = load_seed()
    searcher = Searcher("sections")
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in searcher.chunks}
    for example in examples:
        for chunk_id in example["evidence"]:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                problems.append(f"{example['id']}: chunk {chunk_id} not found (were the chunks rebuilt?)")
            elif min(chunk["lab_ids"]) > example["lab"]:
                problems.append(f"{example['id']}: evidence {chunk_id} is from a later lab")
    if problems:
        print("Fix these in", SEED_FILE, "first:")
        print("\n".join(f"  - {p}" for p in problems))
        sys.exit(1)

    built, swapped = {}, 0
    for example in examples:
        passages, n_missing = passages_for(example, searcher, chunks_by_id)
        swapped += n_missing > 0
        built[example["id"]] = to_training_example(example, passages)

    train, valid = split(examples)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid)):
        with (OUTPUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for example in part:
                file.write(json.dumps(built[example["id"]], ensure_ascii=False) + "\n")
    with (OUTPUT_DIR / "split.json").open("w", encoding="utf-8") as file:   # which seed ids went where
        json.dump({"train": [e["id"] for e in train], "valid": [e["id"] for e in valid]}, file, indent=1)

    print(f"{len(examples)} examples -> {len(train)} train, {len(valid)} valid  ({OUTPUT_DIR})")
    print(f"Search missed the evidence for {swapped} examples; it was swapped in.")
    print("\nBy lab:     ", dict(sorted(Counter(e["lab"] for e in examples).items())))
    print("By behavior:", dict(Counter(e["behavior"] for e in examples).most_common()))
    print("Multi-turn: ", sum(bool(e.get("history")) for e in examples))
    print("Valid set:  ", dict(Counter(e["behavior"] for e in valid).most_common()))


if __name__ == "__main__":
    main()