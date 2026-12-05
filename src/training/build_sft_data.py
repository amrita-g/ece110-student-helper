"""Build the fine-tuning data for the answer writer (Qwen3.5-4B + LoRA) from the hand-checked seed examples.

Only the WRITER is fine-tuned: the step that answers from the numbered passages. Everything else stays as it is:
the guardrails and clarifying questions are rules, graded-work hints and the checks use the base model.
So only two kinds of seed examples become training data:
  answer_directly    the reply, with its {chunk_id} citations turned into [n] for the passage's position
  say_insufficient   NOT_IN_MANUAL (the manual doesn't answer it: the writer should say so, not guess)
(hint_only, ask_clarification and decline_out_of_scope seeds are other steps' jobs, so they are left out.)

For every example the writer's input is built exactly as at run time: the same search (hybrid + rerank, top 5,
short section tails added), the same ANSWER_PROMPT as the base model and the same message layout (assistant.writer_messages),
including the conversation for follow-ups and clarifications. If search misses an evidence chunk, it replaces
the lowest-ranked other passage, so the reply's citations are true.

Data augmentation, hard negatives: for a share of the answer_directly examples (--negatives, default 0.35) a
second example is made with the evidence chunks REMOVED from the passages, and NOT_IN_MANUAL as the reply.
The passages are still about the same topic (the next-best search results), which is exactly the case where
the model made things up (G39: "analog ports 4 and 5" for the RFID reader). Passages that still contain most
of the answer's words are skipped too, so a negative never hides a real answer.

Guarding the evaluation: seed questions too similar to any evaluation question (word overlap >= 0.5) are
dropped, so test scores aren't inflated by training on near-copies.

Split: 85% train / 15% valid, stratified by (lab, behavior); a hard negative goes to the same split as the
seed it came from. The evaluation questions in data/validation/, data/test/ and data/extra_testing_material/
are never trained on.

Run from the project folder (normal .venv, after downloading the reranker once):
    HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data                    # every example (GPU)
    HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data --max-tokens 2600  # fits a 16 GB Mac better
    HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data --negatives 0 --out data/train/writer_no_neg
Input:  data/train/seed_examples.jsonl
Output: data/train/writer/train.jsonl, valid.jsonl, split.json, stats.json,
        writer_format.json (the input format the data was built with: prompt, layout, memory, search),
        lengths.png (example lengths) and composition.png (what kinds of examples, per split)
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from assistant import (  # noqa: E402
    ANSWER_PROMPT, FORMAT_FILE, NOT_IN_MANUAL, TOP_K, SEARCH_MODE, ManualAssistant, writer_format, writer_messages,
)
from chat_format import WRITER_MODEL, tokenizer_check, training_ids  # noqa: E402
from search import Searcher  # noqa: E402
from text_utils import coverage  # noqa: E402

SEED_FILE = Path("data/train/seed_examples.jsonl")
OUTPUT_DIR = Path("data/train/writer")
# Every folder of evaluation questions. data/train/retrieval_questions.jsonl isn't here: it only scores the search
# (which fine-tuning the writer doesn't change), and the V1 seeds were written from it.
EVAL_DIRS = [Path("data/validation"), Path("data/test"), Path("data/extra_testing_material")]
VALID_SHARE = 0.15
SPLIT_SEED = 110
NEGATIVE_SHARE = 0.35
# Training memory grows with example length (the model keeps every token's activations for backpropagation).
# On a 16 GB Mac the 4B model ran out of GPU memory on ~3,000-token examples; a cluster GPU doesn't need a cap.
MAX_TOKENS = 0   # 0 = keep every example; --max-tokens 2600 for a Mac


def tokens_about(example):
    """Rough token count of a training example (English and code: about 4 characters per token)."""
    return sum(len(m["content"]) for m in example["messages"]) // 4
NEAR_DUPLICATE = 0.5        # word-set overlap (Jaccard) with an evaluation question
ANSWER_LEFT = 0.5           # a negative's passage may hold at most this share of the answer's key terms
USED = {"answer_directly", "say_insufficient"}
CITATION = re.compile(r"\{(doc\d+_s\d+_c\d+)\}")


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def load_seed():
    examples = [json.loads(line) for line in SEED_FILE.open(encoding="utf-8") if line.strip()]
    problems = []
    for name, n in Counter(e["id"] for e in examples).items():
        if n > 1:
            problems.append(f"duplicate id {name}")
    for e in examples:
        cited = set(CITATION.findall(e["reply"]))
        if not cited <= set(e["evidence"]):
            problems.append(f"{e['id']}: reply cites {sorted(cited - set(e['evidence']))} not listed in evidence")
        if len(e["evidence"]) > TOP_K:
            problems.append(f"{e['id']}: more than {TOP_K} evidence chunks")
        if re.search(r"\[\d+\]", e["reply"]):
            problems.append(f"{e['id']}: write citations as {{chunk_id}}, not [n]")
    return examples, problems


def evaluation_questions():
    """Questions of every answer evaluation set (validation, test and extra testing material)."""
    questions = []
    for path in sorted(p for folder in EVAL_DIRS for p in folder.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                if row.get("question"):
                    questions.append((path.name, row.get("id", "?"), words(row["question"])))
                for n, turn in enumerate(row.get("turns", []), 1):   # multi-turn conversation tests
                    # short turns ("What does the XBee do?") match unrelated seeds on filler words alone
                    if len(words(turn["question"])) >= 7:
                        questions.append((path.name, f"{row.get('id', '?')}.{n}", words(turn["question"])))
    return questions


def too_close_to_evaluation(example, questions):
    seed = words(example["question"])
    for file, qid, question in questions:
        if jaccard(seed, question) >= NEAR_DUPLICATE:
            return f"{file}:{qid}"
    return ""


def turns_of(example):
    return [tuple(turn) for turn in example.get("history", [])]


def search_query(example):
    turns = turns_of(example)
    return f"{turns[-1][0]} {example['question']}" if turns else example["question"]


def plain(reply):
    return CITATION.sub(" ", reply)


def cite(reply, passages):
    position = {p["chunk_id"]: i for i, p in enumerate(passages, 1)}
    text = CITATION.sub(lambda m: f"[{position[m[1]]}]", reply)
    return re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text).strip()   # "[1][1]" -> "[1]"


class Builder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.searcher = Searcher("sections")
        self.assistant = ManualAssistant(generate=None, searcher=self.searcher, answerable=lambda *a: True)
        self.by_id = {c["chunk_id"]: c for c in self.searcher.chunks}

    def passages(self, example, extra=0):
        return self.searcher.search(search_query(example), example["lab"], mode=SEARCH_MODE,
                                    top_k=TOP_K + extra, log=False)

    def with_evidence(self, example):
        """The run-time passages, with any evidence chunk search missed swapped in. Returns (passages, swapped)."""
        retrieved = self.passages(example)
        shown = {p["chunk_id"] for p in retrieved}
        missing = [self.by_id[c] for c in example["evidence"] if c not in shown]
        rng = random.Random(example["id"])
        for chunk in missing:
            # Drop the lowest-ranked non-evidence passage and put the evidence at a random position: always
            # putting it last would teach the model that the answer tends to be in passage [5].
            for position in range(len(retrieved) - 1, -1, -1):
                if retrieved[position]["chunk_id"] not in example["evidence"]:
                    del retrieved[position]
                    break
            retrieved.insert(rng.randrange(len(retrieved) + 1), chunk)
        return retrieved, len(missing)

    def without_evidence(self, example):
        """Next-best passages on the same topic that don't contain the answer, or None if there aren't enough."""
        answer = plain(example["reply"])
        evidence_sections = {(self.by_id[c]["source"], self.by_id[c]["section"]) for c in example["evidence"]}
        kept = [p for p in self.passages(example, extra=TOP_K + 5)
                if p["chunk_id"] not in example["evidence"]
                and (p["source"], p["section"]) not in evidence_sections
                and coverage(answer, [p]) < ANSWER_LEFT]
        return kept[:TOP_K] if len(kept) >= TOP_K else None

    def example(self, seed, passages, reply):
        passages = self.assistant.with_continuations(passages)
        turns = turns_of(seed)
        messages = writer_messages(ANSWER_PROMPT, seed["lab"], seed["question"], passages, turns,
                                   clarifying=seed.get("turn") == "clarification")
        # The token ids the writer sees at answer time (chat_format.writer_prompt) and the reply's ids: the cluster
        # trains on exactly these, so training and answering can't disagree on the prompt.
        prompt_ids, completion_ids = training_ids(self.tokenizer, messages, reply)
        return {"messages": [*messages, {"role": "assistant", "content": reply}],
                "prompt_ids": prompt_ids, "completion_ids": completion_ids}


def split(seeds):
    """About 15% of every (lab, behavior) group goes to valid."""
    rng = random.Random(SPLIT_SEED)
    groups = defaultdict(list)
    for seed in seeds:
        groups[(seed["lab"], seed["behavior"])].append(seed)
    train, valid = [], []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        n_valid = round(len(group) * VALID_SHARE) if len(group) >= 4 else 0
        valid += group[:n_valid]
        train += group[n_valid:]
    return train, valid


def main():
    parser = argparse.ArgumentParser(description="Build the writer's fine-tuning data.")
    parser.add_argument("--negatives", type=float, default=NEGATIVE_SHARE,
                        help="share of answer examples that also get a hard negative (0 = no augmentation)")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                        help="leave out examples longer than this (about 4 characters per token; 0 = no limit)")
    args = parser.parse_args()

    seeds, problems = load_seed()
    if problems:
        raise SystemExit("Fix these in " + str(SEED_FILE) + " first:\n" + "\n".join(f"  - {p}" for p in problems))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(WRITER_MODEL)   # the assistant's own tokenizer and chat template
    builder = Builder(tokenizer)
    for seed in seeds:
        for chunk_id in seed["evidence"]:
            chunk = builder.by_id.get(chunk_id)
            if chunk is None:
                problems.append(f"{seed['id']}: chunk {chunk_id} not found (were the chunks rebuilt?)")
            elif min(chunk["lab_ids"]) > seed["lab"]:
                problems.append(f"{seed['id']}: evidence {chunk_id} is from a later lab")
    if problems:
        raise SystemExit("Fix these first:\n" + "\n".join(f"  - {p}" for p in problems))

    used = [s for s in seeds if s["behavior"] in USED]
    questions = evaluation_questions()
    dropped = {s["id"]: too_close_to_evaluation(s, questions) for s in used}
    dropped = {k: v for k, v in dropped.items() if v}
    used = [s for s in used if s["id"] not in dropped]

    rng = random.Random(SPLIT_SEED)
    built, swapped, negatives, no_negative = defaultdict(list), 0, 0, 0
    for seed in used:
        if seed["behavior"] == "say_insufficient":
            built[seed["id"]].append(builder.example(seed, builder.passages(seed), NOT_IN_MANUAL))
            continue
        passages, n_missing = builder.with_evidence(seed)
        swapped += n_missing > 0
        built[seed["id"]].append(builder.example(seed, passages, cite(seed["reply"], passages)))
        if not seed.get("history") and rng.random() < args.negatives:
            other = builder.without_evidence(seed)
            if other is None:
                no_negative += 1
            else:
                built[seed["id"]].append(builder.example(seed, other, NOT_IN_MANUAL))
                negatives += 1

    train_seeds, valid_seeds = split(used)
    parts = {"train": [e for s in train_seeds for e in built[s["id"]]],
             "valid": [e for s in valid_seeds for e in built[s["id"]]]}
    limit = args.max_tokens or float("inf")
    too_long = {name: sum(tokens_about(e) > limit for e in part) for name, part in parts.items()}
    parts = {name: [e for e in part if tokens_about(e) <= limit] for name, part in parts.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        random.Random(SPLIT_SEED).shuffle(part)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for example in part:
                file.write(json.dumps(example, ensure_ascii=False) + "\n")

    def kind(example):
        return "not_in_manual" if example["messages"][-1]["content"] == NOT_IN_MANUAL else "answer"

    def turn_kind(example):
        user = example["messages"][1]["content"]
        return ("clarification" if "Student clarification:" in user
                else "follow-up" if "RECENT CONVERSATION" in user else "single question")

    lengths = [tokens_about(e) for part in parts.values() for e in part]
    stats = {
        "max_tokens": args.max_tokens or "no limit",
        "dropped_too_long": too_long,
        "seeds_used": len(used),
        "seeds_left_out_other_steps": sum(s["behavior"] not in USED for s in seeds),
        "seeds_dropped_near_evaluation": dropped,
        "evidence_swapped_in": swapped,
        "hard_negatives": negatives,
        "hard_negatives_skipped_no_clean_passages": no_negative,
        "train": dict(Counter(kind(e) for e in parts["train"])),
        "valid": dict(Counter(kind(e) for e in parts["valid"])),
        "multi_turn": sum(bool(s.get("history")) for s in used),
        "by_lab": dict(sorted(Counter(s["lab"] for s in used).items())),
        "longest_example_tokens_about": max(lengths),
        "longest_example_tokens": max(len(e["prompt_ids"]) + len(e["completion_ids"])
                                      for part in parts.values() for e in part),
        "longest_reply_tokens": max(len(e["completion_ids"]) for part in parts.values() for e in part),
        "turn_kinds": {name: dict(Counter(turn_kind(e) for e in part)) for name, part in parts.items()},
    }
    (args.out / "split.json").write_text(json.dumps(
        {"train": [s["id"] for s in train_seeds], "valid": [s["id"] for s in valid_seeds]}, indent=1))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))
    (args.out / FORMAT_FILE).write_text(json.dumps(writer_format(), indent=2))
    # the cluster checks its tokenizer against these before training
    (args.out / "tokenizer_check.json").write_text(json.dumps({"model": WRITER_MODEL, **tokenizer_check(tokenizer)}))
    charts(parts, args.out, args.max_tokens, kind, turn_kind)
    print(f"{len(parts['train'])} train / {len(parts['valid'])} valid examples -> {args.out}")
    print(json.dumps(stats, indent=2))


def charts(parts, out, max_tokens, kind, turn_kind):
    """lengths.png: how long the examples are (what drives training memory); composition.png: what they teach."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
    from plots import COLORS, MUTED, grouped_bars, pyplot, tidy
    plt = pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    lengths = {name: [tokens_about(e) for e in part] for name, part in parts.items()}
    top = max(max(v) for v in lengths.values() if v)
    bins = range(0, top + 200, 200)
    ax.hist([lengths["train"], lengths["valid"]], bins=bins, label=[f"train ({len(lengths['train'])})",
            f"valid ({len(lengths['valid'])})"], color=COLORS[:2], edgecolor="white", linewidth=1, stacked=True)
    if max_tokens:
        ax.axvline(max_tokens, color=MUTED, linestyle="--", linewidth=1)
        ax.annotate(f"cap {max_tokens}", (max_tokens, ax.get_ylim()[1] * 0.9), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=MUTED)
    ax.set(xlabel="Tokens per example (about)", ylabel="Examples")
    ax.set_title("Writer training data: example length", loc="left", fontsize=12)
    tidy(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "lengths.png", dpi=150)
    plt.close(fig)
    print(f"Chart: {out / 'lengths.png'}")

    groups = ["Answer", "NOT_IN_MANUAL", "Single question", "Follow-up", "Clarification"]
    def counts(part):
        k, t = Counter(kind(e) for e in part), Counter(turn_kind(e) for e in part)
        return [k["answer"], k["not_in_manual"], t["single question"], t["follow-up"], t["clarification"]]
    grouped_bars(out / "composition.png", "Writer training data: what the examples teach", groups,
                 {name: counts(part) for name, part in parts.items()}, ylabel="Examples", ylim=None, percent=False)


if __name__ == "__main__":
    main()
