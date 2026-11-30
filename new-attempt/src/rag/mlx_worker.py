"""Keep Qwen loaded and answer many requests, one JSON object per line.

Started once by sections_hybrid_tutor.py with the .venv-sft Python:
    .venv-sft/bin/python src/rag/mlx_worker.py models/socratic-lora-labs-0-3

It loads two copies of Qwen3-1.7B (about 1 GB each in 4-bit):
  - base model, no adapter: router/planner and the grounding verifier ("classify")
  - base model + LoRA adapter: the tutor's replies
Then it reads requests from stdin and writes one reply per line to stdout:
    in:  {"messages": [...], "classify": false, "plan": false, "base": false}
         (base: true -> a tutor reply from the base model, for the no-fine-tuning baseline)
    out: {"answer": "..."}   or   {"error": "..."}
"""
import json
import os
import sys

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

DEFAULT_MODEL = "Qwen/Qwen3-1.7B-MLX-4bit"
MODEL = os.environ.get("QWEN_MODEL") or DEFAULT_MODEL   # e.g. QWEN_MODEL=Qwen/Qwen3-4B-MLX-4bit
SEED = 0   # reset before every request, so the same prompt gives the same reply


def build_prompt(tokenizer, messages, close_thinking):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    # Qwen3 thinks inside <think>...</think>; close that block so the answer starts at once.
    # Other families (Gemma, Llama) have no such tags, so nothing is added for them.
    uses_think_tags = "<think>" in (getattr(tokenizer, "chat_template", None) or "")
    if close_thinking and uses_think_tags and not prompt.rstrip().endswith("</think>"):
        if not prompt.rstrip().endswith("<think>"):
            prompt += "<think>\n"
        prompt += "\n</think>\n\n"
    return prompt


def main():
    adapter = sys.argv[1]
    replies = sys.stdout
    sys.stdout = sys.stderr   # anything the libraries print goes to the log, not mixed with replies

    def send(message):
        replies.write(json.dumps(message) + "\n")
        replies.flush()

    base = load(MODEL)
    tuned = base if adapter == "none" else load(MODEL, adapter_path=adapter)   # "none": base model only
    print(f"Loaded {MODEL} with and without adapter {adapter}", flush=True)
    send({"ready": True})

    for line in sys.stdin:
        try:
            request = json.loads(line)
            classify = request.get("classify", False)
            plan = request.get("plan", False)
            use_base = classify or request.get("base", False)
            base_draft = use_base and not classify
            model, tokenizer = base if use_base else tuned
            prompt = build_prompt(tokenizer, request["messages"], close_thinking=use_base)
            mx.random.seed(SEED)
            parts = list(stream_generate(
                model, tokenizer, prompt=prompt,
                max_tokens=128 if plan else (48 if classify else (512 if base_draft else 300)),
                sampler=make_sampler(temp=0 if classify else 0.3),
            ))
            answer = "".join(part.text for part in parts).strip()
            if base_draft and (not parts or parts[-1].finish_reason != "stop"):
                answer = ""   # Retry or defer through the tutor's normal evidence check.
            if not answer and not base_draft:
                raise RuntimeError("The model returned an empty reply.")
            send({"answer": answer})
        except Exception as error:   # report the error and keep serving
            send({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()