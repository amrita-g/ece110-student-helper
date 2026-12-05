"""Keep Qwen loaded and answer many requests, one JSON object per line.

Started by llm.py (Qwen) with the .venv-sft Python; the model is set with QWEN_MODEL:
    .venv-sft/bin/python src/rag/mlx_worker.py none                  # base model only
    .venv-sft/bin/python src/rag/mlx_worker.py models/lora_runs/gpu2_lr5e-05_r8_l32_adam    # base model + the fine-tuned writer

With an adapter it keeps two copies of the model (4-bit):
  - base model, no adapter: the checks ("classify"), graded-work hints, and base-model answers
  - base model + LoRA adapter: the writer's answers
Then it reads requests from stdin and writes one reply per line to stdout:
    in:  {"messages": [...], "classify": false, "plan": false, "base": false}
         (base: true -> an answer from the base model even when an adapter is loaded)
    out: {"answer": "..."}   or   {"error": "..."}
"""
import json
import os
from pathlib import Path
import sys

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_format import encode, writer_prompt  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-1.7B-MLX-4bit"
MODEL = os.environ.get("QWEN_MODEL") or DEFAULT_MODEL   # e.g. QWEN_MODEL=Qwen/Qwen3-4B-MLX-4bit
SEED = 0   # reset before every request, so the same prompt gives the same reply
REPLY_TOKENS = 512   # an answer's limit: the same for the base model and the adapter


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
            answer_request = not classify   # base model or adapter: the same limit and the same unfinished rule
            model, tokenizer = base if use_base else tuned
            # The same prompt tokens for the base model and the adapter, and the same ones the training data
            # stores (chat_format.training_ids): thinking off, think block closed.
            prompt = encode(tokenizer, writer_prompt(tokenizer, request["messages"]))
            mx.random.seed(SEED)
            parts = list(stream_generate(
                model, tokenizer, prompt=prompt,
                max_tokens=128 if plan else (48 if classify else REPLY_TOKENS),
                sampler=make_sampler(temp=0 if classify else 0.3),
            ))
            answer = "".join(part.text for part in parts).strip()
            if answer_request and (not parts or parts[-1].finish_reason != "stop"):
                answer = ""   # Retry or defer through the tutor's normal evidence check.
            if not answer and not answer_request:
                raise RuntimeError("The model returned an empty reply.")
            send({"answer": answer})
        except Exception as error:   # report the error and keep serving
            send({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()