"""Generate one tutor reply using the trained MLX adapter."""
import json
import sys

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def main():
    adapter = sys.argv[1]
    classify = "--classify" in sys.argv[2:]
    messages = json.load(sys.stdin)
    model, tokenizer = load(
        "Qwen/Qwen3-1.7B-MLX-4bit", adapter_path=None if classify else adapter,
    )
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if classify and not prompt.rstrip().endswith("</think>"):
        if not prompt.rstrip().endswith("<think>"):
            prompt += "<think>\n"
        prompt += "\n</think>\n\n"
    answer = generate(
        model, tokenizer, prompt=prompt,
        max_tokens=128 if "--plan" in sys.argv[2:] else (48 if classify else 300),
        sampler=make_sampler(temp=0 if classify else 0.3),
    ).strip()
    if not answer:
        raise RuntimeError("The adapted model returned an empty reply.")
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
