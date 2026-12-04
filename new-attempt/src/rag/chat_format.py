"""The exact text the answer writer sees, shared by training and answering.

A LoRA adapter only works on the prompt it was trained on, down to the last token. The first fine-tuned writers
failed because training and answering built the prompt differently: training used the chat template with
thinking on (the prompt ends in an open "<think>"), the assistant used it with an open "<think>" plus one line
break, and the adapter, never having seen that ending, started thinking out loud ("Thinking Process: ...") and
ran out of tokens. Now there is one function for both:

  - mlx_worker.py builds every prompt with writer_prompt() (base model and adapter alike);
  - build_sft_data.py stores writer_prompt()'s token ids (and the reply's) in every training example, so the
    cluster trains on exactly these tokens and never applies a chat template itself.

No heavy imports here: both the .venv (data building) and .venv-sft (MLX) environments import this file.
"""

WRITER_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"   # the model the assistant runs; its tokenizer defines the ids
REPLY_END = "<|im_end|>"   # Qwen's end-of-turn token: the writer must learn to stop after its reply


def writer_prompt(tokenizer, messages):
    """The prompt text for `messages` (system + user, no reply): the chat template with thinking off and the
    think block already closed, so the model starts the answer at once."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    # Qwen3 thinks inside <think>...</think>; close that block so the answer starts at once.
    # Other families (Gemma, Llama) have no such tags, so nothing is added for them.
    if "<think>" in (getattr(tokenizer, "chat_template", None) or "") and not prompt.rstrip().endswith("</think>"):
        if not prompt.rstrip().endswith("<think>"):
            prompt += "<think>\n"
        prompt += "\n</think>\n\n"
    return prompt


def encode(tokenizer, text):
    """Token ids of text exactly as mlx_lm turns a prompt string into ids (no extra special tokens)."""
    return list(tokenizer.encode(text, add_special_tokens=False))


def training_ids(tokenizer, messages, reply):
    """(prompt ids, reply ids) for one training example. The prompt is tokenized on its own, exactly like at
    answer time, so the reply starts at the same token the model will be asked to continue from."""
    return encode(tokenizer, writer_prompt(tokenizer, messages)), encode(tokenizer, reply + REPLY_END)


def tokenizer_check(tokenizer):
    """A few ids that must agree between the tokenizer used to build the data and the one used for training."""
    probe = "Use pin 12 [1].\n</think>\n\nNOT_IN_MANUAL" + REPLY_END
    return {"probe_ids": encode(tokenizer, probe), "vocab_size": len(tokenizer)}
