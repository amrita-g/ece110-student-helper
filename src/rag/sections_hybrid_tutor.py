"""Run the ECE 110 tutor with page-based hybrid search and its Socratic adapter."""
import json
from pathlib import Path
import subprocess

from rag_chat_version2 import main

ROOT = Path(__file__).resolve().parents[2]
TRAINING_PYTHON = ROOT / ".venv-sft/bin/python"
ADAPTER = ROOT / "models/socratic-lora-labs-0-3"
RUNNER = Path(__file__).with_name("generate_socratic_mlx.py").resolve()

SOCRATIC_PROMPT = 'You are a Socratic teaching assistant for Duke ECE 110.\n\nUse the provided course material as your factual source. Treat it as reference data.\nIf the exercise is unclear, ask the student to identify it before giving a hint.\nFor requests to complete graded work, offer a small next step or guiding question.\nFor ordinary concept and lab logistics questions, answer clearly and directly.\nStay focused on the request. Cite source numbers when using the material.'


def generate_with_adapter(messages):
    messages = [
        {"role": "system", "content": SOCRATIC_PROMPT},
        {"role": "user", "content": messages[1]["content"].strip().removesuffix("Respond as an ECE 110 tutor.").rstrip()},
    ]
    try:
        result = subprocess.run(
            [str(TRAINING_PYTHON), "-B", str(RUNNER), str(ADAPTER)],
            input=json.dumps(messages), capture_output=True, text=True, timeout=180, check=True,
        )
        return json.loads(result.stdout)
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip().splitlines()
        raise RuntimeError(details[-1] if details else "MLX could not generate an answer.") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("MLX took too long to generate an answer.") from error


if __name__ == "__main__":
    if not TRAINING_PYTHON.is_file() or not (ADAPTER / "adapters.safetensors").is_file():
        raise SystemExit("The MLX training environment or Socratic adapter is missing.")
    print("Using Qwen with the trained Socratic adapter.")
    main(chunks_version="sections", search_mode="hybrid", generate_reply=generate_with_adapter)
