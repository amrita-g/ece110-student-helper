"""Qwen through MLX: one background process keeps the model loaded.

The model runs in the .venv-sft environment (mlx_worker.py); this file starts that worker
and sends it chat messages. By default only the base model is loaded. Pass an adapter
folder (e.g. models/lora_runs/gpu2_lr5e-05_r8_l32_adam, the best LoRA run) to write answers with it.

    llm = Qwen()                      # base Qwen3-1.7B (4-bit)
    llm = Qwen(model="mlx-community/Qwen3.5-4B-MLX-4bit")                         # the model we use
    llm = Qwen("models/lora_runs/gpu2_lr5e-05_r8_l32_adam", model="mlx-community/Qwen3.5-4B-MLX-4bit")   # + fine-tuned writer
    llm.answer(messages)              # an answer (the adapter's, if one is loaded), temperature 0.3
    llm.base_answer(messages)         # an answer from the base model, even with an adapter loaded
    llm.classify(messages)            # a short label (ON / OFF): up to 48 tokens, temperature 0
"""
import atexit
from importlib.util import find_spec
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("mlx_worker.py").resolve()
WORKER_LOG = ROOT / "results/mlx_worker.log"
LOAD_TIMEOUT = 600    # seconds; the first run may download the model
REPLY_TIMEOUT = 180   # seconds per model call
DEFAULT_MODEL = "Qwen/Qwen3-1.7B-MLX-4bit"


def mlx_python():
    """The Python that has mlx_lm: .venv-sft if present, otherwise this one if it has mlx_lm."""
    candidate = ROOT / ".venv-sft/bin/python"
    if candidate.exists():
        return candidate
    if find_spec("mlx_lm") is not None:
        return Path(sys.executable)
    raise SystemExit("MLX is not installed: create .venv-sft as described in SETUP.md.")


class Qwen:
    def __init__(self, adapter=None, model=None):
        self.adapter = str(adapter) if adapter else "none"   # "none": base model only
        self.model = model or DEFAULT_MODEL
        if adapter:
            config = Path(adapter) / "adapter_config.json"
            if not config.exists():
                raise ValueError(f"{adapter} has no adapter_config.json: train one with src/training/run_sft.py")
            trained_on = json.loads(config.read_text()).get("model")
            if trained_on != self.model:
                raise ValueError(f"{adapter} was trained on {trained_on}, not {self.model}: pass --model {trained_on}")
        self.process = None
        self.lock = threading.Lock()   # the web app may call from several threads
        atexit.register(self.stop)

    def start(self):
        WORKER_LOG.parent.mkdir(exist_ok=True)
        self.log = open(WORKER_LOG, "w")
        print(f"Loading {self.model} (MLX)...", flush=True)
        self.process = subprocess.Popen(
            [str(mlx_python()), "-B", str(WORKER), self.adapter],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
            env={**os.environ, "QWEN_MODEL": self.model},
        )
        self._read(LOAD_TIMEOUT)

    def stop(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None

    def _read(self, timeout):
        ready, _, _ = select.select([self.process.stdout], [], [], timeout)
        if not ready:
            self.stop()
            raise RuntimeError("The model took too long to answer.")
        line = self.process.stdout.readline()
        if not line:   # the worker crashed; the log says why
            self.stop()
            raise RuntimeError(f"The model worker stopped (see {WORKER_LOG}).")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def _ask(self, messages, **mode):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self.start()
            try:
                self.process.stdin.write(json.dumps({"messages": messages, **mode}) + "\n")
                self.process.stdin.flush()
            except BrokenPipeError:
                self.stop()
                raise RuntimeError(f"The model worker stopped (see {WORKER_LOG}).")
            return self._read(REPLY_TIMEOUT)["answer"]

    def answer(self, messages):
        """A student-facing answer. With an adapter loaded, the adapter writes it; otherwise base Qwen.
        Returns "" if the model ran out of tokens before finishing."""
        reply = self._ask(messages, base=self.adapter == "none")
        return reply.rsplit("</think>", 1)[-1].strip()

    def base_answer(self, messages):
        """An answer from the base model, even when an adapter is loaded (hints, comparisons)."""
        return self._ask(messages, base=True).rsplit("</think>", 1)[-1].strip()

    def classify(self, messages):
        """A short label from the base model (temperature 0, thinking off)."""
        return self._ask(messages, classify=True).rsplit("</think>", 1)[-1].strip()
