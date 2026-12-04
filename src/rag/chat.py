"""Terminal chat with the ECE 110 lab manual assistant. Run from the project folder:
    HF_HUB_OFFLINE=1 python -B src/rag/chat.py
Add --debug to see the passages found, the answer/abstain decision and Qwen's raw reply.
Commands: /lab N (switch lab), /reset (forget the conversation), quit
"""
import argparse
import logging

from assistant import build_assistant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="show search results, the gate decision and raw replies")
    parser.add_argument("--model", help="MLX model to answer with, e.g. Qwen/Qwen3-4B-MLX-4bit (default: Qwen3-1.7B)")
    args = parser.parse_args()
    if args.debug:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("  · %(message)s"))
        logging.getLogger("assistant").addHandler(handler)
        logging.getLogger("assistant").setLevel(logging.DEBUG)
    assistant = build_assistant(model=args.model)
    labs = ", ".join(map(str, assistant.labs))
    lab = None
    print(f"ECE 110 lab manual assistant. Indexed labs: {labs}. Commands: /lab N, /reset, quit")
    while True:
        if lab is None:
            choice = input(f"Which lab are you working on? ({labs}): ").strip()
            if choice.isdigit() and int(choice) in assistant.labs:
                lab = int(choice)
            else:
                print(f"Choose one of: {labs}")
            continue
        question = input(f"\n[Lab {lab}] Question: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if question.lower() == "/reset":
            assistant.reset()
            print("Conversation cleared.")
            continue
        if question.lower().startswith("/lab"):
            choice = question[4:].strip()
            if choice.isdigit() and int(choice) in assistant.labs:
                lab = int(choice)
                print(f"Switched to Lab {lab}.")
            else:
                print(f"Choose one of: {labs}")
            continue
        try:
            reply = assistant.ask(question, lab)
        except RuntimeError as error:
            print(f"Could not answer: {error}")
            continue
        print(f"\n{reply.answer}")
        for i, source in enumerate(reply.sources if reply.route == "ANSWERED" else [], 1):
            print(f"  [{i}] {source['source'].split('/')[-1]}, page {source['page']}, {source.get('section') or ''}")
        print(f"({reply.route}, {reply.seconds} s)")


if __name__ == "__main__":
    main()
