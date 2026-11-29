"""Terminal chat for the ECE 110 tutor.

All the tutor logic now lives in tutor.py (the Tutor class). This file only reads
questions, handles /lab, and prints the replies.

Run with the base model through Ollama:
    python src/rag/rag_chat_version2.py
Run with the fine-tuned adapter:
    python src/rag/sections_hybrid_tutor.py
"""
import requests

from tutor import (  # noqa: F401  (format_history is imported from here by older scripts)
    ANSWER_CHECK, GENERAL, SEARCH, FOLLOWUP, Tutor, format_history,
)

# SETTINGS
CHUNKS_VERSION = "sections"   # "sections" or "pages"
SEARCH_MODE = "hybrid"        # "dense", "bm25" or "hybrid"

HEADERS = {
    ANSWER_CHECK: "--- ANSWER CHECK ---",
    GENERAL: "--- GENERAL KNOWLEDGE ---",
    SEARCH: "--- QWEN RESPONSE ---",
    FOLLOWUP: "--- QWEN RESPONSE ---",
}


def print_reply(reply):
    header = HEADERS.get(reply.route)
    print(f"\n{header}\n{reply.answer}" if header else f"\n{reply.answer}")
    if reply.sources:
        print("\n--- RETRIEVED SOURCES ---")
        for i, source in enumerate(reply.sources, 1):
            print(f"[{i}] {source['source']}, page {source['page']}, {source.get('section', '-')}")
    print(f"({reply.route}{', guarded' if reply.guarded else ''}, {reply.seconds} s)")


def main(
    chunks_version=CHUNKS_VERSION, search_mode=SEARCH_MODE, generate_reply=None,
    route_request=None, verify_reply=None, general_reply=None, **options,
):
    """options: any other Tutor setting, e.g. topic_check=..., leak_check=..."""
    tutor = Tutor(
        chunks_version=chunks_version, search_mode=search_mode, generate_reply=generate_reply,
        route_request=route_request, verify_reply=verify_reply, general_reply=general_reply, **options,
    )
    print(f"RAG retrieval ready ({chunks_version}, {search_mode}).")
    lab_options = ", ".join(map(str, tutor.labs))
    lab = None
    print("Type /lab followed by a lab number to switch labs.")

    while True:
        question = input("\nQuestion (or quit): ").strip()
        if question.lower() == "quit":
            break

        command, _, argument = question.partition(" ")
        if command.casefold() == "/lab":
            selection = argument.strip()
        elif lab is None:
            selection = input(f"Current lab (indexed: {lab_options}): ").strip()
        else:
            selection = None

        if selection is not None:
            if selection not in {str(number) for number in tutor.labs}:
                print(f"Choose an indexed lab: {lab_options}.")
                continue
            lab = int(selection)
            if command.casefold() == "/lab":
                print(f"Switched to Lab {lab}.")
                continue

        try:
            print_reply(tutor.ask(question, lab))
        except requests.exceptions.RequestException:
            print("Cannot connect to Ollama. Is it running?")
        except RuntimeError as error:
            print(f"Could not generate a tutor reply: {error}")


if __name__ == "__main__":
    main()