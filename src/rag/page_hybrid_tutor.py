"""Run the ECE 110 tutor with page-based hybrid retrieval."""

from rag_chat_version2 import main


if __name__ == "__main__":
    main(chunks_version="pages", search_mode="hybrid")
