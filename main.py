"""
AI Document Intelligence System — CLI Entry Point

Provides a command-line interface for testing the RAG pipeline
without the Streamlit UI. Supports interactive multi-turn Q&A
with conversation memory.

Usage:
    python main.py --pdf data/sample.pdf --query "What is this document about?"
    python main.py --query "What is machine learning?"
    python main.py --pdf data/sample.pdf --interactive
"""

import argparse
import sys

from utils.logger import get_logger

logger = get_logger(__name__)


def main():
    """CLI entry point for the RAG pipeline."""
    parser = argparse.ArgumentParser(
        description="AI Document Intelligence System — RAG Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --pdf data/sample.pdf --query "Summarize this document"
  python main.py --query "What is artificial intelligence?"
  python main.py --pdf data/sample.pdf --interactive
        """,
    )

    parser.add_argument(
        "--pdf",
        type=str,
        help="Path to a PDF file to ingest.",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Question to ask.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter interactive Q&A mode after ingestion.",
    )

    args = parser.parse_args()

    if not args.pdf and not args.query:
        parser.print_help()
        sys.exit(0)

    # Import here to avoid slow imports when just checking --help
    from rag.pipeline import RAGPipeline

    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║        AI Document Intelligence System — RAG Pipeline       ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    try:
        pipeline = RAGPipeline()
    except Exception as e:
        print(f"\n❌ Failed to initialize pipeline: {e}")
        sys.exit(1)

    # Ingest PDF if provided
    if args.pdf:
        print(f"📄 Ingesting: {args.pdf}")
        result = pipeline.ingest_pdf(args.pdf)
        print(f"   Status: {result['status']}")
        if result.get("cached"):
            print(f"   ⚡ {result['message']}\n")
        else:
            print(f"   {result['message']}\n")

        if result["status"] == "error":
            sys.exit(1)

    # Chat history for conversational context
    chat_history = []

    # Answer a single query
    if args.query:
        print(f"❓ Query: {args.query}")
        result = pipeline.query(args.query, chat_history=chat_history)
        print(f"🔀 Route: {result['route'].upper()}")
        print(f"\n💡 Answer:\n{result['answer']}")

        if result["sources"]:
            print(f"\n📚 Sources ({len(result['sources'])} chunks):")
            for i, src in enumerate(result["sources"], 1):
                preview = src["content"][:120].replace("\n", " ")
                print(f"   [{i}] (score: {src['score']}) {preview}...")

        # Save to history
        chat_history.append({
            "question": args.query,
            "answer": result["answer"],
        })
        print()

    # Interactive mode with conversation memory
    if args.interactive:
        print("🔁 Interactive mode — type 'quit' to exit.")
        print("   Chat history is maintained across questions.\n")

        while True:
            try:
                question = input("❓ Ask: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n👋 Goodbye!")
                break

            if question.lower() in ("quit", "exit", "q"):
                print("👋 Goodbye!")
                break

            if not question:
                continue

            result = pipeline.query(question, chat_history=chat_history)
            print(f"🔀 [{result['route'].upper()}]")
            print(f"💡 {result['answer']}\n")

            # Accumulate chat history for follow-ups
            chat_history.append({
                "question": question,
                "answer": result["answer"],
            })


if __name__ == "__main__":
    main()
