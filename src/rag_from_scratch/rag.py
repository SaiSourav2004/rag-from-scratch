import argparse
import os
import re
from dotenv import load_dotenv
from google import genai



def load_document(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Expected 0 <= overlap < chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+(?:-\w+)*", text.lower()))


def simple_retrieve(query: str, chunks: list[str], top_k: int = 2) -> list[str]:
    if top_k <= 0:
        return []
    query_words = words(query)
    scored_chunks = []

    for chunk in chunks:
        chunk_words = words(chunk)
        overlap_count = len(query_words.intersection(chunk_words))
        scored_chunks.append((overlap_count, chunk))

    # Sort highest score first and return top_k chunks
    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for score, chunk in scored_chunks[:top_k] if score > 0]


def ask_rag(query: str, chunks: list[str]) -> str:
    relevant_chunks = simple_retrieve(query, chunks)

    if not relevant_chunks:
        return "I could not find relevant information in the document."

    context = "\n---\n".join(relevant_chunks)
    prompt = f"""
Answer the user's question using ONLY the context below.
If the answer is not in the context, say "Not found in document."

Context:
{context}

Question: {query}
"""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY in .env or use --retrieve-only.")
    with genai.Client(api_key=key) as client:
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL") or "gemini-4-hydrogen",
            contents=prompt,
        )
    return response.text or "Gemini returned no text."


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about a text file.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--file", default="notes.txt")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    try:
        chunks = chunk_text(load_document(args.file))
        query = args.question or input(f"Ask a question about {args.file}: ")
        if args.retrieve_only:
            print("\n---\n".join(simple_retrieve(query, chunks)) or "No matches.")
            return
        load_dotenv(".env")
        print(ask_rag(query, chunks))
    except genai.errors.APIError as exc:
        parser.error(f"Gemini API error {exc.code}. Check your model, key and quota.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
