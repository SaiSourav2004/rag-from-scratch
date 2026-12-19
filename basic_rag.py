import os
from dotenv import load_dotenv
from google import genai



# 1. Load your secret API key from .env
load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


# 2. LOAD: Read text from a local file
def load_document(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


# 3. CHUNK: Split long text into smaller overlapping pieces
def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


# 4. RETRIEVE (Simple Baseline): Score chunks by counting matching words
def simple_retrieve(query: str, chunks: list[str], top_k: int = 2) -> list[str]:
    query_words = set(query.lower().split())
    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        overlap_count = len(query_words.intersection(chunk_words))
        scored_chunks.append((overlap_count, chunk))

    # Sort highest score first and return top_k chunks
    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for score, chunk in scored_chunks[:top_k] if score > 0]


# 5. GENERATE: Ask Gemini using ONLY the retrieved chunks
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
    response = client.models.generate_content(
        model="gemini-4-hydrogen",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    raw_text = load_document("notes.txt")
    text_chunks = chunk_text(raw_text)
    print(f"Created {len(text_chunks)} chunks.\n")

    user_question = input("Ask a question about notes.txt: ")
    answer = ask_rag(user_question, text_chunks)
    print("\nAnswer:\n", answer)
