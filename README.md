# RAG from Scratch

Ask questions about a UTF-8 text file and inspect the passages selected for Gemini. The included [notes](notes.txt) compare three microcontrollers, so you can try retrieval before setting up an API key.

## Try retrieval locally

With Python 3.11+ and [uv](https://docs.astral.sh/uv/) installed, run these commands from the repository root.

```sh
uv sync --locked
uv run rag-from-scratch --retrieve-only "ESP32-S3"
```

Look for the passage mentioning **240 MHz** and **512 KB of internal SRAM**. This mode prints the matching text without calling Gemini.

## Generate an answer

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` to your own key. Set `GEMINI_MODEL` to a text generation model available to your account. The sample model ID comes from the original demo.

```sh
uv run rag-from-scratch "How much SRAM does the ESP32-S3 have?"
uv run rag-from-scratch --file notes.txt "STM32F401RE clock speed?"
```

Omit the question for an interactive prompt. The original `uv run basic_rag.py` command works too.

Generation sends the question and retrieved passages to Gemini and may incur API charges. Use `--retrieve-only` for sensitive documents. Keep your key in the ignored `.env` file.

## How retrieval works

1. Split the document into 300-character chunks with a 50-character overlap.
2. Score each chunk by the number of distinct words it shares with the question. Matching ignores case and preserves hyphenated names such as ESP32-S3.
3. Keep up to two positive scores, breaking ties in document order. If nothing matches, skip the API call.
4. Ask Gemini to answer from those passages and flag missing information.

The [implementation](src/rag_from_scratch/rag.py) uses plain Python for retrieval. Common words can pull in unrelated text, synonyms may be missed, and chunk boundaries can split sentences. Check the passages when an answer looks surprising.

## Tests

```sh
uv run python -m unittest discover -s tests -v
```

The tests cover chunk boundaries, invalid overlap, ranking, missing matches and prompt construction. They mock Gemini and require no key.
