import unittest
from unittest.mock import patch

from rag_from_scratch.rag import ask_rag, chunk_text, simple_retrieve


class RagTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(chunk_text("abcdef", 4, 2), ["abcd", "cdef"])
        self.assertEqual(chunk_text(""), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("abc", 2, 2)

    def test_ranking(self):
        chunks = ["SRAM", "ESP32-S3 SRAM", "Flash"]
        self.assertEqual(simple_retrieve("esp32-s3 SRAM?", chunks, 1), [chunks[1]])

    @patch("rag_from_scratch.rag.genai.Client")
    def test_no_match(self, client):
        self.assertIn("could not find", ask_rag("wifi", ["flash"]))
        client.assert_not_called()

    @patch.dict("os.environ", GEMINI_API_KEY="test")
    @patch("rag_from_scratch.rag.genai.Client")
    def test_prompt(self, client):
        generate = client.return_value.__enter__.return_value.models.generate_content
        generate.return_value.text = "84 MHz"
        self.assertEqual(ask_rag("clock?", ["clock 84 MHz", "unrelated"]), "84 MHz")
        prompt = generate.call_args.kwargs["contents"]
        self.assertIn("clock 84 MHz", prompt)
        self.assertNotIn("unrelated", prompt)
