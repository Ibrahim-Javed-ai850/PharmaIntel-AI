"""Basic smoke tests for text cleaning and overlap chunking."""
import unittest
from rag_pipeline import chunk_text, clean_text


class ChunkTests(unittest.TestCase):
    def test_empty_document(self):
        self.assertEqual(chunk_text("  \n "), [])

    def test_clean_text(self):
        self.assertEqual(clean_text("hello\n  world"), "hello world")

    def test_overlap(self):
        self.assertEqual(
            chunk_text("a b c d e f", chunk_size=4, overlap=2),
            ["a b c d", "c d e f"],
        )

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("a b c", chunk_size=2, overlap=2)


if __name__ == "__main__":
    unittest.main()
