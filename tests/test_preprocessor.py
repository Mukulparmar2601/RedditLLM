import unittest
import sys
sys.path.insert(0, '..')
from ingestion.preprocessor import TextPreprocessor


class TestPreprocessor(unittest.TestCase):
    def setUp(self):
        self.pp = TextPreprocessor()

    def test_removes_urls(self):
        result = self.pp.clean_reddit_text("Check https://google.com for details")
        self.assertNotIn("https://", result)
        self.assertIn("Check", result)

    def test_removes_markdown_links(self):
        result = self.pp.clean_reddit_text("[click here](http://example.com)")
        self.assertEqual(result, "click here")

    def test_removes_bold_formatting(self):
        result = self.pp.clean_reddit_text("this is **bold** text")
        self.assertEqual(result, "this is bold text")

    def test_removes_edit_sections(self):
        result = self.pp.clean_reddit_text("Python is great.\nEdit: thanks for gold!")
        self.assertNotIn("Edit:", result)
        self.assertIn("Python is great", result)

    def test_extracts_code_blocks(self):
        text, blocks = self.pp.extract_code_blocks("Use this:\n```python\nprint('hi')\n```\nDone.")
        self.assertEqual(len(blocks), 1)
        self.assertIn("print", blocks[0])
        self.assertIn("[CODE_BLOCK]", text)

    def test_short_text_not_chunked(self):
        chunks = self.pp.chunk_text("short text")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], "short text")

    def test_long_text_chunked(self):
        text = "A" * 600
        chunks = self.pp.chunk_text(text, chunk_size=500, overlap=50)
        self.assertTrue(len(chunks) >= 2)

    def test_filters_short_answers(self):
        raw = [{"text": "ok", "score": 5, "subreddit": "test",
                "post_title": "t", "url": "", "comment_id": "1"}]
        self.assertEqual(len(self.pp.process_answers(raw)), 0)

    def test_filters_deleted(self):
        raw = [{"text": "[deleted]", "score": 5, "subreddit": "test",
                "post_title": "t", "url": "", "comment_id": "1"}]
        self.assertEqual(len(self.pp.process_answers(raw)), 0)

    def test_processes_valid_answer(self):
        raw = [{"text": "Python is a great language for beginners because it has simple syntax and a huge community.",
                "score": 10, "subreddit": "learnpython",
                "post_title": "Best language?", "url": "http://reddit.com",
                "comment_id": "abc123"}]
        result = self.pp.process_answers(raw)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["metadata"]["subreddit"], "learnpython")


if __name__ == "__main__":
    unittest.main()