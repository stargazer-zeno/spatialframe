"""Test MQ157 vocabulary comparisons using synthetic rows, without network or images.

Run python -B -m unittest discover -s tests -p 'test_mq157_vocabulary.py' -v.
"""
import tempfile
import unittest
from pathlib import Path

from scripts import mq157_vocabulary as vocab


class VocabularyTest(unittest.TestCase):
    def test_filter_and_multi_subject(self):
        labels = dict(a="Man", b="Woman", x="Tennis racket", y="Boy")
        triples = [("a", "x", "holds"), ("b", "x", "holds"),
                   ("a", "y", "holding_hands"), ("a", "x", "plays")]
        self.assertEqual(vocab.held(triples, labels), {"tennis racket": {"Man", "Woman"}})

    def test_duplicate_relation(self):
        with self.assertRaises(ValueError):
            vocab.held([("a", "x", "holds")]*2, dict(a="Man", x="Ball"))

    def test_ambiguous_display_name(self):
        with self.assertRaises(ValueError):
            vocab.held([("a", "x", "holds"), ("a", "y", "holds")],
                       dict(a="Man", x="Baseball bat", y="Baseball_bat"))

    def test_no_synonyms_or_partial_matches(self):
        targets = {"tennis racket": set("abcd"), "coffee cup": {"a"}, "mobile phone": {"a"}}
        result = vocab.compare({"Tennis_racket": 2, "cup": 4, "cell_phone": 1}, targets)
        self.assertEqual(result["hico_pairs"], 7)
        self.assertEqual(result["hico_pairs_with_matching_name"], 2)
        self.assertEqual(result["across_all_four_subject_labels"], ["Tennis_racket"])
        self.assertEqual(result["no_exact_match"], ["cell_phone", "cup"])

    def test_changed_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / vocab.TRIPLES).write_text("example", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "version"):
                vocab.read(Path(folder), vocab.TRIPLES)
