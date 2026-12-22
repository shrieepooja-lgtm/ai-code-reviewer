import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from review_engine import inspect_code, refactor_preview, train_model
from training_data import examples


class ReviewTests(unittest.TestCase):
    def test_nested_loop_is_located(self):
        result = inspect_code("for x in xs:\n    for y in ys:\n        print(x, y)")
        self.assertEqual(result["depth"], 2)
        self.assertEqual(result["findings"][0].line, 2)

    def test_repeated_sort_is_located(self):
        result = inspect_code("for x in xs:\n    print(sorted(ys))")
        self.assertEqual(result["findings"][0].line, 2)

    def test_simple_code_has_no_findings(self):
        self.assertEqual(inspect_code("def square(x):\n    return x * x")["findings"], [])

    def test_invalid_and_large_input(self):
        with self.assertRaises(SyntaxError):
            inspect_code("def broken(")
        with self.assertRaises(ValueError):
            inspect_code("x" * 30001)

    def test_refactor_preview_hoists_repeated_sort(self):
        code = "def rank(groups, values):\n    result = []\n    for group in groups:\n        result.append(sorted(values)[0] if values else None)\n    return result"
        preview = refactor_preview(code)
        self.assertIn("_cached_sorted_values = sorted(values)", preview)
        self.assertLess(preview.index("_cached_sorted_values ="), preview.index("for group"))
        compile(preview, "<preview>", "exec")

    def test_refactor_skips_visible_mutation(self):
        code = "for item in items:\n    values.append(item)\n    print(sorted(values))"
        self.assertIsNone(refactor_preview(code))

    def test_family_split_and_model(self):
        rows = examples()
        train = {row["family"] for row in rows if row["split"] == "train"}
        test = {row["family"] for row in rows if row["split"] == "test"}
        self.assertFalse(train & test)
        model = train_model()
        self.assertTrue(0 <= model.test_accuracy <= 1)
        scores = [model.score(inspect_code(code)["features"]) for code in (
            "for x in xs:\n    for y in ys:\n        print(x, y)",
            "def square(x):\n    return x * x",
        )]
        self.assertGreater(scores[0], scores[1])

    def test_streamlit_review(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
        app.button[0].click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any("Nested loop" in item.label for item in app.expander))


if __name__ == "__main__":
    unittest.main()
