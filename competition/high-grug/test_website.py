"""Regression tests for split integrity and independent HTML scoring."""

import json
import unittest

from website import FEATURES, HELD_OUT, SIGNS, example_html, failed_checks, review_packet, train_rows


class WebsiteProtocolTest(unittest.TestCase):
    def test_training_excludes_demo_titles_and_feature_compositions(self):
        rows = train_rows()
        self.assertEqual(len(rows), 3200)
        serial = [json.dumps(row, ensure_ascii=False) for row in rows]
        self.assertEqual(len(set(serial)), len(rows))
        for title, features in HELD_OUT:
            target = "".join(SIGNS[key] for key in ("brief", "website", *features, "end"))
            self.assertFalse(any(title in row or target in row for row in serial))

    def test_static_checks_detect_each_removed_requirement(self):
        title = "Moon Garden"
        features = tuple(FEATURES)
        self.assertEqual(failed_checks(example_html(title, features, 0), title, features), [])
        for dropped in features:
            candidate = example_html(title, [key for key in features if key != dropped], 0)
            with self.subTest(dropped=dropped):
                self.assertEqual(failed_checks(candidate, title, features), [dropped])
                self.assertNotEqual(review_packet([dropped]), review_packet([]))

    def test_misplaced_heading_and_broken_nav_do_not_pass(self):
        title = "Moon Garden"
        features = ("nav",)
        source = example_html(title, features, 0)
        candidate = source.replace('id="visit"', 'id="elsewhere"').replace(
            f"<main><h1>{title}</h1>", f"<h1>{title}</h1><main>"
        )
        self.assertEqual(failed_checks(candidate, title, features), ["main", "nav"])


if __name__ == "__main__":
    unittest.main()
