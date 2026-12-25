"""Keep the deployed page in sync with its template and public fixtures."""

import re
import unittest
from pathlib import Path

from scripts.build_demo import build_page


class PagesTests(unittest.TestCase):
    def test_demo_is_current(self):
        published = Path(__file__).resolve().parents[1] / "docs" / "index.html"

        def stable(html):
            # Python versions can ship different Unicode case-folding tables.
            return re.sub(r"^const folds=.*;$", "const folds={};", html, flags=re.M)

        self.assertTrue(
            stable(published.read_text(encoding="utf8")) == stable(build_page()),
            "Regenerate docs/index.html with python -m scripts.build_demo",
        )
