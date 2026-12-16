"""Verify that installed-package resource lookup finds every prompt."""

import importlib.resources
import unittest


class PackageResourceTest(unittest.TestCase):
    def test_all_criterion_prompt_files_are_packaged(self) -> None:
        root = importlib.resources.files("llm_eval").joinpath("prompts")
        for criterion in (
            "node_precision", "node_recall", "edge_precision", "edge_recall"
        ):
            resource = root.joinpath(f"{criterion}.md")
            self.assertTrue(resource.is_file(), resource)
            self.assertIn("# Expected Output Format", resource.read_text(encoding="utf-8"))
        self.assertEqual(
            sorted(item.name for item in root.iterdir() if item.name.endswith(".md")),
            [f"{criterion}.md" for criterion in (
                "edge_precision", "edge_recall", "node_precision", "node_recall"
            )],
        )


if __name__ == "__main__":
    unittest.main()

