import unittest

from evalforge.local_metrics import LocalEntailmentModel, batch_for_memory


class RuntimePolicyTests(unittest.TestCase):
    def test_batch_budget_uses_free_memory(self):
        mib = 1024**2
        self.assertEqual(batch_for_memory(None), 8)
        self.assertEqual(batch_for_memory(100 * mib), 1)
        self.assertEqual(batch_for_memory(1024 * mib), 4)
        self.assertEqual(batch_for_memory(40 * 1024 * mib), 32)

    def test_invalid_label_mapping_fails_without_loading_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            LocalEntailmentModel(None, "cpu", 1, 1)
        with self.assertRaisesRegex(ValueError, "range"):
            LocalEntailmentModel(None, "cpu", 1, 4)
