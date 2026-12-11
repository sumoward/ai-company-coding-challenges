import json
import os
import tempfile
import unittest

from resumable_iterator import (
    ListResumableIterator,
    MultiFileJsonIterator,
    Nested2DResumableIterator,
)


def assert_all_checkpoints_resumable(test_case: unittest.TestCase, factory, expected: list):
    """Verify saving & restoring state at EVERY position (including start & end) matches expected."""
    it = factory()
    states = [it.get_state()]
    collected = []
    for item in it:
        collected.append(item)
        states.append(it.get_state())
    test_case.assertEqual(collected, expected)

    # Restore each checkpoint into a fresh iterator and verify remaining items
    for i, st in enumerate(states):
        restored = factory()
        restored.set_state(st)
        test_case.assertEqual(list(restored), expected[i:])

    # Also test rewinding an exhausted iterator back to every checkpoint
    for i, st in enumerate(states):
        it.set_state(st)
        test_case.assertEqual(list(it), expected[i:])


class TestResumableIterator(unittest.TestCase):
    def test_list_iterator_all_states(self):
        assert_all_checkpoints_resumable(
            self, lambda: ListResumableIterator([10, 20, 30, 40]), [10, 20, 30, 40]
        )
        assert_all_checkpoints_resumable(self, lambda: ListResumableIterator([]), [])

    def test_multi_file_json_iterator_with_empty_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = []
            payloads = ["[]", "[1, 2]", "", "[]", "[3]", "[4, 5]", "[]"]
            for idx, content in enumerate(payloads):
                p = os.path.join(tmpdir, f"f{idx}.json")
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(content)
                files.append(p)

            assert_all_checkpoints_resumable(
                self, lambda: MultiFileJsonIterator(files), [1, 2, 3, 4, 5]
            )

    def test_nested_2d_iterator(self):
        matrix = [[], [1, 2], [], [], [3], [4, 5, 6], []]
        assert_all_checkpoints_resumable(
            self, lambda: Nested2DResumableIterator(matrix), [1, 2, 3, 4, 5, 6]
        )


if __name__ == "__main__":
    unittest.main()
