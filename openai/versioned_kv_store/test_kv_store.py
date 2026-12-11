import os
import tempfile
import threading
import unittest

from kv_store import CorruptedDataError, VersionedKVStore


class TestVersionedKVStore(unittest.TestCase):
    def test_versioned_get_and_set(self):
        kv = VersionedKVStore()
        kv.set("foo", "v1", 10)
        kv.set("foo", "v2", 20)
        kv.set("foo", "v1.5", 15)  # out-of-order insert

        self.assertIsNone(kv.get("foo", 9))
        self.assertEqual(kv.get("foo", 10), "v1")
        self.assertEqual(kv.get("foo", 14), "v1")
        self.assertEqual(kv.get("foo", 15), "v1.5")
        self.assertEqual(kv.get("foo", 20), "v2")
        self.assertEqual(kv.get("foo", 999), "v2")
        self.assertEqual(kv.get("foo"), "v2")

        # Overwrite same timestamp
        kv.set("foo", "v2_updated", 20)
        self.assertEqual(kv.get("foo", 20), "v2_updated")

    def test_binary_safe_serialization_with_arbitrary_characters(self):
        kv = VersionedKVStore()
        tricky_keys = [
            "",
            "key\x00with\x00nulls",
            "key\nwith\r\nnewlines,commas:colons",
            "unicode_🔑_日本語",
        ]
        tricky_vals = [
            "",
            "\x00\x01\x02\xff",
            '{"not": "json", "broken": [1, 2',
            "multi\nline\tvalue",
        ]
        for idx, (k, v) in enumerate(zip(tricky_keys, tricky_vals)):
            kv.set(k, v, idx * 10 - 5)  # includes negative timestamp

        raw = kv.serialize()
        restored = VersionedKVStore.deserialize(raw)

        for idx, (k, v) in enumerate(zip(tricky_keys, tricky_vals)):
            self.assertEqual(restored.get(k, idx * 10 - 5), v)

    def test_corrupted_payload_raises(self):
        kv = VersionedKVStore()
        kv.set("a", "b", 1)
        raw = kv.serialize()
        with self.assertRaises(CorruptedDataError):
            VersionedKVStore.deserialize(raw[:-2])
        with self.assertRaises(CorruptedDataError):
            VersionedKVStore.deserialize(b"BAD!" + raw[4:])
        with self.assertRaises(CorruptedDataError):
            VersionedKVStore.deserialize(raw + b"extra")

    def test_file_persistence(self):
        kv = VersionedKVStore()
        kv.set("alpha", "one", 1)
        kv.set("alpha", "two", 2)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "store.bin")
            kv.save_to_file(path)
            loaded = VersionedKVStore.load_from_file(path)
            self.assertEqual(loaded.get("alpha", 1), "one")
            self.assertEqual(loaded.get("alpha", 2), "two")

    def test_concurrent_writers(self):
        kv = VersionedKVStore()
        errors: list[Exception] = []

        def worker(tid: int):
            try:
                for i in range(50):
                    kv.set(f"k{tid}", f"v{i}", i)
                    _ = kv.get(f"k{tid}", i)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        for tid in range(8):
            self.assertEqual(kv.get(f"k{tid}", 49), "v49")


if __name__ == "__main__":
    unittest.main()
