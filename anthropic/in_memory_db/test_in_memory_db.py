import unittest
from in_memory_db import InMemoryDB


class TestInMemoryDB(unittest.TestCase):
    def test_level1_basic_crud(self):
        db = InMemoryDB()
        db.set("user1", "name", "Alice")
        db.set("user1", "role", "Engineer")
        self.assertEqual(db.get("user1", "name"), "Alice")
        self.assertIsNone(db.get("user1", "missing"))
        self.assertTrue(db.delete("user1", "name"))
        self.assertFalse(db.delete("user1", "name"))
        self.assertIsNone(db.get("user1", "name"))

    def test_level2_scan_and_prefix(self):
        db = InMemoryDB()
        db.set("k", "beta", "2")
        db.set("k", "alpha", "1")
        db.set("k", "albatross", "0")
        self.assertEqual(db.scan("k"), ["albatross(0)", "alpha(1)", "beta(2)"])
        self.assertEqual(db.scan_by_prefix("k", "al"), ["albatross(0)", "alpha(1)"])
        self.assertEqual(db.scan("missing"), [])

    def test_level3_ttl_expiration(self):
        db = InMemoryDB()
        db.set_at_with_ttl("a", "f1", "v1", timestamp=10, ttl=5)
        db.set_at("a", "f2", "v2", timestamp=10)
        self.assertEqual(db.get_at("a", "f1", timestamp=14), "v1")
        self.assertIsNone(db.get_at("a", "f1", timestamp=15))
        self.assertEqual(db.scan_at("a", timestamp=15), ["f2(v2)"])
        self.assertFalse(db.delete_at("a", "f1", timestamp=16))

    def test_level4_backup_and_restore_preserves_remaining_ttl(self):
        db = InMemoryDB()
        db.set_at_with_ttl("k1", "f1", "v1", timestamp=10, ttl=20)  # expires at 30
        db.set_at("k2", "f2", "v2", timestamp=12)
        self.assertEqual(db.backup(timestamp=15), 2)  # remaining ttl for f1 = 15

        db.delete_at("k2", "f2", timestamp=20)
        db.set_at("k3", "f3", "v3", timestamp=25)

        # Restore backup from t=15 at t=100 -> f1 should now expire at 100 + 15 = 115
        self.assertTrue(db.restore(timestamp=100, timestamp_to_restore=18))
        self.assertIsNone(db.get_at("k3", "f3", timestamp=100))
        self.assertEqual(db.get_at("k2", "f2", timestamp=100), "v2")
        self.assertEqual(db.get_at("k1", "f1", timestamp=114), "v1")
        self.assertIsNone(db.get_at("k1", "f1", timestamp=115))

    def test_level4_nested_transactions(self):
        db = InMemoryDB()
        db.set("k", "a", "1")
        db.begin()
        db.set("k", "a", "2")
        db.begin()
        db.set("k", "a", "3")
        self.assertEqual(db.get("k", "a"), "3")
        self.assertTrue(db.rollback())
        self.assertEqual(db.get("k", "a"), "2")
        self.assertTrue(db.commit())
        self.assertEqual(db.get("k", "a"), "2")
        self.assertFalse(db.rollback())


if __name__ == "__main__":
    unittest.main()
