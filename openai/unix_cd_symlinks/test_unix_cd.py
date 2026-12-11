import unittest

from unix_cd import SymlinkLoopError, cd


class TestUnixCD(unittest.TestCase):
    def test_basic_relative_and_absolute(self):
        self.assertEqual(cd("/foo/bar", "baz"), "/foo/bar/baz")
        self.assertEqual(cd("/foo/bar", "../baz"), "/foo/baz")
        self.assertEqual(cd("/foo/bar", "../../.."), "/")
        self.assertEqual(cd("/foo/bar", "/a/./b/../c//"), "/a/c")

    def test_home_directory(self):
        self.assertEqual(cd("/var/log", "~", home_dir="/home/alice"), "/home/alice")
        self.assertEqual(cd("/var/log", "~/docs/../bin", home_dir="/home/alice"), "/home/alice/bin")
        self.assertEqual(cd("/var/log", "", home_dir="/home/alice"), "/home/alice")

    def test_symlink_longest_prefix_and_chaining(self):
        links = {
            "/foo/bar": "/abc",
            "/foo/bar/baz": "/xyz",
            "/xyz": "/final/dest",
        }
        self.assertEqual(cd("/foo", "bar/qux", symlinks=links), "/abc/qux")
        self.assertEqual(cd("/foo", "bar/baz/file", symlinks=links), "/final/dest/file")

    def test_relative_symlink_target(self):
        links = {"/a/b/link": "../real"}
        self.assertEqual(cd("/a/b", "link/sub", symlinks=links), "/a/real/sub")

    def test_symlink_cycle_detection(self):
        links = {
            "/a": "/b",
            "/b": "/c",
            "/c": "/a",
        }
        with self.assertRaises(SymlinkLoopError):
            cd("/", "a/foo", symlinks=links)


if __name__ == "__main__":
    unittest.main()
