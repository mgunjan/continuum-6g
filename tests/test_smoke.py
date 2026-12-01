"""Smoke test for continuum-6g package import."""

import unittest

import continuum6g


class TestPackageSmoke(unittest.TestCase):
    def test_version_defined(self) -> None:
        self.assertTrue(continuum6g.__version__)


if __name__ == "__main__":
    unittest.main()
