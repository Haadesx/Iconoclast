# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest

from scripts.check_distribution_inventory import check_inventory


class DistributionInventoryTests(unittest.TestCase):
    def test_exact_files_and_allowed_directories(self):
        expected = {"package/LICENSE"}
        check_inventory(["package/LICENSE"], ["package"], expected, "test")
        for files, directories, error in (
            ([], ["package"], "missing=.*LICENSE"),
            (["package/LICENSE", "package/synthetic.txt"], ["package"], "extra=.*synthetic"),
            (["package/LICENSE"], ["package", "synthetic"], "extra=.*synthetic"),
            (["package/LICENSE", "package/LICENSE"], ["package"], "duplicates=True"),
        ):
            with self.subTest(files=files, directories=directories):
                with self.assertRaisesRegex(ValueError, error):
                    check_inventory(files, directories, expected, "test")
