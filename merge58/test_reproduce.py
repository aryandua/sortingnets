"""Check the certificate, the enumeration and a broken merge."""

import itertools
import json
import unittest

from merge58 import reproduce


class CertificateTest(unittest.TestCase):
    def test_product_matches_scalar_enumeration(self):
        widths = (2, 3, 1)
        bits = list(reproduce.packed_product(widths))
        for case, counts in enumerate(itertools.product(*(range(w + 1) for w in widths[::-1]))):
            expected = [int(j >= z) for w, z in zip(widths, counts[::-1]) for j in range(w)]
            self.assertEqual([(b >> case) & 1 for b in bits], expected)

    def test_certificate(self):
        reproduce.verify(json.loads(reproduce.RECORD.read_text()))

    def test_missing_merge_gate(self):
        network = json.loads(reproduce.RECORD.read_text())["nw"]
        with self.assertRaisesRegex(ValueError, "Inversion"):
            reproduce.check_product(reproduce.WIDTHS, network[sum(reproduce.SIZES) : -1])

    def test_wrong_depth(self):
        record = json.loads(reproduce.RECORD.read_text())
        record["D"] = 20
        with self.assertRaisesRegex(ValueError, "depth"):
            reproduce.verify(record)
