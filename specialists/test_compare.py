"""Check specialist routing and voting without fitting text models."""

import unittest
import numpy as np
from .compare import combine, variants, COUNTRY, RB, RIVALS, GROUPS


class SpecialistTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.base = rng.dirichlet(np.ones(6), 500)
        self.experts = {(family, genre, rival): rng.random(500)
                        for family in ["raw", "clean", "weighted_raw", "weighted_clean"]
                        for genre in [COUNTRY, RB] for rival in RIVALS}

    def test_only_top_two(self):
        top = np.argsort(-self.base, axis=1)[:, :2]
        for name, result in variants(self.base, self.experts):
            np.testing.assert_allclose(result.sum(1), 1)
            self.assertTrue((result >= 0).all())
            self.assertTrue((top == result.argmax(1)[:, None]).any(1).all())
            if name == "original":
                continue
            targets = GROUPS[name.split("_")[0]]
            eligible = np.isin(top, targets).any(1) & np.isin(top, RIVALS).any(1)
            np.testing.assert_array_equal(result[~eligible], self.base[~eligible])

    def test_majority(self):
        # Country versus pop. Both experts back country on row one only.
        p = np.array([[.4, .02, .5, .03, .02, .03]] * 2)
        experts = {("raw", COUNTRY, 2): np.array([.8, .8]),
                   ("clean", COUNTRY, 2): np.array([.6, .2])}
        result = combine(p, experts, [COUNTRY], "majority")
        np.testing.assert_array_equal(result.argmax(1), [COUNTRY, 2])
