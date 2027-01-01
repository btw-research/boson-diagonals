"""Run with PYTHONPATH=src python3 -B -m unittest discover -s tests."""

import unittest

from boson_diagonals import Diagonal, audit_diagonal


class DiagonalTests(unittest.TestCase):
    def test_onsite_before_division_by_two(self):
        # Eleven particles form 55 pairs. A twelfth adds 11 more.
        for n, exact, sites in [(11, 220, ()), (12, 264, (0,))]:
            with self.subTest(n=n):
                row = audit_diagonal((n,), n_max=12, index_bits=8, U=4, V=1)
                self.assertEqual(row, Diagonal(exact, 0, sites, ()))
                self.assertEqual(row.total, exact)

    def test_split_across_two_sites(self):
        for bits, edges in [(8, ((0, 1),)), (16, ())]:
            with self.subTest(bits=bits):
                row = audit_diagonal((11, 12), n_max=23, index_bits=bits, U=0, V=1)
                self.assertEqual(row, Diagonal(0, 132, (), edges))

    def test_open_path_counts_each_bond_once(self):
        # Four same-site pairs and two bonds with 2 and 3 cross-site pairs.
        row = audit_diagonal([2, 1, 3], n_max=3, index_bits=8, U=-3, V=2)
        self.assertEqual(row, Diagonal(-12, 10, (), ()))
        self.assertEqual(row.total, -2)

    def test_sum_and_scaled_values_can_exceed_the_index_limit(self):
        row = audit_diagonal((11, 11, 11), n_max=11, index_bits=8, U=3, V=2)
        self.assertEqual(row, Diagonal(495, 484, (), ()))

    def test_zero_and_disabled_interactions(self):
        row = audit_diagonal((0,), n_max=0, index_bits=8, U=1, V=1)
        self.assertEqual(row, Diagonal(0, 0, (), ()))
        row = audit_diagonal((12, 12), n_max=12, index_bits=8, U=0, V=0)
        self.assertEqual(row, Diagonal(0, 0, (), ()))
        row = audit_diagonal((0, 12, 12), n_max=12, index_bits=8, U=1, V=0)
        self.assertEqual(row, Diagonal(132, 0, (1, 2), ()))

    def test_two_wrong_products_can_give_the_right_total(self):
        # Both products of 132 would wrap to -124. Their coefficients are +1 and -1.
        row = audit_diagonal((12, 11), n_max=12, index_bits=8, U=2, V=-1)
        self.assertEqual(row, Diagonal(242, -132, (0,), ((0, 1),)))
        self.assertEqual(row.total, 110)

    def test_exact_zero_keeps_both_risks(self):
        row = audit_diagonal((12, 12), n_max=12, index_bits=8, U=12, V=-11)
        self.assertEqual(row, Diagonal(1584, -1584, (0, 1), ((0, 1),)))
        self.assertEqual(row.total, 0)

    def test_product_that_would_wrap_to_zero(self):
        row = audit_diagonal((16, 16, 8), n_max=16, index_bits=8, U=0, V=1)
        self.assertEqual(row, Diagonal(0, 384, (), ((0, 1), (1, 2))))

    def test_signed_product_boundary_and_largest_index(self):
        for bits, limit in [
            (8, 127),
            (16, 32_767),
            (32, 2_147_483_647),
            (64, 9_223_372_036_854_775_807),
        ]:
            with self.subTest(bits=bits):
                row = audit_diagonal((1, limit), n_max=limit, index_bits=bits, U=0, V=1)
                self.assertEqual(row, Diagonal(0, limit, (), ()))
                row = audit_diagonal((2, limit), n_max=limit, index_bits=bits, U=0, V=1)
                self.assertEqual(row, Diagonal(0, 2 * limit, (), ((0, 1),)))

    def test_next_onsite_boundary(self):
        for n, exact, sites in [(181, 32_580, ()), (182, 32_942, (0,))]:
            with self.subTest(n=n):
                row = audit_diagonal((n,), n_max=182, index_bits=16, U=2, V=0)
                self.assertEqual(row, Diagonal(exact, 0, sites, ()))

    def test_odd_pair_count_beyond_float_precision(self):
        n = 1_000_000_003
        row = audit_diagonal((n,), n_max=n, index_bits=64, U=1, V=0)
        self.assertEqual(row, Diagonal(500_000_002_500_000_003, 0, (), ()))

    def test_reject_invalid_inputs(self):
        valid = dict(state=(1,), n_max=12, index_bits=8, U=1, V=1)
        for key, value, error in [
            ("state", (), ValueError),
            ("state", "1", TypeError),
            ("state", (1, True), TypeError),
            ("state", (1.0,), TypeError),
            ("state", (-1,), ValueError),
            ("state", (1, 13), ValueError),
            ("n_max", False, TypeError),
            ("n_max", -1, ValueError),
            ("n_max", 128, ValueError),
            ("index_bits", 8.0, TypeError),
            ("index_bits", 24, ValueError),
            ("U", True, TypeError),
            ("V", 1.5, TypeError),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(error):
                audit_diagonal(**(valid | {key: value}))
