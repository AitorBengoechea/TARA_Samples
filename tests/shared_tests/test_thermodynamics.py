"""Shared native values contract; owner-specific scientific policy stays outside."""
import unittest
import numpy as np

from tara_samples._shared.thermodynamics import checked_native_values
from tara_samples.selection.thermodynamic_scan import _validate_batch


class NativeValuesTests(unittest.TestCase):
    def test_float64_shape_order_and_scale(self):
        values = np.array([[1., 2.], [3., 4.]], dtype=np.float64)
        self.assertIs(checked_native_values(values, (2, 2), invalid="invalid"), values)
        for dtype in (np.int32, np.float32):
            result = checked_native_values(values.astype(dtype), (2, 2), invalid="invalid")
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_array_equal(result, values)

    def test_invalid_shapes_types_and_finiteness(self):
        cases = (np.ones((1, 2)), np.ones((2, 1)), np.ones((2, 2), complex),
                 np.ones((2, 2), bool), np.full((2, 2), "1"), np.ones((2, 2), object))
        for values in cases:
            with self.subTest(dtype=values.dtype, shape=values.shape), self.assertRaisesRegex(ValueError, "invalid"):
                checked_native_values(values, (2, 2), invalid="invalid")
        for values in (np.full((2, 2), np.nan), np.full((2, 2), np.inf)):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                checked_native_values(values, (2, 2), invalid="invalid", nonfinite="nonfinite")

    def test_consumer_retains_id_binding(self):
        values = np.ones((2, 2))
        for ids in ([1., 2.], [2, 1], [1, 1], [[1], [2]]):
            with self.assertRaisesRegex(ValueError, "sample IDs"):
                _validate_batch(ids, values, 1, 3, 2)
        ids, result = _validate_batch(np.array([1, 2]), values, 1, 3, 2)
        np.testing.assert_array_equal(ids, [1, 2])
        self.assertIs(result, values)
