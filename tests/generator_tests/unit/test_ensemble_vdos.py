"""Incremental empirical VDOS moments and HDF5 contract (no native TARA)."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tables

from dataset_generation.analysis.ensemble_vdos import EnsembleVDOSAccumulator
from dataset_generation.persistence.ensemble_vdos import write_ensemble_vdos, validate_stored_vdos
from tara_samples._shared.ensemble_vdos import FIELDS, read_ensemble_vdos, read_optional_ensemble_vdos


def oracle(grid, rows):
    """Independent dense control for a small accepted physical population."""
    grid = max([grid, *(x for x, _ in rows)], key=len)
    dense = np.zeros((len(rows), len(grid)), dtype=np.float64)
    for i, (_, y) in enumerate(rows):
        dense[i, :len(y)] = y
    return {"energy_ev": grid, "mean_per_ev": dense.mean(axis=0),
            "std_per_ev": dense.std(axis=0, ddof=0),
            "min_per_ev": dense.min(axis=0), "max_per_ev": dense.max(axis=0)}


class EnsembleVDOSAccumulatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.grid = np.arange(6, dtype=np.float64) * .01
        self.rows = [(self.grid[:3].copy(), np.array([0., 4., 1.])),
                     (self.grid.copy(), np.array([0., 2., 1., 6., 3., 1.])),
                     (self.grid[:4].copy(), np.array([0., 3., 4., 2.])),
                     (self.grid[:3].copy(), np.array([0., 4., 1.]))]

    def compare(self, actual, expected):
        np.testing.assert_array_equal(actual["energy_ev"], expected["energy_ev"])
        for name in FIELDS[1:3]:
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-12, atol=1e-12)
        for name in FIELDS[3:]:
            np.testing.assert_array_equal(actual[name], expected[name])

    def test_statistics_late_extension_and_batch_invariance(self):
        expected = oracle(self.grid[:3], self.rows)
        original = [(x.tobytes(), y.tobytes()) for x, y in self.rows]
        for batches in ([self.rows], [[r] for r in self.rows], [self.rows[:2], self.rows[2:]]):
            accumulator = EnsembleVDOSAccumulator(8, self.grid[:3])
            for batch in batches:
                accumulator.append(batch)
            self.assertEqual(accumulator.count, 4)
            self.compare(accumulator.summarize(), expected)
            self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(original, [(x.tobytes(), y.tobytes()) for x, y in self.rows])

    def test_reused_callback_arrays_are_not_retained(self):
        x, y = self.rows[0][0].copy(), self.rows[0][1].copy()
        accumulator = EnsembleVDOSAccumulator(3, self.grid)
        accumulator.append([(x, y)])
        x[:] = -1.
        y[:] = np.nan
        result = accumulator.summarize()
        self.compare(result, oracle(self.grid, self.rows[:1]))
        result["energy_ev"][:] = -1.
        result["mean_per_ev"][:] = -1.
        self.compare(accumulator.summarize(), oracle(self.grid, self.rows[:1]))

    def test_constant_and_singleton_statistics(self):
        row = (self.grid[:3], np.array([0., .1, .2]))
        for count in (1, 7):
            accumulator = EnsembleVDOSAccumulator(count, self.grid)
            accumulator.append([row] * count)
            result = accumulator.summarize()
            expected = np.r_[row[1], np.zeros(3)]
            for key in ("mean_per_ev", *FIELDS[3:]):
                np.testing.assert_array_equal(result[key], expected)
            np.testing.assert_array_equal(result["std_per_ev"], np.zeros(6))

    def test_invalid_or_incompatible_rows_fail(self):
        invalid = [([0., .02, .03], [0., 1., 2.]),
                   ([0., .01, .02], [0., -1., 2.]),
                   ([0., .01, .02], [0., 1., np.nan]),
                   ([0., .01, .02], [0., 0., 0.]),
                   ([0., .01, .01], [0., 1., 2.]),
                   ([0., .01, .02], [0., 1.])]
        for x, y in invalid:
            with self.subTest(x=x, y=y):
                accumulator = EnsembleVDOSAccumulator(8, self.grid)
                with self.assertRaises(ValueError):
                    accumulator.append([(np.array(x), np.array(y))])
                self.assertEqual(accumulator.count, 0)
                with self.assertRaises(RuntimeError):
                    accumulator.summarize()

    def test_capacity_empty_and_failed_batch(self):
        accumulator = EnsembleVDOSAccumulator(1, self.grid)
        accumulator.append([])
        with self.assertRaises(ValueError):
            accumulator.summarize()
        with self.assertRaisesRegex(ValueError, "capacity"):
            accumulator.append(self.rows[:2])
        with self.assertRaises(RuntimeError):
            accumulator.summarize()
        accumulator = EnsembleVDOSAccumulator(8, self.grid)
        accumulator.append(self.rows[:1])
        with self.assertRaises(ValueError):
            accumulator.append([self.rows[1], (self.grid, np.full(6, np.nan))])
        self.assertEqual(accumulator.count, 1)
        with self.assertRaises(RuntimeError):
            accumulator.summarize()

    def test_random_population_and_near_constant_points(self):
        rng = np.random.default_rng(42)
        grid = np.linspace(0., .2, 101)
        rows = []
        for _ in range(1031):
            length = int(rng.integers(30, 102))
            density = rng.random(length) * 50.
            density[1] = 100. + rng.normal(0., 1e-6)
            density[2] = .123456789
            rows.append((grid[:length], density))
        expected = oracle(grid, rows)
        for batch_size in (1, 7, 256, 1031):
            accumulator = EnsembleVDOSAccumulator(2000, grid)
            for start in range(0, len(rows), batch_size):
                accumulator.append(rows[start:start+batch_size])
            actual = accumulator.summarize()
            # Dense NumPy's constant-column reduction can round the mean;
            # the centered accumulator preserves the exact constant instead.
            self.assertEqual(actual["std_per_ev"][2], 0.)
            self.compare(actual, expected)
        self.assertEqual(list(self.root.iterdir()), [])


class EnsembleVDOSPersistenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "fixture.h5"
        self.grid = np.array([0., .01, .02])
        self.y = np.array([0., 100., 0.])
        self.arrays = oracle(self.grid, [(self.grid, self.y)] * 4)
        self.h = tables.open_file(self.path, "w")
        self.addCleanup(self.h.close)
        self.h.root._v_attrs.dataset_id = "fixture-id"
        ref = self.h.create_group("/", "reference")
        ref._v_attrs.sample_id = 0
        self.h.create_array(ref, "energy_ev", self.grid)
        self.h.create_array(ref, "density_per_ev", self.y)
        self.h.create_group("/", "ensemble")
        self.h.create_group("/ensemble", "thermodynamics")
        self.meta = {"state": "solid", "has_ensemble_vdos": True}

    def write(self):
        write_ensemble_vdos(self.h, self.arrays, accepted_samples=4)

    def test_roundtrip_and_existing_group_preservation(self):
        self.write()
        result = read_optional_ensemble_vdos(self.h, self.meta, accepted_samples=4, required=True)
        self.assertEqual(result["accepted_samples"], 4)
        self.assertEqual(set(self.h.root.ensemble._v_children), {"vdos", "thermodynamics"})
        for key in FIELDS:
            self.assertEqual(self.arrays[key].tobytes(), result[key].tobytes())
        self.assertEqual(self.h.root.reference.density_per_ev[:].tobytes(), self.y.tobytes())
        messages = []
        validate_stored_vdos(self.h, self.meta, messages.append, accepted_samples=4, required=True)
        self.assertIn("Ensemble VDOS acceptance: PASSED", messages)
        with self.assertRaises(tables.NodeError):
            self.write()
        self.assertEqual(read_ensemble_vdos(self.h)["accepted_samples"], 4)

    def test_legacy_and_group_flag_consistency(self):
        self.assertIsNone(read_optional_ensemble_vdos(self.h, {"state": "solid"}, accepted_samples=4))
        self.assertIsNone(read_optional_ensemble_vdos(self.h, {"state": "liquid"},
                                                      accepted_samples=4, required=True))
        with self.assertRaisesRegex(ValueError, "Missing required"):
            read_optional_ensemble_vdos(self.h, {"state": "solid"}, accepted_samples=4, required=True)
        with self.assertRaisesRegex(ValueError, "metadata flag"):
            read_optional_ensemble_vdos(self.h, self.meta, accepted_samples=4)
        self.write()
        with self.assertRaisesRegex(ValueError, "metadata flag"):
            read_optional_ensemble_vdos(self.h, {"state": "solid"}, accepted_samples=4)
        with self.assertRaisesRegex(ValueError, "non-solid"):
            read_optional_ensemble_vdos(self.h, dict(self.meta, state="liquid"), accepted_samples=4)

    def test_malformed_arrays_do_not_create_group(self):
        for bad in (dict(self.arrays, mean_per_ev=np.zeros(2)),
                    dict(self.arrays, energy_ev=np.array([0., .02, .03])),
                    dict(self.arrays, min_per_ev=np.array([0., 101., 0.])),
                    dict(self.arrays, std_per_ev=np.array([0., -1., 0.])),
                    dict(self.arrays, mean_per_ev=np.array([0., np.inf, 0.])),
                    dict(self.arrays, mean_per_ev=self.y.astype(np.float32))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                write_ensemble_vdos(self.h, bad, accepted_samples=4)
            self.assertEqual(set(self.h.root.ensemble._v_children), {"thermodynamics"})

    def test_reader_rejects_population_units_identity_and_extrema_corruption(self):
        self.write()
        group = self.h.root.ensemble.vdos
        with self.assertRaisesRegex(ValueError, "population mismatch"):
            read_ensemble_vdos(self.h, accepted_samples=5)
        for obj, key, value in ((group._v_attrs, "source_dataset_id", "wrong"),
                                (group._v_attrs, "aggregation_method", "different"),
                                (group.mean_per_ev._v_attrs, "unit", "meV^-1")):
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                read_ensemble_vdos(self.h)
            obj[key] = old
        group.min_per_ev[1] = 101.
        with self.assertRaisesRegex(ValueError, "extrema or population moments"):
            read_ensemble_vdos(self.h)

    def test_partial_write_cleanup(self):
        with patch("dataset_generation.persistence.ensemble_vdos.read_ensemble_vdos",
                   side_effect=ValueError("fixture")):
            with self.assertRaisesRegex(ValueError, "fixture"):
                self.write()
        self.assertEqual(set(self.h.root.ensemble._v_children), {"thermodynamics"})


if __name__ == "__main__":
    unittest.main()
