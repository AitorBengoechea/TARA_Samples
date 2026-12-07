"""Exercise actual HDF5 storage using synthetic physical property populations."""
from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import patch

import numpy as np
import tables

from dataset_generation.analysis.ensemble_statistics import summarize_ensemble, histogram_ensemble
from dataset_generation.persistence.ensemble_thermodynamics import (
    read_ensemble_thermodynamics, write_ensemble_thermodynamics, validate_stored_ensemble,
)
from dataset_generation.persistence.reference_thermodynamics import (
    read_reference_thermodynamics, write_reference_thermodynamics,
)
from tests.generator_tests.fixtures.thermodynamics import result_fixture


class EnsembleThermodynamicsStorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "material.h5"
        self.reference = result_fixture()
        self.reference["temperature_dependent"]["values"][0][4] = 0.
        self.reference["temperature_dependent"]["values"][3][4] = -.1
        refs = np.r_[self.reference["temperature_independent"]["values"],
                     np.ravel(self.reference["temperature_dependent"]["values"])]
        self.values = refs + np.random.default_rng(42).normal(size=(500, 30)) * np.maximum(abs(refs), 1.) * .01
        self.values[:, 6] = refs[6]
        self.stats = summarize_ensemble(self.values, refs)
        self.hist = histogram_ensemble(self.values, refs)
        with tables.open_file(self.path, "w") as h:
            h.root._v_attrs.schema_version = 6
            h.create_group("/", "reference")
            h.create_array("/reference", "energy_ev", [0., .1])
            h.create_array("/reference", "density_per_ev", [0., 20.])
            h.create_group("/", "samples")
            write_reference_thermodynamics(h, self.reference)

    def write(self, h):
        write_ensemble_thermodynamics(h, self.stats, self.hist, accepted_samples=500)

    def test_roundtrip(self):
        with tables.open_file(self.path, "a") as h:
            self.write(h)
        with tables.open_file(self.path, "r") as h:
            self.assertEqual(read_ensemble_thermodynamics(h, accepted_samples=500), (self.stats, self.hist))
            self.assertEqual(h.root._v_attrs.schema_version, 6)
            self.assertEqual(read_reference_thermodynamics(h), self.reference)
            np.testing.assert_array_equal(h.root.reference.energy_ev[:], [0., .1])
            np.testing.assert_array_equal(h.root.reference.density_per_ev[:], [0., 20.])
            self.assertEqual(set(h.root._v_children), {"samples", "reference", "ensemble"})
            p = h.root.ensemble.thermodynamics.temperature_independent.zero_point_energy
            self.assertEqual(p.physical.std.shape, ())
            self.assertEqual(p.physical.std._v_attrs.unit, "meV/atom")
            self.assertEqual(p.physical.variance._v_attrs.unit, "(meV/atom)^2")
            self.assertEqual(p.physical.skewness._v_attrs.unit, "1")
            self.assertEqual(p.relative.mean._v_attrs.unit, "%")
            self.assertEqual(p.histogram.counts.dtype, np.dtype("int64"))
            self.assertEqual(p.histogram.physical_bin_edges.shape, (201,))

    def test_constant_and_zero_reference(self):
        with tables.open_file(self.path, "a") as h:
            self.write(h)
            dep = h.root.ensemble.thermodynamics.temperature_dependent
            constant = dep.cv.t_0000
            self.assertEqual(constant.histogram.counts.shape, (1,))
            self.assertTrue(constant.histogram._v_attrs.degenerate)
            self.assertFalse(constant.physical.skewness._v_attrs.defined)
            self.assertTrue(np.isnan(constant.physical.skewness.read()))
            self.assertEqual(dep.cv.t_0001.histogram.counts.shape, (200,))
            zero = dep.free_energy.t_0000
            self.assertFalse(zero._v_attrs.relative_available)
            self.assertNotIn("relative", zero._v_children)
            self.assertNotIn("relative_bin_edges", zero.histogram._v_children)
            self.assertTrue(dep.free_energy.t_0003._v_attrs.relative_available)

    def test_finite_variance_underflow_roundtrips_as_nonconstant(self):
        """Retain finite moments and histogram coverage when variance rounds to zero."""
        independent = self.reference["temperature_independent"]["values"]
        dependent = self.reference["temperature_dependent"]
        references = np.r_[independent, np.ravel(dependent["values"])]
        column = len(independent) + dependent["properties"].index("free_energy")
        self.assertEqual(references[column], 0.)
        values = self.values[:2].copy()
        values[:, column] = [1e-200, 2e-200]
        stats = summarize_ensemble(values, references)
        histograms = histogram_ensemble(values, references)
        with tables.open_file(self.path, "a") as h:
            write_ensemble_thermodynamics(h, stats, histograms, accepted_samples=2)
        with tables.open_file(self.path, "r") as h:
            stored_stats, stored_histograms = read_ensemble_thermodynamics(h, accepted_samples=2)
        self.assertEqual((stored_stats, stored_histograms), (stats, histograms))
        summary = stored_stats[column]["physical"]
        self.assertGreater(summary["standard_deviation"], 0.)
        self.assertEqual(summary["variance"], 0.)
        self.assertEqual(summary["skewness"], 0.)
        self.assertEqual(summary["excess_kurtosis"], -2.)
        self.assertIsNone(stored_stats[column]["relative_percent"])
        self.assertFalse(stored_histograms[column]["degenerate"])
        self.assertEqual(sum(stored_histograms[column]["counts"]), 2)

    def test_corrupted_counts(self):
        with tables.open_file(self.path, "a") as h:
            self.write(h)
            counts = h.root.ensemble.thermodynamics.temperature_independent.moment_minus_2.histogram.counts
            counts[0] += 1
            with self.assertRaisesRegex(ValueError, "coverage"):
                read_ensemble_thermodynamics(h)

    def test_corrupted_units_and_temperature(self):
        with tables.open_file(self.path, "a") as h:
            self.write(h)
            p = h.root.ensemble.thermodynamics.temperature_dependent.entropy.t_0001
            p.physical.mean._v_attrs.unit = "incorrect"
            with self.assertRaisesRegex(ValueError, "Invalid ensemble dataset"):
                read_ensemble_thermodynamics(h)
            p.physical.mean._v_attrs.unit = "J/(mol*K)"
            p._v_attrs.temperature_k = 900.
            with self.assertRaisesRegex(ValueError, "temperature"):
                read_ensemble_thermodynamics(h)

    def test_population_and_incomplete_input(self):
        with tables.open_file(self.path, "a") as h:
            with self.assertRaisesRegex(ValueError, "all 30"):
                write_ensemble_thermodynamics(h, self.stats[:-1], self.hist, accepted_samples=500)
            with self.assertRaisesRegex(ValueError, "population"):
                write_ensemble_thermodynamics(h, self.stats, self.hist, accepted_samples=499)
            self.assertNotIn("ensemble", h.root._v_children)
            self.write(h)
            with self.assertRaisesRegex(ValueError, "population mismatch"):
                read_ensemble_thermodynamics(h, accepted_samples=499)

    def test_failed_write_preserves_other_information(self):
        with tables.open_file(self.path, "a") as h:
            h.create_group("/", "ensemble")
            h.create_group("/ensemble", "other_information")
            self.hist[-1]["counts"][0] += 1
            with self.assertRaisesRegex(ValueError, "coverage"):
                self.write(h)
            self.assertEqual(set(h.root.ensemble._v_children), {"other_information"})
            self.hist[-1]["counts"][0] -= 1
            self.write(h)
            with self.assertRaises(tables.NodeError):
                self.write(h)
            self.assertEqual(read_ensemble_thermodynamics(h), (self.stats, self.hist))

    def test_inconsistent_variance_and_relative_statistics(self):
        with tables.open_file(self.path, "a") as h:
            self.write(h)
            group = h.root.ensemble.thermodynamics.temperature_independent.zero_point_energy
            for node, value in ((group.physical.variance, float(group.physical.variance.read()) * 2),
                                (group.relative.mean, float(group.relative.mean.read()) + .01),
                                (group.relative.skewness, float(group.relative.skewness.read()) + .1)):
                with self.subTest(node=node._v_pathname):
                    previous = node.read().copy()
                    node[()] = value
                    with self.assertRaisesRegex(ValueError, "[Ii]nconsistent"):
                        read_ensemble_thermodynamics(h)
                    node[()] = previous
            self.assertEqual(read_ensemble_thermodynamics(h), (self.stats, self.hist))

    def test_legacy_and_liquid_acceptance_policy(self):
        with tables.open_file(self.path, "a") as h:
            lines = []
            validate_stored_ensemble(h, {"state": "solid"}, lines.append, accepted_samples=500)
            validate_stored_ensemble(h, {"state": "liquid"}, lines.append,
                                     accepted_samples=500, required=True)
            self.assertEqual(lines, [])
            with self.assertRaisesRegex(ValueError, "Missing required"):
                validate_stored_ensemble(h, {"state": "solid"}, lines.append,
                                         accepted_samples=500, required=True)
            self.write(h)
            with self.assertRaisesRegex(ValueError, "metadata flag"):
                validate_stored_ensemble(h, {"state": "solid"}, lines.append,
                                         accepted_samples=500, required=True)
            with self.assertRaisesRegex(ValueError, "non-solid"):
                validate_stored_ensemble(h, {"state": "liquid"}, lines.append,
                                         accepted_samples=500, required=True)

    def test_production_acceptance_and_report(self):
        from dataset_generation.acceptance.scientific import validate_all
        from dataset_generation.backends import tara as tara_backend
        from tests.generator_tests.fixtures.compact import make_file, fake_expected, fake_spectrum, fake_endf
        root = self.path.parent
        path = root / "graphite.h5"
        reports = root / "reports"
        refs = np.r_[self.reference["temperature_independent"]["values"],
                     np.ravel(self.reference["temperature_dependent"]["values"])]
        values = self.values[:2]
        stats, hist = summarize_ensemble(values, refs), histogram_ensemble(values, refs)
        for corruption in (None, "missing", "population", "statistics", "relative", "histogram", "unit", "flag",
                           "reference_flag", "reference_group"):
            with self.subTest(corruption=corruption):
                make_file(path, ("ncrystal",))
                with tables.open_file(path, "a") as h:
                    write_reference_thermodynamics(h, self.reference)
                    meta = json.loads(h.root._v_attrs.metadata_json)
                    if corruption != "reference_flag":
                        meta["has_reference_thermodynamics"] = True
                    if corruption not in ("missing", "flag"):
                        meta["has_ensemble_thermodynamics"] = True
                    h.root._v_attrs.metadata_json = json.dumps(meta)
                    if corruption != "missing":
                        write_ensemble_thermodynamics(h, stats, hist, accepted_samples=2)
                        g = h.root.ensemble.thermodynamics
                        p = g.temperature_independent.zero_point_energy
                        if corruption == "population":
                            g._v_attrs.accepted_samples = 3
                        elif corruption == "statistics":
                            p.physical.variance[()] = float(p.physical.variance.read()) * 2
                        elif corruption == "relative":
                            p.relative.mean[()] = float(p.relative.mean.read()) + .1
                        elif corruption == "histogram":
                            p.histogram.counts[0] += 1
                        elif corruption == "unit":
                            p.physical.mean._v_attrs.unit = "wrong"
                    if corruption == "reference_group":
                        h.remove_node("/reference/thermodynamics", recursive=True)
                with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
                     patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as engine:
                    kwargs = dict(report_dir=reports, require_reference_thermodynamics=True,
                                  require_ensemble_thermodynamics=True)
                    if corruption is None:
                        validate_all(root, ["graphite"], 12, fake_expected("graphite"), **kwargs)
                        self.assertEqual(engine.call_count, 2)
                        text = (reports / "graphite.txt").read_text()
                        self.assertIn("Ensemble thermodynamic acceptance: PASS", text)
                        self.assertIn("Characterized quantities: 30", text)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                            validate_all(root, ["graphite"], 12, fake_expected("graphite"), **kwargs)
                        engine.assert_not_called()
                        text = (reports / "graphite.txt").read_text()
                        if corruption.startswith("reference_"):
                            missing = "metadata flag" if corruption == "reference_flag" else "group"
                            self.assertIn(f"Missing required reference thermodynamics {missing}", text)
                        else:
                            self.assertIn("Ensemble thermodynamic acceptance: FAILED", text)
                        self.assertIn("Overall acceptance: FAILED", text)

    def test_production_acceptance_after_characterization_with_many_cases(self):
        """Keep PyTables parent groups alive even when the node cache evicts them."""
        from dataset_generation.acceptance.scientific import validate_all
        from dataset_generation.backends import tara as tara_backend
        from tests.generator_tests.fixtures.compact import make_file, fake_expected, fake_spectrum, fake_endf
        root = self.path.parent
        path = root / "graphite.h5"
        reports = root / "reports"
        count = 80
        refs = np.r_[self.reference["temperature_independent"]["values"],
                     np.ravel(self.reference["temperature_dependent"]["values"])]
        values = self.values[:count]
        make_file(path, ("ncrystal",), case_sizes=[1] * count)
        with tables.open_file(path, "a") as h:
            write_reference_thermodynamics(h, self.reference)
            meta = json.loads(h.root._v_attrs.metadata_json)
            meta.update(has_reference_thermodynamics=True, has_ensemble_thermodynamics=True)
            h.root._v_attrs.metadata_json = json.dumps(meta)
            write_ensemble_thermodynamics(h, summarize_ensemble(values, refs),
                                          histogram_ensemble(values, refs), accepted_samples=count)
        # Exercise real HDF5 traversal with a bounded cache regardless of the
        # PyTables version or its default cache configuration.
        open_file = tables.open_file
        def small_cache(*args, **kwargs):
            kwargs["node_cache_slots"] = 8
            return open_file(*args, **kwargs)
        with patch.object(tables, "open_file", side_effect=small_cache), \
             patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum) as replay, \
             patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as engine:
            validate_all(root, ["graphite"], 12, fake_expected("graphite", n_samples=count),
                         report_dir=reports, require_reference_thermodynamics=True,
                         require_ensemble_thermodynamics=True)
        self.assertEqual(replay.call_count, count + 1)
        self.assertEqual(engine.call_count, 2)
        text = (reports / "graphite.txt").read_text()
        self.assertIn("Ensemble thermodynamic acceptance: PASS", text)
        self.assertIn("sample identifier integrity PASSED | 80 IDs checked", text)
        self.assertIn("multiplier integrity PASSED | 160 stored values checked", text)
        self.assertIn("Overall acceptance: PASSED", text)

    def test_legacy_untouched(self):
        with tables.open_file(self.path, "r") as h:
            self.assertNotIn("ensemble", h.root._v_children)
            self.assertEqual(read_reference_thermodynamics(h), self.reference)


if __name__ == "__main__":
    unittest.main()
