"""Exercise native TARA streaming, dense-generation equivalence and compact replay.

No NJOY or NCrystal calculation is executed by these regression tests.
"""
from dataclasses import asdict, dataclass, replace
import importlib.util
import sys
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tables

from dataset_generation.persistence.manifest import write_manifest
from dataset_generation.acceptance.scientific import _sample, _compare_sample, acceptance_sample_id, validate_all
from dataset_generation.backends import tara as tara_backend
from tests.generator_tests.fixtures.compact import fake_endf

try:
    import pandas as pd
    from core.config import TaraConfig
    from core.data.input_pdos import PhononSpectra
    from core.sampler.concrete_samplers import TaraSampler
except ModuleNotFoundError:
    TaraSampler = None


@dataclass(frozen=True)
class _FixtureConfig:
    n_samples: int = 7
    random_seed: int = 42
    max_energy_shift_mev: float = 0.
    sampling_method: str = "monte_carlo"
    variable_coupling: str = "independent"
    correlation_strategy: str = "random_group"
    freeze_origin: bool = True
    domain_splitting_strategy: str = "fixed"
    grid_partition_method: str = "manual"
    manual_energy_ranges: tuple | None = None


class StreamingIntegrationTests(unittest.TestCase):
    """Test the private consumer with a simulated public TARA callback."""

    def setUp(self):
        class Spectrum:
            def __init__(self, series, auto_normalize=True):
                self.energy_grid = np.asarray(series.index)
                self.density_values = np.asarray(series)

        self.coupled = False
        self.sampler = Mock()
        self.sampler_type = Mock(return_value=self.sampler)
        dependencies = {
            "core.config": SimpleNamespace(TaraConfig=_FixtureConfig, TaraConfigError=ValueError),
            "core.data.input_pdos": SimpleNamespace(PhononSpectra=Spectrum),
            "core.data.spectra_batch": SimpleNamespace(SpectrumBatch=object),
            "core.data.spectra_ensemble": SimpleNamespace(EnsembleGeneration=object, SamplingBlock=object),
            "core.sampler.concrete_samplers": SimpleNamespace(TaraSampler=self.sampler_type),
            "core.sampler.domain_partitioner": SimpleNamespace(DomainPartitioner=object),
        }
        # Execute the real private modules with isolated test doubles for TARA.
        with patch.dict(sys.modules, dependencies):
            for name, relative in (("sampling", "sampling_engine/cases"),
                                   ("storage", "workflow/streaming")):
                qualified = "dataset_generation." + relative.replace("/", ".")
                spec = importlib.util.spec_from_file_location(
                    qualified, Path(__file__).resolve().parents[3] / "dataset_generation" / f"{relative}.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[qualified] = module
                spec.loader.exec_module(module)
                setattr(self, name, module)
        self.reference = SimpleNamespace(energy_grid=np.array([0., .01, .02, .03]),
                                         density_values=np.array([0., 100., 0., 0.]))
        self.settings = SimpleNamespace(n_samples=14, batch_size=2, max_batch_matrix_mib=.001,
                                        hdf5_chunk_rows=3, amplitude_method="fast",
                                        spatial_method="diffeomorphic", grid_partition_method="manual")

    def test_hybrid_allocation_exact_budget_and_small_counts(self):
        allocate = self.sampling._allocate_samples
        self.assertEqual(allocate(1_000_000, [5, 2, 3, 4]), [303571, 196429, 232143, 267857])
        self.assertEqual(allocate(4, [5, 2, 3, 4]), [1, 1, 1, 1])
        self.assertEqual(allocate(11, [1, 1, 1]), [4, 4, 3])
        with self.assertRaisesRegex(ValueError, "at least 4"):
            allocate(3, [5, 2, 3, 4])
        for weights in ([50, 2, 3, 4], [1, 1, 1, 1], [5, 5, 2, 2, 3, 3, 4, 4]):
            for total in range(len(weights), 100):
                counts = allocate(total, weights)
                self.assertEqual(sum(counts), total)
                self.assertGreaterEqual(min(counts), 1)
                self.assertEqual(counts, allocate(total, weights))
        self.assertEqual(sum(allocate(10**18 + 1, [5, 2, 3, 4])), 10**18 + 1)

    def test_hybrid_allocation_twenty_five_domains(self):
        self.settings.domain_splitting_strategy = "systematic"
        self.settings.freeze_origin = True
        self.settings.n_samples = 1_000_000
        base = _FixtureConfig(grid_partition_method="automatic", correlation_strategy="independent")
        partitioner = Mock(max_partitions=25)
        partitioner.get_top_k_partitions.side_effect = lambda k: tuple((i, i+1) for i in range(k))
        with patch.object(self.sampling, "DomainPartitioner", return_value=partitioner), \
                patch.object(self.sampling, "_sampling_config", return_value=base):
            cases = self.sampling.sampling_cases(self.settings, self.reference)
        domains = [25] + [len(case.manual_energy_ranges) for case in cases[1:]]
        self.assertEqual(domains, [25] + list(range(2, 25)))
        counts = dict(zip(domains, [case.n_samples for case in cases]))
        self.assertEqual(sum(counts.values()), 1_000_000)
        self.assertEqual(counts[2], 23920)
        self.assertEqual(counts[25], 59414)
        self.assertTrue(all(counts[k] < counts[k+1] for k in range(2, 25)))
        for k, count in counts.items():
            # Exact rational quota: (1/24 + k/324) / 2 of the total.
            numerator = 1_000_000 * (324 + 24*k)
            denominator = 2 * 24 * 324
            self.assertLess(abs(count*denominator - numerator), denominator)
        self.assertTrue(all(case.freeze_origin for case in cases))

    def test_systematic_weights_and_legacy_modes(self):
        self.settings.domain_splitting_strategy = "systematic"
        self.settings.freeze_origin = True
        self.settings.n_samples = 1_000_000
        base = _FixtureConfig(grid_partition_method="automatic", correlation_strategy="independent")
        partitioner = Mock(max_partitions=5)
        partitioner.get_top_k_partitions.side_effect = lambda k: tuple((i, i+1) for i in range(k))
        with patch.object(self.sampling, "DomainPartitioner", return_value=partitioner), \
                patch.object(self.sampling, "_sampling_config", return_value=base) as config:
            cases = self.sampling.sampling_cases(self.settings, self.reference)
            self.assertEqual([case.n_samples for case in cases], [303571, 196429, 232143, 267857])
            self.assertEqual([case.grid_partition_method for case in cases], ["automatic"] + ["manual"]*3)
            self.assertEqual([len(case.manual_energy_ranges) for case in cases[1:]], [2, 3, 4])
            seeds = [case.random_seed for case in cases]
            self.settings.freeze_origin = (True, False)
            paired = self.sampling.sampling_cases(self.settings, self.reference)
            self.assertEqual(sum(case.n_samples for case in paired), self.settings.n_samples)
            self.assertEqual([case.random_seed for case in paired], [seed for seed in seeds for _ in range(2)])
            self.assertEqual([case.freeze_origin for case in paired], [True, False]*4)
            self.assertTrue(all(abs(a.n_samples-b.n_samples) <= 1 for a,b in zip(paired[::2], paired[1::2])))
            self.settings.freeze_origin = True
            config.return_value = replace(base, correlation_strategy="random_group")
            cases = self.sampling.sampling_cases(self.settings, self.reference)
            self.assertEqual([case.n_samples for case in cases], [250000]*4)
            config.return_value = replace(base, grid_partition_method="manual")
            self.assertEqual([case.n_samples for case in self.sampling.sampling_cases(self.settings, self.reference)],
                             [1_000_000])
            config.return_value = base
            self.settings.domain_splitting_strategy = "fixed"
            self.assertEqual([case.n_samples for case in self.sampling.sampling_cases(self.settings, self.reference)],
                             [1_000_000])

    def _emit(self, *, batch_size, on_batch):
        """Deliver a seven-row case in two blocks with reusable batch storage."""
        self.assertEqual(batch_size, 2)
        for start, stop, domains in ((0, 3, 1), (3, 7, 2)):
            values = np.arange(start, stop, dtype=np.float64)[:, None] / 10
            block = SimpleNamespace(start_index=start, end_index=stop,
                                    boundaries=np.array([[0., .01], [.01, .02]])[:domains],
                                    spatial_multipliers=values,
                                    amplitude_multipliers=None if self.coupled else values.copy())
            for index in range(start, stop, batch_size):
                rows = min(batch_size, stop-index)
                # Vary spectral shape, not just normalization, so the
                # mocked descriptor can distinguish physical candidates.
                density = np.array([[0., 100.-i, 2.*i, 0.] for i in range(index, index+rows)])
                spectra = SimpleNamespace(energy_grid=self.reference.energy_grid.copy(), density=density,
                                          sample_lengths=np.full(rows, 3))
                on_batch(block, index, spectra)
                # Simulate the upstream caller reclaiming the batch after return.
                density[:] = -1.
                spectra.energy_grid[:] = -1.
        return _FixtureConfig(variable_coupling="coupled" if self.coupled else "independent")

    def test_array_path_normalizes_without_constructing_objects(self):
        energy = np.array([0., .01, .025, .04, .06])
        density = np.array([[0., 2., 4., 1., 0.]])
        batch = SimpleNamespace(energy_grid=energy, density=density, sample_lengths=np.array([4]))
        original = density.copy()
        with patch.object(self.storage, "PhononSpectra", side_effect=AssertionError("unexpected constructor")):
            x, y = self.storage._streamed_spectrum_arrays(batch, 0)
        np.testing.assert_array_equal(x, energy[:4])
        np.testing.assert_array_equal(y, density[0, :4] * (1. / np.trapezoid(density[0, :4], x)))
        self.assertAlmostEqual(np.trapezoid(y, x), 1.)
        np.testing.assert_array_equal(density, original)
        self.assertFalse(np.shares_memory(y, density))

    def test_array_path_delegates_noncanonical_input(self):
        batch = SimpleNamespace(energy_grid=np.array([.01, .02, .03]),
                                density=np.array([[1., 2., 0.]]), sample_lengths=np.array([2]))
        spectrum = SimpleNamespace(energy_grid=np.array([0., .01, .02]),
                                   density_values=np.array([0., 1., 2.]))
        with patch.object(self.storage, "PhononSpectra", return_value=spectrum) as construct:
            energy, values = self.storage._streamed_spectrum_arrays(batch, 0)
        construct.assert_called_once()
        self.assertTrue(construct.call_args.kwargs["auto_normalize"])
        np.testing.assert_array_equal(energy, spectrum.energy_grid)
        np.testing.assert_array_equal(values, spectrum.density_values)

    def test_streamed_blocks_and_acceptance_rows(self):
        self.sampler.stream_ensemble.side_effect = self._emit
        with tempfile.TemporaryDirectory() as temp, tables.open_file(Path(temp)/"fixture.h5", "w") as info:
            expected = self.storage._write_cases(self.settings, info, self.reference,
                                                  [_FixtureConfig(), _FixtureConfig()], {5, 14})
            self.assertEqual(set(expected), {1, 5, 8, 14})
            for sample_id, local_index in ((1, 0), (5, 4), (8, 0), (14, 6)):
                np.testing.assert_array_equal(expected[sample_id][0], [0., .01, .02])
                np.testing.assert_allclose(expected[sample_id][1], [0., 100.-local_index, 2.*local_index], rtol=1e-14, atol=0.)
            for case, first in (("case_000001", 1), ("case_000002", 8)):
                group = info.get_node("/samples", case)
                self.assertEqual(set(group._v_groups), {"block_000000", "block_000001"})
                for name, start, stop in (("block_000000", 0, 3), ("block_000001", 3, 7)):
                    block = info.get_node(group, name)
                    np.testing.assert_array_equal(block.sample_id[:], np.arange(first+start, first+stop))
                    np.testing.assert_array_equal(block.spatial_multipliers[:],
                                                  np.arange(start, stop)[:, None]/10.)
                    self.assertEqual(block._v_attrs.first_sample_id, first+start)
                    self.assertEqual(block._v_attrs.stop_sample_id, first+stop)
                self.assertEqual(json.loads(group.generation_json[:].tobytes()), asdict(_FixtureConfig()))
            np.testing.assert_array_equal(info.root.case_index.cols.n_domains[:], [-1, -1])
        self.assertEqual(self.sampler.stream_ensemble.call_count, 2)
        self.sampler.generate_ensemble.assert_not_called()

    def test_thermodynamic_filter_before_compression(self):
        """Discard reference matches, a whole block and a whole later case."""
        from dataset_generation.persistence.manifest import _dataset_summary
        from dataset_generation.reporting.performance import collect_performance, material_scope
        self.sampler.stream_ensemble.side_effect = self._emit
        self.settings.random_seed = 42
        self.reference.original_starts_at_zero = True
        meta = dict(material="graphite", n_samples=14, reference_format="ncmat", state="solid",
                    atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                    auto_normalize_reference=True, random_seed=42,
                    sources={suffix: {"nuclear_data_library": "fixture-library"}
                             for suffix in (".ncmat", ".leapr")})
        engines = {"ncrystal": {"fixture": 1}, "njoy": {"fixture": 1}}

        def properties(energy, density):
            value = 100. + round(float(density[2]) / 2.)
            return np.full(10, 100. if value <= 102. else value)

        with tempfile.TemporaryDirectory() as temp, \
                patch.object(self.storage, "thermodynamic_properties", side_effect=properties) as calculate, \
                patch.object(self.storage, "acceptance_sample_id", side_effect=lambda seed, material, engine, n:
                             2 if engine == "njoy" else 14):
            root = Path(temp)
            path = root / "graphite.h5"
            with collect_performance() as performance, material_scope("graphite") as metrics:
                expected = self.storage.write_dataset(self.settings, path, self.reference,
                                                      [_FixtureConfig(), _FixtureConfig()], engines, meta)
            self.assertEqual(metrics.evaluated_candidates, 14)
            self.assertEqual(metrics.accepted_candidates, 4)
            self.assertEqual(metrics.rejected_duplicates, 10)
            self.assertEqual(metrics.calls["stream"], 2)
            self.assertEqual(metrics.calls["thermodynamics_with_preparation"], metrics.calls["callback"])
            self.assertEqual(metrics.calls["duplicate_index"], metrics.calls["callback"])
            self.assertEqual(metrics.calls["hdf5_multiplier_write"], 1)
            self.assertGreaterEqual(metrics.sampling_seconds, 0.)
            self.assertGreaterEqual(metrics.seconds["stream"], metrics.seconds["callback"])
            self.assertIn("run_total", performance.seconds)
            self.assertEqual(calculate.call_count, 15)  # reference plus every candidate
            self.assertEqual(set(expected), {0, 1})
            np.testing.assert_allclose(expected[1][1], [0., 97., 6.], rtol=1e-14, atol=0.)
            self.assertEqual(metrics.candidate_cases, 2)
            self.assertEqual(metrics.stored_cases, 1)
            with tables.open_file(path) as info:
                self.assertEqual(metrics.dataset_id, info.root._v_attrs.dataset_id)
                stored = json.loads(info.root._v_attrs.metadata_json)
                self.assertEqual(stored["n_samples"], 4)
                self.assertEqual(stored["acceptance_sample_ids"], {"ncrystal": 1, "njoy": 1})
                self.assertEqual(len(info.root.case_index), 1)
                group = info.root.samples.case_000001
                self.assertEqual(set(group._v_groups), {"block_000000"})
                block = group.block_000000
                np.testing.assert_array_equal(block.sample_id[:], [1, 2, 3, 4])
                np.testing.assert_array_equal(block.spatial_multipliers[:, 0], np.arange(3, 7)/10.)
                np.testing.assert_array_equal(block.amplitude_multipliers[:], block.spatial_multipliers[:])
                self.assertEqual(json.loads(group.config_json[:].tobytes())["n_samples"], 4)
                self.assertEqual(json.loads(group.generation_json[:].tobytes())["n_samples"], 4)
                planned = json.loads(info.root.candidate_cases_json[:].tobytes())
                self.assertEqual([row["configuration"]["n_samples"] for row in planned], [7, 7])
                self.assertEqual([row["accepted_samples"] for row in planned], [4, 0])
                self.assertEqual([row["stored_case_id"] for row in planned], [1, None])
            summary = _dataset_summary(path, "graphite")
            self.assertEqual(summary["n_samples"], 4)
            self.assertEqual(summary["thermodynamic_validation"]["rejected_duplicates"], 10)
            self.assertEqual(summary["thermodynamic_validation"]["candidate_samples"], 14)
            self.assertEqual(json.loads(write_manifest(root).read_text())["materials"][0]["n_samples"], 4)
            # Acceptance must use the recorded retained IDs, not resample against
            # the smaller retained count and request an unretained comparison row.
            spectrum = SimpleNamespace(energy_grid=expected[1][0], density_values=expected[1][1],
                                       original_starts_at_zero=True)
            with patch("dataset_generation.acceptance.scientific._sample", return_value=spectrum) as replay, \
                 patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as engine:
                with collect_performance() as performance:
                    validate_all(root, ["graphite"], 42, {"graphite": expected})
                metrics = performance.materials["graphite"]
                self.assertEqual(metrics.acceptance_checks_passed, 4)
                self.assertEqual(metrics.acceptance_checks_attempted, 4)
                self.assertEqual(metrics.acceptance_failures, 0)
                for name in ("endf_generation_njoy", "endf_generation_ncrystal",
                             "endf_check_njoy", "endf_check_ncrystal"):
                    self.assertEqual(metrics.calls[name], 2)
                self.assertEqual([call.args[1] for call in replay.call_args_list], [1, 1, 1])
                self.assertEqual(engine.call_count, 4)
            # Corrupt the candidate/accepted relationship; catalog must refuse it.
            with tables.open_file(path, "a") as info:
                stored["thermodynamic_validation"]["rejected_duplicates"] += 1
                info.root._v_attrs.metadata_json = json.dumps(stored)
            with self.assertRaisesRegex(ValueError, "thermodynamic validation counts"):
                _dataset_summary(path, "graphite")

    def test_ensemble_characterization_accepted_rows_and_storage(self):
        """Real storage and aggregation, with simulated TARA calculations."""
        from dataset_generation.analysis.ensemble_statistics import summarize_ensemble, histogram_ensemble
        from dataset_generation.persistence.ensemble_thermodynamics import read_ensemble_thermodynamics
        from tests.generator_tests.fixtures.thermodynamics import result_fixture
        from dataset_generation.reporting.performance import collect_performance, material_scope
        characterization = result_fixture()
        refs = np.r_[characterization["temperature_independent"]["values"],
                     np.ravel(characterization["temperature_dependent"]["values"])]
        self.sampler.stream_ensemble.side_effect = self._emit
        self.settings.random_seed = 42
        self.reference.original_starts_at_zero = True
        meta = dict(material="graphite", n_samples=14, reference_format="ncmat", state="solid",
                    atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                    auto_normalize_reference=True, sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
        engines = {"ncrystal": {"fixture": 1}}
        def properties(energy, density):
            value = 100. + round(float(density[2]) / 2.)
            return np.full(10, 100. if value <= 102. else value)
        actual = []
        calculator = Mock()
        def evaluate(grid, density, lengths, *, duplicate_descriptors):
            for i, n in enumerate(lengths):
                expected = properties(grid[:n], density[i, :n])
                np.testing.assert_array_equal(duplicate_descriptors[i], expected)
                self.assertAlmostEqual(np.trapezoid(density[i, :n], grid[:n]), 1.)
                np.testing.assert_array_equal(density[i, n:], 0.)
            result = duplicate_descriptors[:, :1] * np.arange(1., 31.)
            actual.extend(result.copy())
            return result
        calculator.evaluate.side_effect = evaluate
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(self.storage, "thermodynamic_properties", side_effect=properties) as descriptors, \
                patch.object(self.storage, "EnsembleThermodynamicCalculator", return_value=calculator) as factory:
            root = Path(temp)
            old = root / "baseline.h5"
            path = root / "graphite.h5"
            self.storage.write_dataset(self.settings, old, self.reference,
                                       [_FixtureConfig(), _FixtureConfig()], engines, meta)
            descriptors.reset_mock()
            self.sampler.stream_ensemble.reset_mock()
            with collect_performance(), material_scope("graphite") as metrics:
                self.storage.write_dataset(self.settings, path, self.reference,
                                           [_FixtureConfig(), _FixtureConfig()], engines, meta,
                                           reference_characterization=characterization)
            for stage, calls in (("ensemble_thermodynamics", 2), ("ensemble_property_store", 3),
                                 ("ensemble_statistics", 1), ("ensemble_histograms", 1),
                                 ("ensemble_characterization_write", 1)):
                self.assertEqual(metrics.calls[stage], calls)
                self.assertGreaterEqual(metrics.seconds[stage], 0.)
                self.assertEqual(metrics.failed_calls.get(stage, 0), 0)
            for stage, calls in (("ensemble_vdos_accumulator", 3), ("ensemble_vdos_statistics", 1),
                                 ("ensemble_vdos_write", 1)):
                self.assertEqual(metrics.calls[stage], calls)
                self.assertGreaterEqual(metrics.seconds[stage], 0.)
            factory.assert_called_once_with(mass_amu=characterization["mass_amu"])
            self.assertEqual(descriptors.call_count, 15)
            self.assertEqual(self.sampler.stream_ensemble.call_count, 2)
            self.assertEqual(calculator.evaluate.call_count, 2)
            expected = np.arange(103., 107.)[:, None] * np.arange(1., 31.)
            np.testing.assert_array_equal(actual, expected)
            with tables.open_file(old) as a, tables.open_file(path) as b:
                for leaf in a.walk_nodes("/", classname="Leaf"):
                    np.testing.assert_array_equal(b.get_node(leaf._v_pathname).read(), leaf.read())
                metadata = json.loads(b.root._v_attrs.metadata_json)
                self.assertTrue(metadata["has_ensemble_thermodynamics"])
                self.assertTrue(metadata["has_ensemble_vdos"])
                self.assertEqual(metadata["n_samples"], 4)
                from tara_samples._shared.ensemble_vdos import read_ensemble_vdos
                vdos = read_ensemble_vdos(b, accepted_samples=4)
                physical = np.array([[0., 100.-i, 2.*i, 0.] for i in range(3, 7)])
                physical[:, :3] *= (1. / np.trapezoid(physical[:, :3], self.reference.energy_grid[:3],
                                                       axis=1))[:, None]
                np.testing.assert_array_equal(vdos["energy_ev"], self.reference.energy_grid)
                np.testing.assert_allclose(vdos["mean_per_ev"], physical.mean(axis=0), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(vdos["std_per_ev"], physical.std(axis=0), rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(vdos["min_per_ev"], physical.min(axis=0))
                np.testing.assert_array_equal(vdos["max_per_ev"], physical.max(axis=0))
                self.assertEqual(read_ensemble_thermodynamics(b, accepted_samples=4),
                                 (summarize_ensemble(expected, refs), histogram_ensemble(expected, refs)))
            self.assertFalse(list(root.glob("ensemble_properties_*.bin")))
            # The new XS stage must see the complete staged compact layout and
            # the exact accepted, aligned temporary thermodynamic rows.
            from dataset_generation.analysis import ensemble_cross_sections as xs_analysis
            from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs
            from tests.generator_tests.fixtures.cross_sections import xs_summary

            def characterize(dataset, metadata, reconstruction, values, requested, **kwargs):
                self.assertEqual(metadata["n_samples"], 4)
                self.assertEqual(json.loads(dataset.root._v_attrs.metadata_json)["n_samples"], 4)
                np.testing.assert_array_equal(dataset.root.samples.case_000001.block_000000.sample_id[:],
                                              [1, 2, 3, 4])
                np.testing.assert_array_equal(values, expected)
                self.assertFalse(values.flags.writeable)
                self.assertEqual(requested, 2)
                return xs_summary(metadata, accepted=4, requested=2)

            xs_meta = dict(meta, temperature_model="fixed_vdos", tara_version="1.1.17", tara_commit="a"*40)
            xs_meta.pop("temperature_k")
            self.settings.xs_sample_count = 2
            xs_path = root / "xs.h5"
            with patch.object(xs_analysis, "characterize_ensemble_xs", side_effect=characterize) as xs_call:
                self.storage.write_dataset(self.settings, xs_path, self.reference,
                                           [_FixtureConfig(), _FixtureConfig()], engines, xs_meta,
                                           reference_characterization=characterization)
                xs_call.assert_called_once()
            with tables.open_file(path) as a, tables.open_file(xs_path) as b:
                for leaf in a.walk_nodes("/", classname="Leaf"):
                    np.testing.assert_array_equal(b.get_node(leaf._v_pathname).read(), leaf.read())
                metadata = json.loads(b.root._v_attrs.metadata_json)
                summary = read_optional_ensemble_xs(b, metadata, accepted_samples=4, required=True)
                self.assertTrue(metadata["has_ensemble_cross_sections"])
                self.assertEqual(summary["selected_sample_ids"].shape, (4, 2))
            with patch.object(xs_analysis, "characterize_ensemble_xs",
                              side_effect=RuntimeError("XS failure")):
                failed_path = root / "failed-xs.h5"
                with self.assertRaisesRegex(RuntimeError, "XS failure"):
                    self.storage.write_dataset(self.settings, failed_path, self.reference,
                                               [_FixtureConfig(), _FixtureConfig()], engines, xs_meta,
                                               reference_characterization=characterization)
            with tables.open_file(failed_path) as b:
                self.assertNotIn("/ensemble/cross_sections", b)
                self.assertNotIn("has_ensemble_cross_sections", json.loads(b.root._v_attrs.metadata_json))
            self.assertFalse(list(root.glob("ensemble_properties_*.bin")))
            del self.settings.xs_sample_count
            # A native or aggregation failure must release the temporary store
            # and prevent the staged file from acquiring final metadata.
            for stage in ("evaluate", "aggregate"):
                with self.subTest(stage=stage):
                    calculator.evaluate.side_effect = (RuntimeError("fixture failure")
                                                       if stage == "evaluate" else evaluate)
                    with patch.object(self.storage, "summarize_ensemble",
                                      side_effect=RuntimeError("fixture failure")):
                        with collect_performance(), material_scope("graphite") as failed, \
                                self.assertRaisesRegex(RuntimeError, "fixture failure"):
                            self.storage.write_dataset(self.settings, path, self.reference,
                                                       [_FixtureConfig(), _FixtureConfig()], engines, meta,
                                                       reference_characterization=characterization)
                    failed_stage = ("ensemble_thermodynamics" if stage == "evaluate"
                                    else "ensemble_statistics")
                    self.assertEqual(failed.failed_calls[failed_stage], 1)
                    self.assertFalse(list(root.glob("ensemble_properties_*.bin")))
                    self.assertFalse(list(root.glob("ensemble_vdos_*")))
                    with tables.open_file(path) as h:
                        self.assertNotIn("metadata_json", h.root._v_attrs._f_list())
                        self.assertNotIn("ensemble", h.root._v_children)

    def test_positive_origin_characterization_preserves_original_support(self):
        grid = np.array([.01, .02, .03])
        density = np.array([[10., 190., -1.], [50., 50., 50.]])
        batch = SimpleNamespace(energy_grid=grid, density=density, sample_lengths=np.array([2, 3]))
        descriptors = np.arange(20., dtype=np.float64).reshape(2, 10)
        calculator = Mock()
        self.storage._characterize_accepted_batch(batch, None, descriptors, np.array([1]), calculator)
        e, d, n = calculator.evaluate.call_args.args
        np.testing.assert_array_equal(e, grid)
        np.testing.assert_array_equal(d, density[1:])
        np.testing.assert_array_equal(n, [3])
        np.testing.assert_array_equal(calculator.evaluate.call_args.kwargs["duplicate_descriptors"], descriptors[1:])

    def test_all_candidates_rejected_is_explicit_failure(self):
        from dataset_generation.sampling_engine.duplicate_index import ThermodynamicDuplicateIndex
        self.sampler.stream_ensemble.side_effect = self._emit
        self.settings.n_samples = 7
        index = ThermodynamicDuplicateIndex()
        index.add_if_unique(np.ones(10))
        with tempfile.TemporaryDirectory() as temp, tables.open_file(Path(temp)/"fixture.h5", "w") as info, \
                patch.object(self.storage, "thermodynamic_properties", return_value=np.ones(10)):
            with self.assertRaisesRegex(RuntimeError, "No unique stochastic samples"):
                self.storage._write_cases(self.settings, info, self.reference, [_FixtureConfig()], {7},
                                          duplicate_index=index, validation={})

    def test_coupled_block_omits_amplitude(self):
        self.coupled = True
        self.sampler.stream_ensemble.side_effect = self._emit
        self.settings.n_samples = 7
        with tempfile.TemporaryDirectory() as temp, tables.open_file(Path(temp)/"fixture.h5", "w") as info:
            self.storage._write_cases(self.settings, info, self.reference,
                                      [_FixtureConfig(variable_coupling="coupled")], {7})
            for block in info.root.samples.case_000001._v_groups.values():
                self.assertNotIn("amplitude_multipliers", block._v_children)
                self.assertEqual(block.spatial_multipliers.shape[1], 1)

    def test_incomplete_or_out_of_order_stream_is_rejected(self):
        for fault in ("incomplete", "out_of_order"):
            def faulty(*, batch_size, on_batch):
                if fault == "out_of_order":
                    on_batch(SimpleNamespace(start_index=0, end_index=7), 1,
                             SimpleNamespace(sample_lengths=[1]))
                return _FixtureConfig()
            self.sampler.stream_ensemble.side_effect = faulty
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as temp, \
                    tables.open_file(Path(temp)/"fixture.h5", "w") as info:
                with self.assertRaises((ValueError, RuntimeError)):
                    self.storage._write_cases(self.settings, info, self.reference, [_FixtureConfig()], set())

    def test_batch_memory_guard_and_rng_restoration(self):
        config = _FixtureConfig(n_samples=1_000_000)
        # The old full-case guard would reject this, but two numerical rows fit.
        self.assertEqual(self.sampling._batch_matrix_mib(self.reference, config, 2), 64/2**20)
        self.assertEqual(self.sampling._batch_matrix_mib(self.reference, replace(config, n_samples=1), 2), 32/2**20)
        self.sampler.stream_ensemble.return_value = config
        self.assertIs(self.sampling.stream_ensemble(self.settings, self.reference, config, Mock()), config)
        self.sampler_type.reset_mock()
        self.settings.max_batch_matrix_mib = .00001
        with self.assertRaisesRegex(MemoryError, "Reduce BATCH_SIZE"):
            self.sampling.stream_ensemble(self.settings, self.reference, config, Mock())
        self.sampler_type.assert_not_called()
        self.settings.max_batch_matrix_mib = None
        def fail(**kwargs):
            np.random.random(10)
            raise RuntimeError("callback failed")
        self.sampler.stream_ensemble.side_effect = fail
        before = np.random.get_state()
        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            self.sampling.stream_ensemble(self.settings, self.reference, config, Mock())
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])


if __name__ == "__main__":
    unittest.main()
