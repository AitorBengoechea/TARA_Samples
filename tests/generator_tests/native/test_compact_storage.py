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


def _dense_reference(settings, reference, config):
    """Use the previous dense TARA path as an independent comparison oracle."""
    state = np.random.get_state()
    try:
        if config.sampling_method == "monte_carlo":
            np.random.seed(config.random_seed)
        sampler = TaraSampler(config=config, spectra=reference,
                              amplitude_method=settings.amplitude_method,
                              spatial_method=settings.spatial_method)
        return sampler.generate_ensemble(batch_size=settings.batch_size)
    finally:
        np.random.set_state(state)


@unittest.skipIf(TaraSampler is None, "TARA is not installed")
class CompactStorageTests(unittest.TestCase):
    # Candidate-design tests that require every row explicitly disable rejection.
    # The native repeated-case test below exercises the actual thermodynamic index.
    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_if_unique", new=lambda self, values: True)
    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_batch_if_unique",
           new=lambda self, values: np.ones(len(values), dtype=bool))
    def test_compact_roundtrip(self):
        """Preserve exact reference, topology and multiplier arrays across replay."""
        from dataset_generation.workflow.streaming import write_dataset
        for correlation, coupling in (("independent", "independent"), ("random_group", "coupled"),
                                      ("random_group", "independent"), ("independent", "coupled")):
            with self.subTest(correlation=correlation, coupling=coupling), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path = root / "graphite.h5"
                # Non-zero source origin exercises preservation of origin provenance.
                energy = np.linspace(.001, .1, 160)
                density = sum(np.exp(-((energy - center) / .006)**2) for center in (.02, .05, .08))
                reference = PhononSpectra(pd.Series(density, index=energy))
                case = TaraConfig(n_samples=9, random_seed=42, sampling_method="latin_hypercube", max_energy_shift_mev=3.,
                                  max_amplitude_shift_pct=5., grid_partition_method="manual",
                                  manual_energy_ranges=[(0., .04), (.06, .1)],
                                  correlation_strategy=correlation, variable_coupling=coupling)
                cases = [case, replace(case, freeze_origin=False, n_samples=7)]
                settings = SimpleNamespace(n_samples=16, random_seed=42, hdf5_chunk_rows=3,
                                           batch_size=4, max_batch_matrix_mib=100,
                                           amplitude_method="fast", spatial_method="diffeomorphic",
                                           grid_partition_method="manual")
                metadata = dict(material="graphite", n_samples=16, reference_format="ncmat", state="solid",
                                atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                                auto_normalize_reference=True,
                                sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
                generated = [_dense_reference(settings, reference, c) for c in cases]
                expected = write_dataset(settings, path, reference, cases, {"ncrystal": {"fixture": 1}}, metadata)
                selected = acceptance_sample_id(42, "graphite", "ncrystal", 16)
                self.assertEqual(set(expected), {0, 1, 10, selected})
                energy, density, origin = expected[0]
                np.testing.assert_array_equal(energy, reference.energy_grid)
                np.testing.assert_array_equal(density, reference.density_values)
                self.assertFalse(origin)
                self.assertFalse(np.shares_memory(energy, reference.energy_grid))
                self.assertFalse(np.shares_memory(density, reference.density_values))
                for sample_id, values in expected.items():
                    if sample_id == 0:
                        continue
                    energy, density = values
                    case_index = int(sample_id >= 10)
                    original_sample = generated[case_index].sample(sample_id - (10 if case_index else 1))
                    np.testing.assert_array_equal(energy, original_sample.energy_grid)
                    np.testing.assert_array_equal(density, original_sample.density_values)
                with tables.open_file(path) as info:
                    np.testing.assert_array_equal(info.root.reference.energy_ev[:], reference.energy_grid)
                    np.testing.assert_array_equal(info.root.reference.density_per_ev[:], reference.density_values)
                    self.assertFalse(info.root.reference._v_attrs.original_starts_at_zero)
                    self.assertEqual(info.root._v_attrs.schema_version, 6)
                    self.assertNotIn("validation", info.root._v_children)
                    self.assertNotIn("source", info.root._v_children)
                    first = 1
                    for i, original in enumerate(generated, start=1):
                        group = info.get_node("/samples", f"case_{i:06d}")
                        self.assertEqual(set(group._v_leaves), {"config_json", "generation_json"})
                        restored = PhononSpectra.from_standardized(
                            info.root.reference.energy_ev[:], info.root.reference.density_per_ev[:],
                            original_starts_at_zero=info.root.reference._v_attrs.original_starts_at_zero)
                        generation = json.loads(group.generation_json[:].tobytes())
                        self.assertEqual(generation, json.loads(json.dumps(asdict(original.generation))))
                        self.assertEqual(len(group._v_groups), len(original.sampling_blocks))
                        sampler = TaraSampler(TaraConfig(**json.loads(group.config_json[:].tobytes())), restored,
                                              generation["amplitude_method"], generation["spatial_method"])
                        for j, original_block in enumerate(original.sampling_blocks):
                            block = info.get_node(group, f"block_{j:06d}")
                            np.testing.assert_array_equal(block.boundaries_ev[:], original_block.boundaries)
                            np.testing.assert_array_equal(block.spatial_multipliers[:], original_block.spatial_multipliers)
                            if coupling == "coupled":
                                self.assertNotIn("amplitude_multipliers", block._v_children)
                                amplitude = None
                            else:
                                amplitude = block.amplitude_multipliers[:]
                                np.testing.assert_array_equal(amplitude, original_block.amplitude_multipliers)
                            result = sampler.reconstruct_batch(boundaries=block.boundaries_ev[:],
                                                               spatial_multipliers=block.spatial_multipliers[:],
                                                               amplitude_multipliers=amplitude, batch_size=3)
                            for row, sample_id in enumerate(block.sample_id[:]):
                                original_sample = original.sample(int(sample_id)-first)
                                n = result.sample_lengths[row]
                                np.testing.assert_allclose(result.energy_grid[:n], original_sample.energy_grid, rtol=1e-12, atol=1e-14)
                                np.testing.assert_allclose(result.density[row, :n], original_sample.density_values, rtol=1e-12, atol=1e-12)
                                _compare_sample(_sample(info, int(sample_id)), (original_sample.energy_grid, original_sample.density_values))
                        first += len(original)
                del reference, generated, original, original_sample, sampler, restored, result
                with patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as engine:
                    validate_all(root, ["graphite"], 42, {"graphite": expected})
                    self.assertEqual(engine.call_count, 2)
                self.assertEqual(json.loads(write_manifest(root).read_text())["materials"][0]["n_samples"], 16)
                self.assertEqual(set(p.name for p in root.iterdir()), {"manifest.json", "graphite.h5"})

    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_if_unique", new=lambda self, values: True)
    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_batch_if_unique",
           new=lambda self, values: np.ones(len(values), dtype=bool))
    def test_varying_topologies_crossfade(self):
        """Replay multiple topology blocks, with IDs preserved across block boundaries."""
        from dataset_generation.workflow.streaming import write_dataset
        energy = np.linspace(0., .12, 241)
        density = sum(np.exp(-((energy - center) / .004)**2)
                      for center in (.017, .040, .061, .082, .109))
        density[0] = 0.
        reference = PhononSpectra(pd.Series(density, index=energy))
        for strategy in ("deterministic", "random"):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path = root / "graphite.h5"
                case = TaraConfig(n_samples=13, random_seed=42, sampling_method="monte_carlo", max_energy_shift_mev=1.,
                                  max_amplitude_shift_pct=5., domain_splitting_strategy=strategy,
                                  variable_coupling="independent")
                settings = SimpleNamespace(n_samples=13, random_seed=42, hdf5_chunk_rows=3,
                                           batch_size=4, max_batch_matrix_mib=100,
                                           amplitude_method="fast", spatial_method="crossfade",
                                           grid_partition_method="automatic")
                metadata = dict(material="graphite", n_samples=13, reference_format="ncmat", state="solid",
                                atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                                auto_normalize_reference=True,
                                sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
                generated = _dense_reference(settings, reference, case)
                self.assertGreater(len(generated.sampling_blocks), 1)
                write_dataset(settings, path, reference, [case], {"ncrystal": {"fixture": 1}}, metadata)
                with tables.open_file(path) as info:
                    group = info.root.samples.case_000001
                    self.assertEqual(len(group._v_groups), len(generated.sampling_blocks))
                    self.assertEqual(json.loads(group.generation_json[:].tobytes()),
                                     json.loads(json.dumps(asdict(generated.generation))))
                    for j, original_block in enumerate(generated.sampling_blocks):
                        block = info.get_node(group, f"block_{j:06d}")
                        np.testing.assert_array_equal(block.sample_id[:],
                                                      np.arange(original_block.start_index+1, original_block.end_index+1))
                        np.testing.assert_array_equal(block.boundaries_ev[:], original_block.boundaries)
                        np.testing.assert_array_equal(block.spatial_multipliers[:], original_block.spatial_multipliers)
                        np.testing.assert_array_equal(block.amplitude_multipliers[:], original_block.amplitude_multipliers)
                    for sample_id in range(1, 14):
                        original = generated.sample(sample_id-1)
                        _compare_sample(_sample(info, sample_id), (original.energy_grid, original.density_values))
                self.assertEqual(json.loads(write_manifest(root).read_text())["materials"][0]["n_samples"], 13)

    def _check_batch_size_reproducibility(self, sampling_method):
        """Compare all streamed rows and compact designs, not HDF5 file bytes."""
        from dataset_generation.workflow.streaming import _write_cases, _write_reference

        seed = 42
        count = 1031  # Larger than every batch size, with a nonempty remainder.
        energy = np.linspace(0., .12, 241)
        density = sum(np.exp(-((energy - center) / .004)**2)
                      for center in (.017, .040, .061, .082, .109))
        density[0] = 0.
        reference = PhononSpectra(pd.Series(density, index=energy))
        case = TaraConfig(n_samples=count, random_seed=seed, sampling_method=sampling_method,
                          max_energy_shift_mev=1., max_amplitude_shift_pct=5.,
                          grid_partition_method="automatic", domain_splitting_strategy="fixed",
                          correlation_strategy="independent", variable_coupling="independent",
                          freeze_origin=True)
        # Exercise two cases, and native changing topologies for Monte Carlo.
        cases = [case, replace(case, freeze_origin=False,
                              domain_splitting_strategy=("random" if sampling_method == "monte_carlo"
                                                         else "fixed"))]
        total = count * len(cases)
        selected = set(range(1, total + 1))
        settings = SimpleNamespace(n_samples=total, random_seed=seed, hdf5_chunk_rows=128,
                                   max_batch_matrix_mib=100, amplitude_method="fast",
                                   spatial_method="diffeomorphic", grid_partition_method="automatic")
        # Include IDs on both sides of each possible numerical boundary, and
        # at case boundaries. Replay these from HDF5 using the public TARA API.
        replay_ids = {offset + index for offset in (0, count)
                      for index in (1, 64, 65, 256, 257, 512, 513, 1024, 1025, count)}

        with tempfile.TemporaryDirectory() as temp:
            baseline = Path(temp) / "batch_64.h5"
            original = None
            for batch_size in (64, 256, 512, 1024):
                with self.subTest(sampling_method=sampling_method, batch_size=batch_size):
                    settings.batch_size = batch_size
                    path = Path(temp) / f"batch_{batch_size}.h5"
                    with tables.open_file(path, "w") as info:
                        info.root._v_attrs.metadata_json = json.dumps({"auto_normalize_reference": True})
                        _write_reference(info, reference)
                        # In validation only, retain every streamed spectrum.
                        streamed = _write_cases(settings, info, reference, cases, selected)
                    self.assertEqual(list(streamed), list(range(1, total + 1)))
                    with tables.open_file(path, "r") as info:
                        if sampling_method == "monte_carlo":
                            self.assertGreater(len(info.root.samples.case_000002._v_groups), 1)
                        for sample_id in sorted(replay_ids):
                            _compare_sample(_sample(info, sample_id), streamed[sample_id])
                        if original is None:
                            original = streamed
                            continue
                        with tables.open_file(baseline, "r") as expected:
                            self.assertEqual({node._v_pathname for node in info.walk_nodes("/")},
                                             {node._v_pathname for node in expected.walk_nodes("/")})
                            # Includes case index, sample IDs, boundaries, both multiplier
                            # arrays and JSON records. None should depend on batching.
                            for leaf in expected.walk_nodes("/", classname="Leaf"):
                                np.testing.assert_array_equal(info.get_node(leaf._v_pathname).read(), leaf.read(),
                                                              err_msg=leaf._v_pathname)
                            for block in expected.walk_groups("/samples"):
                                if not block._v_name.startswith("block_"):
                                    continue
                                actual = info.get_node(block._v_pathname)
                                for name in ("first_sample_id", "stop_sample_id", "n_domains"):
                                    self.assertEqual(actual._v_attrs[name], block._v_attrs[name])
                        for sample_id in sorted(selected):
                            grid, values = streamed[sample_id]
                            expected_grid, expected_values = original[sample_id]
                            self.assertEqual(grid.shape, expected_grid.shape, f"sample {sample_id}")
                            self.assertEqual(values.shape, expected_values.shape, f"sample {sample_id}")
                            np.testing.assert_allclose(grid, expected_grid, rtol=1e-12, atol=1e-14,
                                                       err_msg=f"sample {sample_id}: energy")
                            np.testing.assert_allclose(values, expected_values, rtol=1e-12, atol=1e-12,
                                                       err_msg=f"sample {sample_id}: density")

    def test_batch_size_reproducibility_latin_hypercube(self):
        self._check_batch_size_reproducibility("latin_hypercube")

    def test_batch_size_reproducibility_monte_carlo(self):
        self._check_batch_size_reproducibility("monte_carlo")

    def test_systematic_partition_allocation_native(self):
        """Use TARA's real domain detector and verify hybrid case counts."""
        from dataset_generation.sampling_engine.cases import sampling_cases
        from core.sampler.domain_partitioner import DomainPartitioner

        settings = SimpleNamespace(
            n_samples=1_000_000, random_seed=42, batch_size=16, hdf5_chunk_rows=16,
            max_batch_matrix_mib=100, amplitude_method="fast", spatial_method="diffeomorphic",
            max_energy_shift_mev=5., max_amplitude_shift_pct=5.,
            sampling_method="latin_hypercube", grid_partition_method="automatic",
            manual_energy_ranges=None, automatic_partition_prominence_pct=1.,
            domain_splitting_strategy="systematic", correlation_strategy="independent",
            variable_coupling="independent", shared_grid_structure=True,
            freeze_origin=True, fast_amplitude_config=True,
        )
        energy = np.linspace(0., .12, 241)
        density = sum(np.exp(-((energy - center) / .004)**2)
                      for center in (.017, .040, .061, .082, .109))
        density[0] = 0.
        reference = PhononSpectra(pd.Series(density, index=energy))
        cases = sampling_cases(settings, reference)
        self.assertEqual([DomainPartitioner(reference, case).max_partitions for case in cases],
                         [5, 2, 3, 4])
        self.assertEqual([case.n_samples for case in cases], [303571, 196429, 232143, 267857])
        self.assertTrue(all(case.freeze_origin for case in cases))

    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_if_unique", new=lambda self, values: True)
    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_batch_if_unique",
           new=lambda self, values: np.ones(len(values), dtype=bool))
    def test_hybrid_generation_manifest_and_replay(self):
        """Exercise the complete compact generation path for distinct automatic partitions."""
        from dataset_generation import create_dataset as entry
        from dataset_generation import dataset_parameters as dataset
        from dataset_generation import sampling_parameters as sampling
        from dataset_generation.sampling_engine.cases import sampling_cases
        from dataset_generation.acceptance.scientific import _check_sample_ids, _check_multipliers

        total = 257
        energy = np.linspace(0., .12, 241)
        fixtures = {
            "three_domains": ((.017, .061, .109), [3, 2], [141, 116]),
            "five_domains": ((.017, .040, .061, .082, .109), [5, 2, 3, 4], [78, 50, 60, 69]),
        }
        base = dict(material_state="solid", atom_label="C", nuclear_data_library="fixture-library")
        parameters = {
            "three_domains": dataset.material_parameters(**base),
            "five_domains": dataset.material_parameters(
                **base, sampling_overrides={"max_energy_shift_mev": 3.},
                sampling_basis="test fixture", scientific_justification="Exercise override provenance"),
        }
        options = dict(
            N_SAMPLES=total, MAX_ENERGY_SHIFT_MEV=5., MAX_AMPLITUDE_SHIFT_PCT=5.,
            SAMPLING_METHOD="latin_hypercube", GRID_PARTITION_METHOD="automatic",
            MANUAL_ENERGY_RANGES=None, AUTOMATIC_PARTITION_PROMINENCE_PCT=1.,
            DOMAIN_SPLITTING_STRATEGY="systematic", CORRELATION_STRATEGY="independent",
            VARIABLE_COUPLING="independent", SHARED_GRID_STRUCTURE=True, FREEZE_ORIGIN=True,
            FAST_AMPLITUDE_CONFIG=True, AMPLITUDE_METHOD="fast", SPATIAL_METHOD="diffeomorphic",
            AUTO_NORMALIZE=True, BATCH_SIZE=16, HDF5_CHUNK_ROWS=16, MAX_BATCH_MATRIX_MIB=100,
        )
        expected_provenance = {
            "three_domains": dict(type="default", basis="graphite", scientific_justification=None, overrides={}),
            "five_domains": dict(type="material_specific", basis="test fixture",
                                 scientific_justification="Exercise override provenance",
                                 overrides={"max_energy_shift_mev": 3.}),
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original_root, replay_root = root / "original", root / "replay"
            original_root.mkdir()
            replay_root.mkdir()
            source = root / "fixture.ncmat"
            source.write_text("Synthetic reference fixture; no engine calculation.\n")
            templates = {".ncmat": source}
            for i, (material, (centers, domains, counts)) in enumerate(fixtures.items()):
                with self.subTest(material=material):
                    density = sum(np.exp(-((energy - center) / .004)**2) for center in centers)
                    density[0] = 0.

                    def reference():
                        return PhononSpectra(pd.Series(density.copy(), index=energy.copy()))

                    original_path = original_root / f"{material}.h5"
                    replay_path = replay_root / f"{material}.h5"
                    # Only the external reference reader, engine-template extraction and OS
                    # entropy are replaced. TARA sampling, storage and replay are real.
                    with patch.object(dataset, "MATERIAL_PARAMETERS", parameters, create=True), \
                         patch.multiple(sampling, **options), \
                         patch("dataset_generation.backends.reference.load_reference", side_effect=lambda *args: (
                             reference(), None, None)), \
                         patch.object(entry, "extract_parameters", return_value={"ncrystal": {"fixture": 1}}), \
                         patch("dataset_generation.analysis.reference_calculation.resolve_reference_mass",
                               return_value=(12.011, "ncmat_resolved_atomdata")):
                        with patch.object(sampling, "RANDOM_SEED", None), \
                             patch.object(entry.secrets, "randbits", return_value=42 + i) as entropy:
                            settings = entry._settings(material, templates)
                            original = entry._generate_dataset(settings, material, templates, original_path, software={})
                            entropy.assert_called_once_with(32)
                        with tables.open_file(original_path, "r") as info:
                            metadata = json.loads(info.root._v_attrs.metadata_json)
                            seed = metadata["random_seed"]
                            self.assertEqual(seed, 42 + i)
                            self.assertEqual(metadata["sampling_configuration"], expected_provenance[material])
                        with patch.object(sampling, "RANDOM_SEED", seed), \
                             patch.object(entry.secrets, "randbits") as entropy:
                            replay_settings = entry._settings(material, templates)
                            replay = entry._generate_dataset(replay_settings, material, templates, replay_path, software={})
                            entropy.assert_not_called()

                    cases = sampling_cases(settings, reference())
                    expected_spectra, actual_spectra = {}, {}
                    with tables.open_file(original_path, "r") as expected, tables.open_file(replay_path, "r") as actual:
                        for info, retained in ((expected, original), (actual, replay)):
                            self.assertEqual(json.loads(info.root._v_attrs.metadata_json), metadata)
                            self.assertEqual(metadata["n_samples"], total)
                            index = info.root.case_index.read()
                            np.testing.assert_array_equal(index["n_domains"], domains)
                            np.testing.assert_array_equal(index["n_samples"], counts)
                            np.testing.assert_array_equal(index["first_sample_id"], [1, *np.cumsum(counts)[:-1] + 1])
                            self.assertEqual(int(index["stop_sample_id"][-1]), total + 1)
                            self.assertEqual(int(index["n_samples"].sum()), total)
                            _check_sample_ids(info)
                            _check_multipliers(info)
                            np.testing.assert_array_equal(info.root.reference.energy_ev[:], retained[0][0])
                            np.testing.assert_array_equal(info.root.reference.density_per_ev[:], retained[0][1])
                            self.assertEqual(info.root.reference._v_attrs.original_starts_at_zero, retained[0][2])
                        # Compare every replayed spectrum against an independent dense
                        # TARA generation, not merely two copies of the same replay.
                        sample_id = 1
                        for case in cases:
                            dense = _dense_reference(settings, reference(), case)
                            for row in range(case.n_samples):
                                sample = dense.sample(row)
                                first, second = _sample(expected, sample_id), _sample(actual, sample_id)
                                target = (sample.energy_grid, sample.density_values)
                                _compare_sample(first, target)
                                _compare_sample(second, target)
                                if sample_id in original:
                                    _compare_sample(first, original[sample_id])
                                    _compare_sample(second, replay[sample_id])
                                expected_spectra[sample_id] = (first.energy_grid.copy(), first.density_values.copy())
                                actual_spectra[sample_id] = (second.energy_grid.copy(), second.density_values.copy())
                                sample_id += 1
                        self.assertEqual(sample_id, total + 1)
                    self._compare_execution_material(original_path, replay_path, expected_spectra, actual_spectra)

            # The manifest must be rebuilt from persisted metadata, even if the
            # material configuration is no longer available at publication time.
            with patch.object(dataset, "MATERIAL_PARAMETERS", {}, create=True):
                original_manifest = json.loads(write_manifest(original_root).read_text())
                replay_manifest = json.loads(write_manifest(replay_root).read_text())
            self.assertEqual(original_manifest, replay_manifest)
            catalog = {item["material_id"]: item for item in original_manifest["materials"]}
            self.assertEqual(set(catalog), set(fixtures))
            for material, item in catalog.items():
                self.assertEqual(item["n_samples"], total)
                self.assertTrue(item["has_reference"])
                self.assertEqual(item["sampling_configuration"], expected_provenance[material])
                self.assertEqual(item["temperature_model"], "fixed_vdos")
                self.assertNotIn("sampling_temperature_k", item)

    def _execution_material(self, path, material, sampling_method, ambient_seed):
        """Run the actual case builder and compact writer with a fixed validation seed."""
        from dataset_generation.sampling_engine.cases import sampling_cases
        from dataset_generation.workflow.streaming import _write_cases, _write_reference

        settings = SimpleNamespace(
            n_samples=97, random_seed=42, batch_size=16, hdf5_chunk_rows=16,
            max_batch_matrix_mib=100, amplitude_method="fast", spatial_method="diffeomorphic",
            max_energy_shift_mev=1., max_amplitude_shift_pct=5.,
            sampling_method=sampling_method, grid_partition_method="automatic",
            manual_energy_ranges=None, automatic_partition_prominence_pct=1.,
            domain_splitting_strategy=("random" if sampling_method == "monte_carlo" else "systematic"),
            correlation_strategy="independent", variable_coupling="independent",
            shared_grid_structure=True, freeze_origin=(True, False), fast_amplitude_config=True,
        )
        energy = np.linspace(0., .12, 241)
        centers = {"material_a": (.017, .040, .061, .082, .109),
                   "material_b": (.021, .049, .075, .101)}[material]
        density = sum(np.exp(-((energy - center) / .004)**2) for center in centers)
        density[0] = 0.
        reference = PhononSpectra(pd.Series(density, index=energy))
        selected = set(range(1, settings.n_samples + 1))

        # Deliberately change the caller's RNG state between runs. Check all
        # components, including the cached Gaussian, not just future draws.
        caller_state = np.random.get_state()
        try:
            np.random.seed(ambient_seed)
            np.random.normal()
            before = np.random.get_state()
            cases = sampling_cases(settings, reference)
            with tables.open_file(path, "w") as info:
                info.root._v_attrs.metadata_json = json.dumps({"auto_normalize_reference": True})
                _write_reference(info, reference)
                streamed = _write_cases(settings, info, reference, cases, selected)
            after = np.random.get_state()
            self.assertEqual(before[0], after[0])
            np.testing.assert_array_equal(before[1], after[1])
            self.assertEqual(before[2:], after[2:])
        finally:
            np.random.set_state(caller_state)

        self.assertEqual(list(streamed), list(range(1, settings.n_samples + 1)))
        return streamed

    def _compare_execution_material(self, baseline, actual, expected_spectra, actual_spectra):
        """Compare compact stochastic state exactly and every spectrum numerically."""
        with tables.open_file(baseline, "r") as expected, tables.open_file(actual, "r") as info:
            self.assertEqual({node._v_pathname for node in expected.walk_nodes("/")},
                             {node._v_pathname for node in info.walk_nodes("/")})
            for leaf in expected.walk_nodes("/", classname="Leaf"):
                np.testing.assert_array_equal(info.get_node(leaf._v_pathname).read(), leaf.read(),
                                              err_msg=leaf._v_pathname)
            for block in expected.walk_groups("/samples"):
                if block._v_name.startswith("block_"):
                    other = info.get_node(block._v_pathname)
                    for name in ("first_sample_id", "stop_sample_id", "n_domains"):
                        self.assertEqual(other._v_attrs[name], block._v_attrs[name])
            self.assertEqual(list(expected_spectra), list(actual_spectra))
            for sample_id, (energy, density) in expected_spectra.items():
                actual_energy, actual_density = actual_spectra[sample_id]
                self.assertEqual(actual_energy.shape, energy.shape, f"sample {sample_id}")
                self.assertEqual(actual_density.shape, density.shape, f"sample {sample_id}")
                np.testing.assert_allclose(actual_energy, energy, rtol=1e-12, atol=1e-14,
                                           err_msg=f"sample {sample_id}: energy")
                np.testing.assert_allclose(actual_density, density, rtol=1e-12, atol=1e-12,
                                           err_msg=f"sample {sample_id}: density")
                _compare_sample(_sample(info, sample_id), (energy, density))

    def _check_execution_reproducibility(self, sampling_method, compare_threads):
        """Materials run sequentially; Numba parallelizes TARA's numerical kernels."""
        from numba import config as numba_config, get_num_threads, set_num_threads

        previous_threads = get_num_threads()
        other_threads = min(4, numba_config.NUMBA_NUM_THREADS)
        if compare_threads and other_threads < 2:
            self.skipTest("Set NUMBA_NUM_THREADS >= 2 before Python starts to test parallel kernels")
        order = ("material_a", "material_b")
        try:
            set_num_threads(1)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                baseline = {}
                for index, material in enumerate(order):
                    baseline[material] = self._execution_material(
                        root / f"baseline_{material}.h5", material, sampling_method, 100 + index)
                if compare_threads:
                    set_num_threads(other_threads)
                    self.assertEqual(get_num_threads(), other_threads)
                    actual_order = order
                else:
                    actual_order = order[::-1]
                for index, material in enumerate(actual_order):
                    with self.subTest(material=material, sampling_method=sampling_method):
                        target = root / f"actual_{material}.h5"
                        actual = self._execution_material(target, material, sampling_method, 200 + index)
                        self._compare_execution_material(root / f"baseline_{material}.h5", target,
                                                         baseline[material], actual)
        finally:
            set_num_threads(previous_threads)

    def test_material_order_and_rng_isolation_latin_hypercube(self):
        self._check_execution_reproducibility("latin_hypercube", compare_threads=False)

    def test_material_order_and_rng_isolation_monte_carlo(self):
        self._check_execution_reproducibility("monte_carlo", compare_threads=False)

    def test_numba_thread_reproducibility_latin_hypercube(self):
        self._check_execution_reproducibility("latin_hypercube", compare_threads=True)

    def test_numba_thread_reproducibility_monte_carlo(self):
        self._check_execution_reproducibility("monte_carlo", compare_threads=True)

    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_if_unique", new=lambda self, values: True)
    @patch("dataset_generation.workflow.streaming.ThermodynamicDuplicateIndex.add_batch_if_unique",
           new=lambda self, values: np.ones(len(values), dtype=bool))
    def _check_retrospective_reproducibility(self, sampling_method):
        """Regenerate a production design using only its recorded effective seed."""
        from dataset_generation import create_dataset as entry
        from dataset_generation import dataset_parameters as dataset
        from dataset_generation import sampling_parameters as sampling

        material = "graphite"
        energy = np.linspace(0., .12, 241)
        density = sum(np.exp(-((energy - center) / .004)**2)
                      for center in (.017, .040, .061, .082, .109))
        density[0] = 0.
        parameters = {material: dataset.material_parameters(
            material_state="solid", atom_label="C", nuclear_data_library="fixture-library")}
        # Override all scientific/storage options, so local HPC configuration
        # edits cannot change the regression design or make it expensive.
        options = dict(
            N_SAMPLES=97, MAX_ENERGY_SHIFT_MEV=1., MAX_AMPLITUDE_SHIFT_PCT=5.,
            SAMPLING_METHOD=sampling_method, GRID_PARTITION_METHOD="automatic",
            MANUAL_ENERGY_RANGES=None, AUTOMATIC_PARTITION_PROMINENCE_PCT=1.,
            DOMAIN_SPLITTING_STRATEGY=("random" if sampling_method == "monte_carlo" else "systematic"),
            CORRELATION_STRATEGY="independent", VARIABLE_COUPLING="independent",
            SHARED_GRID_STRUCTURE=True, FREEZE_ORIGIN=(True, False), FAST_AMPLITUDE_CONFIG=True,
            AMPLITUDE_METHOD="fast", SPATIAL_METHOD="diffeomorphic", AUTO_NORMALIZE=True,
            BATCH_SIZE=16, HDF5_CHUNK_ROWS=16, MAX_BATCH_MATRIX_MIB=100,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture.ncmat"
            source.write_text("Synthetic reference fixture; no engine calculation.\n")
            templates = {".ncmat": source}
            original_path, replay_path = root / "original.h5", root / "replay.h5"
            # Keep source reading and engine-template extraction out of scope;
            # use the real entry-point settings, generation, metadata and writer.
            with patch.object(dataset, "MATERIAL_PARAMETERS", parameters, create=True), \
                 patch.multiple(sampling, **options), \
                 patch("dataset_generation.backends.reference.load_reference", side_effect=lambda *args: (
                     PhononSpectra(pd.Series(density.copy(), index=energy.copy())), None, None)), \
                 patch.object(entry, "extract_parameters", return_value={"ncrystal": {"fixture": 1}}), \
                 patch("dataset_generation.analysis.reference_calculation.resolve_reference_mass",
                       return_value=(12.011, "ncmat_resolved_atomdata")):
                with patch.object(sampling, "RANDOM_SEED", None), \
                     patch.object(entry.secrets, "randbits", wraps=entry.secrets.randbits) as entropy:
                    settings = entry._settings(material, templates)
                    original = entry._generate_dataset(settings, material, templates, original_path, software={})
                    entropy.assert_called_once_with(32)
                with tables.open_file(original_path, "r") as info:
                    original_metadata = json.loads(info.root._v_attrs.metadata_json)
                    recorded_seed = original_metadata["random_seed"]
                    self.assertIs(type(recorded_seed), int)
                    self.assertTrue(0 <= recorded_seed < 2**32)
                    self.assertEqual(recorded_seed, settings.random_seed)

                # The only seed input for the second run is the persisted value.
                with patch.object(sampling, "RANDOM_SEED", recorded_seed), \
                     patch.object(entry.secrets, "randbits") as entropy:
                    replay_settings = entry._settings(material, templates)
                    replay = entry._generate_dataset(replay_settings, material, templates, replay_path, software={})
                    entropy.assert_not_called()

            self.assertEqual(set(original), set(replay))
            self.assertIn(acceptance_sample_id(recorded_seed, material, "ncrystal", settings.n_samples), original)
            with tables.open_file(original_path, "r") as expected, tables.open_file(replay_path, "r") as actual:
                self.assertEqual(original_metadata, json.loads(actual.root._v_attrs.metadata_json))
                # Dataset IDs are intentionally different; compare scientific
                # contents, not the HDF5 binary representation.
                original_spectra = {}
                replay_spectra = {}
                for sample_id in range(1, settings.n_samples + 1):
                    first = _sample(expected, sample_id)
                    second = _sample(actual, sample_id)
                    original_spectra[sample_id] = (first.energy_grid.copy(), first.density_values.copy())
                    replay_spectra[sample_id] = (second.energy_grid.copy(), second.density_values.copy())
                    if sample_id in original:
                        _compare_sample(first, original[sample_id])
                        _compare_sample(second, replay[sample_id])
                        _compare_sample(second, original[sample_id])
                for info, targets in ((expected, original), (actual, replay)):
                    np.testing.assert_array_equal(info.root.reference.energy_ev[:], targets[0][0])
                    np.testing.assert_array_equal(info.root.reference.density_per_ev[:], targets[0][1])
                    self.assertEqual(info.root.reference._v_attrs.original_starts_at_zero, targets[0][2])
            self._compare_execution_material(original_path, replay_path, original_spectra, replay_spectra)

    def test_retrospective_reproducibility_latin_hypercube(self):
        self._check_retrospective_reproducibility("latin_hypercube")

    def test_retrospective_reproducibility_monte_carlo(self):
        self._check_retrospective_reproducibility("monte_carlo")

    def test_array_path_matches_native_thermodynamic_descriptors(self):
        from dataset_generation.workflow.streaming import _streamed_spectrum_arrays
        from dataset_generation.analysis.duplicate_descriptors import thermodynamic_properties
        # Both zero-origin and positive-origin paths, nonuniform physical
        # spacing, unnormalized inputs and a padded batch grid.
        for origin in (0., .001):
            grid = origin + .12 * np.linspace(0., 1., 241)**1.2
            for n in (170, 241):
                for scale in (.3, 1., 8.):
                    with self.subTest(origin=origin, length=n, scale=scale):
                        density = scale * grid**2 * np.exp(-grid / .02)
                        padded = density.copy()
                        padded[n:] = 0.
                        batch = SimpleNamespace(energy_grid=grid.copy(), density=padded[None, :],
                                                sample_lengths=np.array([n]))
                        legacy = PhononSpectra(pd.Series(density[:n].copy(), index=grid[:n].copy()),
                                               auto_normalize=True)
                        energy, values = _streamed_spectrum_arrays(batch, 0)
                        np.testing.assert_array_equal(energy, legacy.energy_grid)
                        np.testing.assert_array_equal(values, legacy.density_values)
                        np.testing.assert_array_equal(
                            thermodynamic_properties(energy, values),
                            thermodynamic_properties(legacy.energy_grid, legacy.density_values))
                        np.testing.assert_array_equal(batch.energy_grid, grid)
                        np.testing.assert_array_equal(batch.density[0], padded)

    def test_thermodynamic_filter_native_repeated_cases_and_replay(self):
        """Use native physics and repeated designs to force cross-case duplicates."""
        from dataset_generation.workflow.streaming import write_dataset
        from dataset_generation.analysis.duplicate_descriptors import thermodynamic_properties, RELATIVE_TOLERANCE
        energy = np.linspace(0., .12, 241)
        density = energy**2 * sum(np.exp(-((energy - center) / .006)**2)
                                  for center in (.017, .061, .109))
        reference = PhononSpectra(pd.Series(density, index=energy))
        for method in ("latin_hypercube", "monte_carlo"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path = root / "graphite.h5"
                case = TaraConfig(n_samples=13, random_seed=42, sampling_method=method,
                                  max_energy_shift_mev=3., max_amplitude_shift_pct=5.,
                                  grid_partition_method="manual", manual_energy_ranges=[(0., .05), (.05, .12)],
                                  correlation_strategy="independent", variable_coupling="independent")
                settings = SimpleNamespace(n_samples=26, random_seed=42, hdf5_chunk_rows=3,
                                           batch_size=4, max_batch_matrix_mib=100,
                                           amplitude_method="fast", spatial_method="diffeomorphic",
                                           grid_partition_method="manual")
                metadata = dict(material="graphite", n_samples=26, reference_format="ncmat", state="solid",
                                atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                                auto_normalize_reference=True, random_seed=42,
                                sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
                dense = _dense_reference(settings, reference, case)
                seen = [thermodynamic_properties(reference.energy_grid, reference.density_values)]
                survivors = []
                for i in range(case.n_samples):
                    sample = dense.sample(i)
                    vector = thermodynamic_properties(sample.energy_grid, sample.density_values)
                    if any(np.all(np.abs(vector - prev) <= RELATIVE_TOLERANCE *
                                  np.maximum(np.abs(vector), np.abs(prev))) for prev in seen):
                        continue
                    seen.append(vector)
                    survivors.append((sample.energy_grid, sample.density_values))
                self.assertGreater(len(survivors), 0)
                expected = write_dataset(settings, path, reference, [case, case],
                                         {"ncrystal": {"fixture": 1}}, metadata)
                replay_root = root / "replay"
                replay_root.mkdir()
                replay = replay_root / "graphite.h5"
                expected_replay = write_dataset(settings, replay, reference, [case, case],
                                                {"ncrystal": {"fixture": 1}}, metadata)
                spectra = dict(enumerate(survivors, 1))
                self._compare_execution_material(path, replay, spectra, spectra)
                with tables.open_file(path) as info:
                    recorded = json.loads(info.root._v_attrs.metadata_json)
                    self.assertEqual(recorded["n_samples"], len(survivors))
                    self.assertEqual(recorded["thermodynamic_validation"]["rejected_duplicates"], 26-len(survivors))
                    planned = json.loads(info.root.candidate_cases_json[:].tobytes())
                    self.assertEqual([row["accepted_samples"] for row in planned], [len(survivors), 0])
                    self.assertEqual(len(info.root.case_index), 1)
                    for sample_id, spectrum in spectra.items():
                        _compare_sample(_sample(info, sample_id), spectrum)
                    self.assertIn(recorded["acceptance_sample_ids"]["ncrystal"], expected)
                self.assertEqual(set(expected), set(expected_replay))
                for sample_id in expected:
                    for a, b in zip(expected[sample_id], expected_replay[sample_id]):
                        np.testing.assert_array_equal(a, b)
                with patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])):
                    validate_all(root, ["graphite"], 42, {"graphite": expected})
                item = json.loads(write_manifest(root).read_text())["materials"][0]
                self.assertEqual(item["n_samples"], len(survivors))
                self.assertEqual(item["thermodynamic_validation"]["candidate_samples"], 26)

    def test_native_ensemble_characterization_preserves_replay(self):
        """Compare accepted physical values to individual P16 calculations."""
        from dataset_generation.workflow import streaming as storage
        from dataset_generation.analysis.physical_thermodynamics import characterize_reference
        from dataset_generation.persistence.ensemble_thermodynamics import read_ensemble_thermodynamics
        from tests.generator_tests.fixtures.ensemble import flatten
        energy = np.linspace(0., .12, 241)
        density = energy**2 * sum(np.exp(-((energy - center) / .006)**2)
                                  for center in (.017, .061, .109))
        reference = PhononSpectra(pd.Series(density, index=energy))
        characterization = dict(characterize_reference(
            reference.energy_grid, reference.density_values, mass_amu=12.011, atom_label="C"),
            mass_source="ncmat_resolved_atomdata", reference_format="ncmat")
        case = TaraConfig(n_samples=13, random_seed=42, sampling_method="latin_hypercube",
                          max_energy_shift_mev=3., max_amplitude_shift_pct=5.,
                          grid_partition_method="manual", manual_energy_ranges=[(0., .05), (.05, .12)],
                          correlation_strategy="independent", variable_coupling="independent")
        settings = SimpleNamespace(n_samples=26, random_seed=42, hdf5_chunk_rows=3,
                                   batch_size=4, max_batch_matrix_mib=100,
                                   amplitude_method="fast", spatial_method="diffeomorphic",
                                   grid_partition_method="manual")
        meta = dict(material="graphite", n_samples=26, reference_format="ncmat", state="solid",
                    atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                    auto_normalize_reference=True, sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
        engines = {"ncrystal": {"fixture": 1}}
        summarize = storage.summarize_ensemble
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            baseline = root / "baseline.h5"
            storage.write_dataset(settings, baseline, reference, [case, case], engines, meta)
            matrices = []
            def capture(values, refs):
                matrices.append(values.copy())
                return summarize(values, refs)
            for batch_size in (4, 7):
                settings.batch_size = batch_size
                path = root / f"batch_{batch_size}.h5"
                with patch.object(storage, "summarize_ensemble", side_effect=capture):
                    storage.write_dataset(settings, path, reference, [case, case], engines, meta,
                                          reference_characterization=characterization)
                with tables.open_file(baseline) as old, tables.open_file(path) as new:
                    for leaf in old.walk_nodes("/", classname="Leaf"):
                        np.testing.assert_array_equal(new.get_node(leaf._v_pathname).read(), leaf.read())
                    count = json.loads(new.root._v_attrs.metadata_json)["n_samples"]
                    self.assertTrue(0 < count <= 13)
                    read_ensemble_thermodynamics(new, accepted_samples=count)
                    oracle = []
                    for sample_id in range(1, count+1):
                        sample = _sample(new, sample_id)
                        oracle.append(flatten(characterize_reference(
                            sample.energy_grid, sample.density_values, mass_amu=12.011, atom_label="C")))
                    np.testing.assert_allclose(matrices[-1], oracle, rtol=1e-12, atol=1e-10)
                self.assertFalse(list(root.glob("ensemble_properties_*.bin")))
            np.testing.assert_allclose(matrices[0], matrices[1], rtol=1e-12, atol=1e-10)

    def test_old_api_is_rejected(self):
        """Require both public replay methods before HPC submission or generation."""
        with patch.object(TaraSampler, "reconstruct_sample", None):
            with self.assertRaisesRegex(RuntimeError, "public reconstruction API"):
                tara_backend.check_generation_api()
        with patch.object(TaraSampler, "stream_ensemble", None, create=True):
            with self.assertRaisesRegex(RuntimeError, "public stream_ensemble API"):
                tara_backend.check_generation_api()
