"""Exercise real TARA 1.0.1 stochastic generation and compact HDF5 replay.

No NJOY or NCrystal calculation is executed by these regression tests.
"""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tables

from dataset_generation.manifest import write_manifest
from dataset_generation.validation import _sample, _compare_sample, validate_all
from dataset_generation import tara_backend
from test_dataset_workflow import fake_endf

try:
    import pandas as pd
    from core.config import TaraConfig
    from core.data.input_pdos import PhononSpectra
    from core.sampler.concrete_samplers import TaraSampler
except ModuleNotFoundError:
    TaraSampler = None


@unittest.skipIf(TaraSampler is None, "TARA is not installed")
class CompactStorageTests(unittest.TestCase):
    def test_compact_roundtrip(self):
        """Preserve exact reference, topology and multiplier arrays across replay."""
        from dataset_generation.storage import write_dataset
        from dataset_generation.sampling import generate_ensemble
        for correlation, coupling in (("independent", "independent"), ("random_group", "coupled"),
                                      ("random_group", "independent"), ("independent", "coupled")):
            with self.subTest(correlation=correlation, coupling=coupling), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path = root / "graphite.h5"
                # Non-zero source origin exercises preservation of origin provenance.
                energy = np.linspace(.001, .1, 160)
                density = sum(np.exp(-((energy - center) / .006)**2) for center in (.02, .05, .08))
                reference = PhononSpectra(pd.Series(density, index=energy))
                case = TaraConfig(n_samples=9, random_seed=42, max_energy_shift_mev=3.,
                                  max_amplitude_shift_pct=5., grid_partition_method="manual",
                                  manual_energy_ranges=[(0., .04), (.06, .1)],
                                  correlation_strategy=correlation, variable_coupling=coupling)
                cases = [case, replace(case, freeze_origin=False, n_samples=7)]
                settings = SimpleNamespace(n_samples=16, random_seed=42, hdf5_chunk_rows=3,
                                           batch_size=4, max_case_matrix_mib=100,
                                           amplitude_method="fast", spatial_method="diffeomorphic",
                                           grid_partition_method="manual")
                metadata = dict(material="graphite", n_samples=16, reference_format="ncmat", state="solid",
                                atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                                auto_normalize_reference=True,
                                sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
                generated = [generate_ensemble(settings, reference, c) for c in cases]
                with patch("dataset_generation.storage.generate_ensemble", side_effect=generated):
                    expected = write_dataset(settings, path, reference, cases, {"ncrystal": {"fixture": 1}}, metadata)
                self.assertEqual(len(expected), 1)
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
                    self.assertEqual(engine.call_count, 1)
                self.assertEqual(json.loads(write_manifest(root).read_text())["materials"][0]["n_samples"], 16)
                self.assertEqual(set(p.name for p in root.iterdir()), {"manifest.json", "graphite.h5"})

    def test_varying_topologies_crossfade(self):
        """Replay multiple topology blocks, with IDs preserved across block boundaries."""
        from dataset_generation.storage import write_dataset
        from dataset_generation.sampling import generate_ensemble
        energy = np.linspace(0., .12, 241)
        density = sum(np.exp(-((energy - center) / .004)**2)
                      for center in (.017, .040, .061, .082, .109))
        density[0] = 0.
        reference = PhononSpectra(pd.Series(density, index=energy))
        for strategy in ("deterministic", "random"):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path = root / "graphite.h5"
                case = TaraConfig(n_samples=13, random_seed=42, max_energy_shift_mev=1.,
                                  max_amplitude_shift_pct=5., domain_splitting_strategy=strategy)
                settings = SimpleNamespace(n_samples=13, random_seed=42, hdf5_chunk_rows=3,
                                           batch_size=4, max_case_matrix_mib=100,
                                           amplitude_method="fast", spatial_method="crossfade",
                                           grid_partition_method="automatic")
                metadata = dict(material="graphite", n_samples=13, reference_format="ncmat", state="solid",
                                atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                                auto_normalize_reference=True,
                                sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
                generated = generate_ensemble(settings, reference, case)
                self.assertGreater(len(generated.sampling_blocks), 1)
                with patch("dataset_generation.storage.generate_ensemble", return_value=generated):
                    write_dataset(settings, path, reference, [case], {"ncrystal": {"fixture": 1}}, metadata)
                with tables.open_file(path) as info:
                    for sample_id in range(1, 14):
                        original = generated.sample(sample_id-1)
                        _compare_sample(_sample(info, sample_id), (original.energy_grid, original.density_values))
                self.assertEqual(json.loads(write_manifest(root).read_text())["materials"][0]["n_samples"], 13)

    def test_old_api_is_rejected(self):
        """Require both public replay methods before HPC submission or generation."""
        with patch.object(TaraSampler, "reconstruct_sample", None):
            with self.assertRaisesRegex(RuntimeError, "public reconstruction API"):
                tara_backend.check_replay_api()


if __name__ == "__main__":
    unittest.main()
