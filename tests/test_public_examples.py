"""Read-only public examples on compact fixtures; no native ENDF calculation."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tables

from test_dataset_workflow import make_file

ROOT = Path(__file__).resolve().parents[1]
# Import example directly, independent of how the checkout is installed.
sys.path.insert(0, str(ROOT / "examples"))
try:
    from reconstruct_spectrum import replay
finally:
    sys.path.pop(0)


class MetadataExampleTests(unittest.TestCase):
    def test_examples_are_read_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "graphite.h5"
            make_file(path, ("ncrystal",))
            before = hashlib.sha256(path.read_bytes()).digest()
            output = subprocess.check_output(
                [sys.executable, str(ROOT / "examples/inspect_dataset.py"), str(path)], text=True,
            )
            self.assertIn('"material": "graphite"', output)
            self.assertIn("Reference points: 3", output)
            energy, density = replay(path, 0)
            np.testing.assert_array_equal(energy, [0., .01, .02])
            np.testing.assert_array_equal(density, [0., 100., 0.])
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                replay(path, -1)
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)


try:
    import pandas as pd
    from core.config import TaraConfig
    from core.data.input_pdos import PhononSpectra
    from core.sampler.concrete_samplers import TaraSampler
except ModuleNotFoundError:
    TaraSampler = None


@unittest.skipIf(TaraSampler is None, "TARA is not installed")
class ReplayExampleTests(unittest.TestCase):
    def test_replay_matches_public_api_for_both_coupling_modes(self):
        from dataclasses import asdict
        for coupling in ("independent", "coupled"):
            with self.subTest(coupling=coupling), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "graphite.h5"
                make_file(path, ("ncrystal",))
                # Build a valid standardized reference and case for this fixture.
                energy = np.linspace(0., .1, 200)
                reference = PhononSpectra(pd.Series(energy**2 * (.1-energy), index=energy))
                config = TaraConfig(n_samples=2, random_seed=42, grid_partition_method="manual",
                                    manual_energy_ranges=[(0., .1)], variable_coupling=coupling,
                                    max_energy_shift_mev=2., max_amplitude_shift_pct=5.)
                sampler = TaraSampler(config=config, spectra=reference, amplitude_method="fast",
                                      spatial_method="diffeomorphic")
                boundaries = np.array([[0., .1]])
                spatial = np.array([[.2], [-.3]])
                amplitude = np.array([[.1], [.4]]) if coupling == "independent" else None
                expected = sampler.reconstruct_sample(boundaries=boundaries,
                                                      spatial_multipliers=spatial[0],
                                                      amplitude_multipliers=None if amplitude is None else amplitude[0])
                with tables.open_file(path, "a") as data:
                    group = data.root.samples.case_000001
                    block = group.block_000000
                    for node in (data.root.reference.energy_ev, data.root.reference.density_per_ev,
                                 group.config_json, group.generation_json):
                        node._f_remove()
                    data.create_array(data.root.reference, "energy_ev", reference.energy_grid)
                    data.create_array(data.root.reference, "density_per_ev", reference.density_values)
                    data.root.reference._v_attrs.original_starts_at_zero = reference.original_starts_at_zero
                    for name, value in (("config_json", asdict(config)), ("generation_json", {
                        "amplitude_method": "fast", "spatial_method": "diffeomorphic"})):
                        data.create_array(group, name, np.frombuffer(json.dumps(value).encode(), dtype=np.uint8))
                    block.boundaries_ev[:] = boundaries
                    if amplitude is None:
                        block.amplitude_multipliers._f_remove()
                before = hashlib.sha256(path.read_bytes()).digest()
                actual_energy, actual_density = replay(path, 1)
                np.testing.assert_allclose(actual_energy, expected.energy_grid, rtol=1e-12, atol=1e-14)
                np.testing.assert_allclose(actual_density, expected.density_values, rtol=1e-12, atol=1e-12)
                with self.assertRaisesRegex(ValueError, "not found"):
                    replay(path, 3)
                self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)
