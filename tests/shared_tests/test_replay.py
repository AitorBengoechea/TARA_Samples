"""One owning suite for common replay contracts, without a native runtime."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tables

from dataset_generation.persistence.json_arrays import decode_json_array
from tara_samples import dataset
from tara_samples._shared.replay import read_multipliers, restore_reference, restore_sampler


class ReplayContractTests(unittest.TestCase):
    def test_reference_and_sampler_arguments(self):
        """Only TARA restores standardized arrays and recorded sampler configuration."""
        spectra = Mock()
        config, sampler = Mock(), Mock()
        modules = {
            "core.data.input_pdos": SimpleNamespace(PhononSpectra=spectra),
            "core.config": SimpleNamespace(TaraConfig=config),
            "core.sampler.concrete_samplers": SimpleNamespace(TaraSampler=sampler),
        }
        with tempfile.TemporaryDirectory() as directory, tables.open_file(Path(directory) / "fixture.h5", "w") as h:
            source = h.create_group("/", "reference")
            h.create_array(source, "energy_ev", [0., 1., 2.])
            h.create_array(source, "density_per_ev", [0., 1., 0.])
            source._v_attrs.sample_id = 0
            source._v_attrs.original_starts_at_zero = False
            with patch.dict(sys.modules, modules):
                result = dataset._read_reference(h, {"auto_normalize_reference": True})
                self.assertIs(result, spectra.from_standardized.return_value)
                args, kwargs = spectra.from_standardized.call_args
                np.testing.assert_array_equal(args[0], [0., 1., 2.])
                np.testing.assert_array_equal(args[1], [0., 1., 0.])
                self.assertEqual(kwargs, {"original_starts_at_zero": False, "normalized": True})
                # The shared primitive forwards the raw flag (generator's policy).
                restore_reference(source, original_starts_at_zero=np.bool_(False), normalized=True)
                self.assertIsInstance(spectra.from_standardized.call_args.kwargs["original_starts_at_zero"], np.bool_)
                source._v_attrs.sample_id = 1
                with self.assertRaisesRegex(ValueError, "sample ID 0"):
                    dataset._read_reference(h, {"auto_normalize_reference": True})
                generation = {"amplitude_method": "fast", "spatial_method": "diffeomorphic"}
                self.assertIs(restore_sampler(result, {"n_samples": 3}, generation), sampler.return_value)
                config.assert_called_once_with(n_samples=3)
                sampler.assert_called_once_with(config=config.return_value, spectra=result, **generation)

    def test_sparse_and_bounded_slice_read_own_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            with tables.open_file(Path(directory) / "fixture.h5", "w") as h:
                group = h.create_group("/", "block")
                h.create_array(group, "spatial_multipliers", np.arange(12).reshape(4, 3))
                h.create_array(group, "amplitude_multipliers", np.arange(4).reshape(4, 1))
                sparse = read_multipliers(group, 2, group.amplitude_multipliers)
                coupled = read_multipliers(group, slice(1, 3), None)
                shared = read_multipliers(group, slice(1, 3), group.amplitude_multipliers)
            np.testing.assert_array_equal(sparse[0], [6, 7, 8])
            np.testing.assert_array_equal(sparse[1], [2])
            np.testing.assert_array_equal(coupled[0], [[3, 4, 5], [6, 7, 8]])
            self.assertIsNone(coupled[1])
            np.testing.assert_array_equal(shared[1], [[1], [2]])

    def test_json_decoding_policies_remain_distinct(self):
        payload = {"label": "é", "count": 2}
        for encoding in ("utf-8", "utf-16"):
            values = np.frombuffer(json.dumps(payload, ensure_ascii=False).encode(encoding), dtype=np.uint8)
            node = SimpleNamespace(read=lambda: values)
            self.assertEqual(dataset._read_json(node), payload)
            if encoding == "utf-8":
                self.assertEqual(decode_json_array(values), payload)
            else:
                with self.assertRaises(UnicodeDecodeError):
                    decode_json_array(values)

    def test_shared_import_is_lazy_and_has_no_application_back_edge(self):
        root = str(Path(__file__).resolve().parents[2])
        probe = """
import sys
sys.path.insert(0, sys.argv[1])
before = set(sys.modules)
import tara_samples._shared.replay
for name in set(sys.modules) - before:
    assert not name.startswith(('dataset_generation', 'tara_samples.local',
        'tara_samples.selection', 'tara_samples.export', 'core', 'analyzer',
        'tables', 'numpy')), name
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", probe, root], check=True)
