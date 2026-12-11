"""Native TARA regression of additive VDOS statistics and immutable samples.

The local acceptance procedure additionally loads write_dataset from the
exact pre-patch Git commit and passes it to check_writer_equivalence.
No NJOY or NCrystal evaluation is performed by this native replay test.
"""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest

import numpy as np
import tables

from tara_samples._shared.ensemble_vdos import FIELDS, read_ensemble_vdos
from tests.generator_tests.unit.test_ensemble_vdos import oracle


@unittest.skipIf(importlib.util.find_spec("core") is None or
                 importlib.util.find_spec("analyzer") is None, "TARA is not installed")
class NativeEnsembleVDOSTests(unittest.TestCase):
    def assert_bytes(self, a, b, label):
        a, b = np.asarray(a), np.asarray(b)
        self.assertEqual(a.dtype, b.dtype, label)
        self.assertEqual(a.shape, b.shape, label)
        self.assertEqual(a.tobytes(), b.tobytes(), label)

    def compare_statistics(self, actual, expected):
        np.testing.assert_allclose(actual["energy_ev"], expected["energy_ev"], rtol=1e-12, atol=1e-14)
        for name in FIELDS[1:]:
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-12, atol=1e-12,
                                       err_msg=name)

    def check_writer_equivalence(self, baseline_writer=None):
        """All retained rows; duplicate filtering and original stored leaf bytes.

        With baseline_writer, compare to the unmodified production writer
        including its 30 thermodynamic properties. Otherwise exercise the
        unchanged low-level path (no ensemble characterization) as a control.
        """
        import pandas as pd
        from core.config import TaraConfig
        from core.data.input_pdos import PhononSpectra
        from dataset_generation.acceptance.scientific import _sample
        from dataset_generation.analysis.physical_thermodynamics import characterize_reference
        from dataset_generation.workflow.streaming import write_dataset
        from tara_samples import dataset as published

        for method in ("latin_hypercube", "monte_carlo"):
            for origin in (0., .001):
                with self.subTest(method=method, origin=origin), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    x = np.linspace(origin, .12, 241)
                    y = x**2 * sum(np.exp(-((x - center) / .006)**2)
                                   for center in (.017, .061, .109))
                    reference = PhononSpectra(pd.Series(y, index=x))
                    characterization = dict(characterize_reference(
                        reference.energy_grid, reference.density_values, mass_amu=12.011, atom_label="C"),
                        mass_source="ncmat_resolved_atomdata", reference_format="ncmat")
                    case = TaraConfig(n_samples=13, random_seed=42, sampling_method=method,
                                      max_energy_shift_mev=3., max_amplitude_shift_pct=5.,
                                      grid_partition_method="manual",
                                      manual_energy_ranges=[(0., .05), (.05, .12)],
                                      correlation_strategy="independent", variable_coupling="independent",
                                      freeze_origin=True)
                    cases = [case, case, replace(case, freeze_origin=False)]
                    settings = SimpleNamespace(n_samples=39, random_seed=42, hdf5_chunk_rows=3,
                                               batch_size=4, max_batch_matrix_mib=100,
                                               amplitude_method="fast", spatial_method="diffeomorphic",
                                               grid_partition_method="manual")
                    metadata = dict(material="graphite", n_samples=39, reference_format="ncmat", state="solid",
                                    atom_label="C", temperature_k=293.6, nuclear_data_library="fixture-library",
                                    auto_normalize_reference=True, random_seed=42,
                                    sources={".ncmat": {"nuclear_data_library": "fixture-library"}})
                    engines = {"ncrystal": {"fixture": 1}}
                    old, new, other = (root / f"{name}.h5" for name in ("baseline", "modified", "other_batch"))
                    kwargs = ({"reference_characterization": characterization} if baseline_writer else {})
                    start = perf_counter()
                    before = (baseline_writer or write_dataset)(settings, old, reference, cases, engines,
                                                                metadata, **kwargs)
                    baseline_seconds = perf_counter() - start
                    start = perf_counter()
                    after = write_dataset(settings, new, reference, cases, engines, metadata,
                                          reference_characterization=characterization)
                    updated_seconds = perf_counter() - start
                    self.assertEqual(set(before), set(after))
                    for sample_id, expected in before.items():
                        for a, b in zip(expected[:2], after[sample_id][:2], strict=True):
                            self.assert_bytes(a, b, f"retained sample {sample_id}")
                    self.assertEqual(before[0][2], after[0][2])
                    with tables.open_file(old) as a, tables.open_file(new) as b:
                        old_meta = json.loads(a.root._v_attrs.metadata_json)
                        new_meta = json.loads(b.root._v_attrs.metadata_json)
                        self.assertTrue(new_meta["has_ensemble_vdos"])
                        count = new_meta["n_samples"]
                        self.assertTrue(0 < count <= 26)
                        self.assertGreater(new_meta["thermodynamic_validation"]["rejected_duplicates"], 0)
                        comparable = dict(new_meta)
                        comparable.pop("has_ensemble_vdos")
                        if baseline_writer is None:
                            comparable.pop("has_reference_thermodynamics")
                            comparable.pop("has_ensemble_thermodynamics")
                        self.assertEqual(old_meta, comparable)
                        self.assertEqual(a.root._v_attrs.schema_version, b.root._v_attrs.schema_version)
                        for leaf in a.walk_nodes("/", classname="Leaf"):
                            self.assert_bytes(leaf.read(), b.get_node(leaf._v_pathname).read(), leaf._v_pathname)
                        ids = list(range(1, count + 1))
                        rows = []
                        for sample_id in ids:
                            first, second = _sample(a, sample_id), _sample(b, sample_id)
                            self.assert_bytes(first.energy_grid, second.energy_grid, f"generator grid {sample_id}")
                            self.assert_bytes(first.density_values, second.density_values,
                                              f"generator density {sample_id}")
                            self.assertEqual(first.original_starts_at_zero, second.original_starts_at_zero)
                        # Independently consume the public utilization replay path.
                        for expected_id, ((id_a, first), (id_b, second)) in zip(
                                ids, zip(published._reconstruct(a, old_meta, ids),
                                         published._reconstruct(b, new_meta, ids), strict=True), strict=True):
                            self.assertEqual((id_a, id_b), (expected_id, expected_id))
                            self.assert_bytes(first.energy_grid, second.energy_grid, f"utilization grid {id_a}")
                            self.assert_bytes(first.density_values, second.density_values,
                                              f"utilization density {id_a}")
                            rows.append((second.energy_grid.copy(), second.density_values.copy()))
                        actual = read_ensemble_vdos(b, accepted_samples=count)
                        self.compare_statistics(actual, oracle(b.root.reference.energy_ev[:], rows))
                    # No byte-equivalence claim across different TARA batch sizes;
                    # use the existing numerical replay tolerance for this gate.
                    settings.batch_size = 7
                    write_dataset(settings, other, reference, cases, engines, metadata,
                                  reference_characterization=characterization)
                    with tables.open_file(other) as h:
                        self.compare_statistics(read_ensemble_vdos(h, accepted_samples=count), actual)
                    self.assertFalse(list(root.glob("ensemble_vdos_*")))
                    self.assertFalse(list(root.glob("ensemble_properties_*.bin")))
                    print(f"VDOS_NATIVE_PARITY method={method} origin={origin} accepted={count} "
                          f"baseline_s={baseline_seconds:.6f} updated_s={updated_seconds:.6f} "
                          f"baseline_bytes={old.stat().st_size} updated_bytes={new.stat().st_size}", flush=True)

    def test_native_accepted_population_and_replay(self):
        self.check_writer_equivalence()
