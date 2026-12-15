"""Portable XS export contracts; native parity is in NativeCrossSectionTests."""

import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from contextlib import redirect_stdout, redirect_stderr
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tara_samples import ensemble as api
from tara_samples.export import cross_sections as xs, ensemble_xs as export


class EnsembleXSTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "base.endf"
        self.base.write_bytes(b"base evaluation")
        self.executable = self.root / "njoy"
        self.executable.write_bytes(b"native executable fixture")
        self.ids = [0, 7, 42]
        (self.root / "samples").mkdir()
        self.files = {i: self.root / "samples" / f"sample_{j}.endf" for j, i in enumerate(self.ids)}
        for i, path in self.files.items():
            path.write_bytes(f"delivered evaluation {i}".encode())
        self.hashes = tuple(export._digest(p) for p in self.files.values())
        self.runtime = {"tara_version": "test", "tara_commit": "test-revision",
                        "njoy_sha256": export._digest(self.executable), "endf_parserpy_version": "test-parser"}
        records = [{"sample_id": i, "export_index": j, "file": f"samples/sample_{j}.endf",
                    "role": "reference" if j == 0 else "stochastic"} for j, i in enumerate(self.ids)]
        self.manifest = {"reference": records[0], "samples": records[1:], "temperature_k": 293.6,
                         "runtime": {k: self.runtime[k] for k in ("tara_version", "tara_commit", "njoy_sha256")},
                         "ace_validation": {"base_endf_sha256": export._digest(self.base)},
                         "xs_endf_set_sha256": export.endf_set_digest(self.ids, self.hashes),
                         "xs_report": {"base_endf_sha256": export._digest(self.base),
                                       "temperature_k": 293.6, "selected_count": 2,
                                       "engine": "njoy", "unit": "barn", "population": "selected_stochastic_samples",
                                       "nbin": 16, "tolerance": .001, "principal_atom_count": 1,
                                       "runtime": self.runtime.copy()}}
        # Exercise the actual post-open API against a controlled validated-state
        # fixture. The mandatory native test opens a real extracted HDF5.
        self.ensemble = api.Ensemble.__new__(api.Ensemble)
        self.ensemble.path = self.root / "ensemble.h5"
        self.ensemble.path.write_bytes(b"portable fixture")
        self.ensemble._digest = export._digest(self.ensemble.path)
        self.ensemble._thermo = {"source_sample_id": np.array(self.ids, dtype=np.int64)}
        self.save_manifest()
        resolver = SimpleNamespace(resolve_njoy_executable=lambda value: self.executable)
        for mock in (patch.dict(sys.modules, {"processing.backends.njoy_executable": resolver}),
                     patch.object(xs, "_runtime", return_value=self.runtime),
                     patch.object(xs, "calculate_cross_sections", side_effect=self.native_result)):
            mock.start()
            self.addCleanup(mock.stop)
        self.grid = np.array([4.5, .1, .1, 1e-5, 5.], dtype=np.float64)

    def save_manifest(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.ensemble._manifest_sha256 = export._digest(path)

    def native_result(self, files, base, temperature, grid, *, njoy_exec, n_jobs):
        self.assertEqual(list(files.items()), list(self.files.items()))
        self.assertEqual(base, self.base)
        self.assertEqual(njoy_exec, self.executable)
        values = np.stack([grid * (j+1) for j in range(len(self.ids))])
        return xs.CrossSections(tuple(self.ids), grid.copy(), values+1., values, temperature, 5.,
                                1, n_jobs, export._digest(base), self.hashes, self.runtime.copy())

    def calculate(self, grid=None):
        return self.ensemble.cross_sections(grid, base_endf=self.base, njoy_exec=self.executable, n_jobs=2)

    def test_digest_binds_order_ids_and_bytes(self):
        expected = hashlib.sha256(json.dumps(list(zip(self.ids, self.hashes)),
                                               separators=(",", ":")).encode("ascii")).hexdigest()
        self.assertEqual(export.endf_set_digest(self.ids, self.hashes), expected)
        self.assertNotEqual(export.endf_set_digest(self.ids, self.hashes[::-1]), expected)
        self.assertNotEqual(export.endf_set_digest([0, 7, 43], self.hashes), expected)
        with self.assertRaises(ValueError):
            export.endf_set_digest(self.ids, self.hashes[:-1])

    def test_explicit_and_default_grid_use_full_processing(self):
        result = self.calculate(self.grid)
        self.assertEqual(result.source_sample_ids, tuple(self.ids))
        np.testing.assert_array_equal(result.energy_ev, self.grid)
        self.assertEqual(result.processing_emax_ev, 5.)
        np.testing.assert_array_equal(self.calculate().energy_ev, xs.report_energy_grid())
        self.assertEqual(xs.calculate_cross_sections.call_count, 2)
        with self.assertRaises(ValueError):
            self.calculate([5.01])
        self.assertEqual(xs.calculate_cross_sections.call_count, 2)

    def test_njoy_export_remains_exact_with_ncrystal_report(self):
        p = self.manifest["xs_report"]
        p.update(engine="ncrystal", input_kind="reconstructed_ncmat", ncmat_set_sha256="1"*64,
                 njoy_export_runtime=self.runtime.copy(),
                 runtime={"engine": "ncrystal", "tara_version": "test", "tara_commit": "test-revision",
                          "ncrystal_version": "test-NC"})
        for field in ("base_endf_sha256", "nbin", "tolerance"):
            del p[field]
        self.save_manifest()
        result = self.calculate(self.grid)
        self.assertEqual(result.endf_sha256, self.hashes)
        self.assertEqual(result.processing_emax_ev, 5.)
        p["njoy_export_runtime"]["njoy_sha256"] = "wrong"
        self.save_manifest()
        with self.assertRaises(ValueError):
            self.calculate(self.grid)

    def test_csv_pair_roundtrip_and_existing_targets(self):
        result = self.calculate(self.grid)
        outputs = self.ensemble.export_xs(self.root, self.grid, base_endf=self.base,
                                          njoy_exec=self.executable, n_jobs=2)
        self.assertEqual(set(outputs), {"xs_total", "xs_inelastic"})
        for name, matrix in (("xs_total", result.total_barn), ("xs_inelastic", result.inelastic_barn)):
            with outputs[name].open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["energy_ev", "sample_0", "sample_1", "sample_2"])
            actual = np.asarray([[float(value) for value in row] for row in rows[1:]], dtype=np.float64)
            self.assertEqual(actual[:, 0].tobytes(), self.grid.tobytes())
            self.assertEqual(actual[:, 1:].T.tobytes(), matrix.tobytes())
        calls = xs.calculate_cross_sections.call_count
        with self.assertRaises(FileExistsError):
            self.ensemble.export_xs(self.root, self.grid, base_endf=self.base)
        self.assertEqual(xs.calculate_cross_sections.call_count, calls)
        self.assertFalse(list(self.root.glob(".tara-export-*")))

    def test_failed_calculation_and_second_csv_leave_no_outputs(self):
        for failing in ("calculate", "write"):
            with self.subTest(failing=failing):
                if failing == "calculate":
                    ctx = patch.object(xs, "calculate_cross_sections", side_effect=RuntimeError("failure"))
                else:
                    original = export.write_csv
                    def write(path, *args):
                        if path.name == "xs_inelastic.csv":
                            raise RuntimeError("failure")
                        original(path, *args)
                    ctx = patch.object(export, "write_csv", side_effect=write)
                with ctx, self.assertRaisesRegex(RuntimeError, "failure"):
                    self.ensemble.export_xs(self.root, self.grid, base_endf=self.base)
                self.assertFalse(list(self.root.glob("xs_*.csv")))
                self.assertFalse(list(self.root.glob(".tara-export-*")))

    def test_publish_collision_rolls_back_first_output(self):
        target = self.root / "xs_inelastic.csv"
        original = Path.hardlink_to
        def collision(path, source):
            if path == target:
                target.write_bytes(b"other writer")
            return original(path, source)
        with patch.object(Path, "hardlink_to", collision), self.assertRaises(FileExistsError):
            self.ensemble.export_xs(self.root, self.grid, base_endf=self.base)
        self.assertFalse((self.root / "xs_total.csv").exists())
        self.assertEqual(target.read_bytes(), b"other writer")
        self.assertFalse(list(self.root.glob(".tara-export-*")))

    def test_changed_manifest_hdf5_endf_and_base_fail_before_processing(self):
        for path in (self.root / "manifest.json", self.ensemble.path, self.files[7], self.base):
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            try:
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "changed|checksum"):
                    self.calculate(self.grid)
            finally:
                path.write_bytes(original)
        xs.calculate_cross_sections.assert_not_called()

    def test_missing_legacy_and_invalid_mapping_rejected(self):
        old = copy.deepcopy(self.manifest)
        for edit in (lambda m: m.pop("xs_endf_set_sha256"),
                     lambda m: m["samples"][0].update(file="../sample.endf"),
                     lambda m: m["samples"][0].update(export_index=2),
                     lambda m: m["xs_report"].update(temperature_k=300.)):
            self.manifest = copy.deepcopy(old)
            edit(self.manifest)
            self.save_manifest()
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.calculate(self.grid)
        self.manifest = old
        self.save_manifest()
        self.files[7].unlink()
        with self.assertRaisesRegex(ValueError, "Missing or invalid delivered ENDF"):
            self.calculate(self.grid)
        self.ensemble._manifest_sha256 = None
        with self.assertRaisesRegex(ValueError, "original adjacent manifest"):
            self.calculate(self.grid)
        xs.calculate_cross_sections.assert_not_called()

    def test_runtime_and_result_identity_checks(self):
        for key in export._RUNTIME_KEYS:
            with patch.object(xs, "_runtime", return_value={**self.runtime, key: "other"}):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "recorded TARA"):
                    self.calculate(self.grid)
        xs.calculate_cross_sections.assert_not_called()
        from dataclasses import replace
        original = self.native_result(self.files, self.base, 293.6, self.grid, njoy_exec=self.executable, n_jobs=2)
        for result in (replace(original, source_sample_ids=(0, 42, 7)),
                       replace(original, endf_sha256=self.hashes[::-1]),
                       replace(original, processing_emax_ev=1.5),
                       replace(original, energy_ev=np.sort(self.grid))):
            with patch.object(xs, "calculate_cross_sections", return_value=result):
                with self.assertRaisesRegex(ValueError, "calculation identity"):
                    self.calculate(self.grid)

    def test_cli_energy_file_and_explicit_all_contract(self):
        path = self.root / "energies.txt"
        path.write_text("4.5\n0.1\n0.1\n1e-5\n5\n", encoding="utf-8")
        np.testing.assert_array_equal(export.read_energy_file(path), self.grid)
        args = [str(self.ensemble.path), "xs", "--base-endf", str(self.base),
                "--energy-file", str(path), "--njoy-exec", str(self.executable), "--n-jobs", "2"]
        with patch.object(api, "Ensemble", return_value=self.ensemble), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(api.main(args), 0)
        self.assertIn("xs_total:", out.getvalue())
        self.assertIn("xs_inelastic:", out.getvalue())
        path.write_text("0.1 0.2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "one incident energy"):
            export.read_energy_file(path)
        self.assertNotIn("xs", api._FORMATS)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            api.main([str(self.ensemble.path), "all", "--base-endf", str(self.base)])
        self.assertEqual(error.exception.code, 2)

    def test_cli_requires_explicit_base_or_environment(self):
        import os
        args = [str(self.ensemble.path), "xs"]
        with patch.dict(os.environ, {"TARA_SAMPLES_BASE_ENDF": ""}), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                api.main(args)
            self.assertEqual(error.exception.code, 2)
        with (patch.dict(os.environ, {"TARA_SAMPLES_BASE_ENDF": str(self.base)}),
              patch.object(api, "Ensemble", return_value=self.ensemble),
              patch.object(self.ensemble, "export_xs", return_value={}) as call,
              redirect_stdout(io.StringIO())):
            self.assertEqual(api.main(args), 0)
            call.assert_called_once_with(self.root, None, backend="njoy", base_endf=self.base, njoy_exec=None, n_jobs=-1)


if __name__ == "__main__":
    unittest.main()
