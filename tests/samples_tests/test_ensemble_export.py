"""Portable ensemble API, CLI and indexed exports, including native qualification."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tara_samples import Ensemble, dataset
from tara_samples import ensemble as api
from tara_samples.export import pipeline, portable_ensemble as portable
from . import test_portable_ensemble as fixtures
from . import compare_endf_bundles


SCRIPT = Path(pipeline.__file__).with_name("export_ensemble")
ROOT = Path(pipeline.__file__).resolve().parents[2]


def _csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


class WrapperTests(unittest.TestCase):
    def test_help_requires_no_python(self):
        run = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True,
                             env={**os.environ, "TARA_SAMPLES_PYTHON": "/nonexistent/python"})
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Python 3.13+", run.stdout)
        self.assertIn("TARA_SAMPLES_ROOT", run.stdout)
        self.assertIn("thermodynamics.csv", run.stdout)

    def test_old_python_or_missing_interpreter_fails_without_installing(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "old-python"
            python.write_text('#!/bin/sh\nexit 1\n')
            python.chmod(0o755)
            for executable in (python, Path(directory) / "missing"):
                run = subprocess.run(["bash", str(SCRIPT), "all"], capture_output=True, text=True,
                                     env={**os.environ, "TARA_SAMPLES_PYTHON": str(executable)})
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("Python 3.13 or newer is required", run.stderr)

    def test_stdlib_only_help(self):
        subprocess.run([sys.executable, "-S", "-m", "tara_samples.ensemble", "--help"],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


@unittest.skipUnless(all(find_spec(name) for name in ("numpy", "tables", "scipy")),
                     "Portable data tests require scientific array libraries")
class EnsembleExportTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        fixture = fixtures.PortableEnsembleTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.root, self.path = fixture.root, fixture.target
        self.descriptor = fixture.write()
        self.manifest = {**fixture.manifest, "ensemble": self.descriptor}
        self.manifest_path = self.path.with_name("manifest.json")
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.spectra = [SimpleNamespace(energy_grid=np.array([0., .1, .2, .3][:length]),
                          density_values=np.arange(length, dtype=float) / (i + 1))
                        for i, length in enumerate((3, 4, 3, 2, 4))]
        # The API must not reopen the original source or catalogue.
        fixture.source.unlink()
        mock = patch.object(dataset, "_dataset_path", side_effect=AssertionError("Source dataset used"))
        mock.start()
        self.addCleanup(mock.stop)

    def _mock_replay(self):
        return (patch.object(api, "_require_runtime"),
                patch.object(dataset, "_read_reference", return_value=self.spectra[0]),
                patch.object(dataset, "_reconstruct", side_effect=lambda data, metadata, ids, **kwargs:
                             iter((i, self.spectra[i]) for i in ids)))

    def test_stored_values_and_mapping_are_read_without_tara(self):
        import numpy as np
        import tables

        with patch.object(api, "_require_runtime", side_effect=AssertionError("TARA must not be required")):
            e = Ensemble(self.path)
            self.assertTrue(e.info()["manifest_verified"])
            self.assertEqual(e.info()["available_formats"], ["vdos", "thermodynamics", "leapr", "ncmat"])
            self.assertTrue(e.info()["has_selected_vdos"])
            vdos = e.vdos_statistics()
            self.assertEqual(vdos["selected_count"], len(self.fixture.ids))
            for key in ("energy_ev", "mean_per_ev", "std_per_ev", "min_per_ev", "max_per_ev"):
                np.testing.assert_array_equal(vdos[key], self.fixture.characterization["spectra"][key])
            vdos["mean_per_ev"][:] = -1
            np.testing.assert_array_equal(e.vdos_statistics()["mean_per_ev"], self.fixture.characterization["spectra"]["mean_per_ev"])
            t = e.thermodynamics()
            self.assertEqual(t["source_sample_id"].tolist(), [0, *self.fixture.ids])
            np.testing.assert_array_equal(t["native_values"], self.fixture.values)
            with tables.open_file(self.path) as data:
                np.testing.assert_array_equal(t["physical_values"], data.root.thermodynamics.physical_values[:])
            rows = _csv(e.export_thermodynamics(self.root / "thermodynamics.csv"))
            self.assertEqual(rows[0][:3], ["export_index", "source_sample_id", "temperature_k"])
            self.assertEqual([int(row[0]) for row in rows[1:]], list(range(5)))
            self.assertEqual([int(row[1]) for row in rows[1:]], [0, *self.fixture.ids])
            np.testing.assert_array_equal([[float(v) for v in row[3:]] for row in rows[1:]], t["physical_values"])
            t["native_values"][:] = -1
            np.testing.assert_array_equal(e.thermodynamics()["native_values"], self.fixture.values)
            with self.assertRaises(FileExistsError):
                e.export_thermodynamics(self.root / "thermodynamics.csv")

    def test_exact_vdos_matrix_and_individual_api(self):
        import numpy as np

        e = Ensemble(self.path)
        runtime, reference, replay = self._mock_replay()
        with runtime, reference, replay:
            for i, spectrum in enumerate(self.spectra):
                x, y = e.vdos(i)
                np.testing.assert_array_equal(x, spectrum.energy_grid)
                np.testing.assert_array_equal(y, spectrum.density_values)
            for index in (-1, 5, True, 1.5):
                with self.assertRaises(ValueError):
                    e.vdos(index)
            rows = _csv(e.export_vdos(self.root / "vdos.csv"))
        self.assertEqual(rows[0], ["energy_ev", *(f"sample_{i}" for i in range(5))])
        np.testing.assert_array_equal([float(row[0]) for row in rows[1:]], self.spectra[1].energy_grid)
        for i, spectrum in enumerate(self.spectra):
            column = [row[i+1] for row in rows[1:]]
            np.testing.assert_array_equal([float(v) for v in column[:len(spectrum.energy_grid)]], spectrum.density_values)
            self.assertEqual(column[len(spectrum.energy_grid):], [""] * (4-len(spectrum.energy_grid)))

    def test_changed_grid_fails_without_output(self):
        self.spectra[2].energy_grid[1] += 1e-8
        e = Ensemble(self.path)
        runtime, reference, replay = self._mock_replay()
        with runtime, reference, replay, self.assertRaisesRegex(ValueError, "identical shared energy grid"):
            e.export_vdos(self.root / "vdos.csv")
        self.assertFalse((self.root / "vdos.csv").exists())
        self.assertFalse(list(self.root.glob(".tara-export-*")))

    def test_deck_and_ncmat_paths_preserve_indices(self):
        from tara_samples.export import ncrystal_mf7

        e = Ensemble(self.path)
        runtime, reference, replay = self._mock_replay()
        def decks(data, metadata, indices, temperature, work):
            self.assertEqual(indices, [1, 2, 3, 4, 0])
            self.assertEqual(temperature, 293.6)
            return iter((i, f"LEAPR {i}\nstop\n", work / "unused.endf") for i in indices)
        def ncmat(spectrum, parameters, section, target):
            index = next(i for i, spec in enumerate(self.spectra) if spec is spectrum)
            target.write_text(f"NCMAT {index}\n")
        with (runtime, reference, replay,
              patch.object(pipeline, "_leapr_calls", side_effect=decks),
              patch.object(ncrystal_mf7, "_template", return_value=object()),
              patch.object(ncrystal_mf7, "_prepare_ncmat", side_effect=ncmat),
              patch.object(pipeline, "_write_leapr", side_effect=AssertionError("NJOY execution")),
              patch.object(ncrystal_mf7, "export_samples", side_effect=AssertionError("ENDF execution"))):
            outputs = e.export_all(self.root)
        self.assertEqual(set(outputs), {"vdos", "thermodynamics", "leapr", "ncmat"})
        for i in range(5):
            self.assertEqual((self.root / "leapr" / f"sample_{i}.leapr").read_text(), f"LEAPR {i}\nstop\n")
            self.assertEqual((self.root / "ncmat" / f"sample_{i}.ncmat").read_text(), f"NCMAT {i}\n")
        self.assertFalse(list(self.root.glob(".tara-export-*")))

    def test_absent_backend_and_native_only_thermodynamics(self):
        import tables

        for absent, backend, remaining in (("leapr", "njoy", "ncmat"), ("ncmat", "ncrystal", "leapr")):
            with self.subTest(absent=absent), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "ensemble.h5"
                shutil.copyfile(self.path, path)
                with tables.open_file(path, "a") as data:
                    data.remove_node(f"/reconstruction/{backend}", recursive=True)
                    group = data.root.provenance
                    data.remove_node(group, "reconstruction_formats_json")
                    portable._json_array(data, group, "reconstruction_formats_json", [remaining])
                    thermo = data.root.thermodynamics
                    thermo._v_attrs.physical_units_available = False
                    data.remove_node(thermo, "physical_values")
                    data.remove_node(thermo, "units_json")
                e = Ensemble(path)
                self.assertEqual(e.info()["available_formats"], ["vdos", "thermodynamics", remaining])
                self.assertIsNone(e.thermodynamics()["physical_values"])
                with self.assertRaisesRegex(ValueError, "Unavailable reconstruction format"):
                    getattr(e, "export_" + absent)(root / absent)
                runtime, reference, replay = self._mock_replay()
                def mock_format(data, path):
                    path.mkdir()
                    (path / "fixture").touch()
                with runtime, reference, replay, patch.object(e, "_write_" + remaining, side_effect=mock_format):
                    outputs = e.export_all(root)
                self.assertEqual(set(outputs), {"vdos", "thermodynamics", remaining})
                self.assertFalse((root / absent).exists())
                self.assertTrue(all("native TARA" in col for col in _csv(root / "thermodynamics.csv")[0][3:]))

    def test_all_failure_leaves_no_outputs_and_existing_targets_untouched(self):
        e = Ensemble(self.path)
        runtime, reference, replay = self._mock_replay()
        with (runtime, reference, replay, patch.object(e, "_write_leapr", side_effect=RuntimeError("writer failed")),
              self.assertRaisesRegex(RuntimeError, "writer failed")):
            e.export_all(self.root)
        for name in api._FORMATS.values():
            self.assertFalse((self.root / name).exists())
        self.assertFalse(list(self.root.glob(".tara-export-*")))
        (self.root / "leapr").mkdir()
        with patch.object(api, "_require_runtime") as runtime, self.assertRaises(FileExistsError):
            e.export_all(self.root)
        runtime.assert_not_called()
        self.assertEqual(list((self.root / "leapr").iterdir()), [])

    def test_manifest_and_dataset_tampering_are_rejected(self):
        e = Ensemble(self.path)
        saved = json.loads(self.manifest_path.read_text())
        saved["samples"][0]["sample_id"] = 1
        self.manifest_path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            Ensemble(self.path)
        self.manifest_path.unlink()
        self.assertFalse(Ensemble(self.path).info()["manifest_verified"])
        with self.path.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "changed after opening"):
            e.thermodynamics()

    def test_archive_runtime_projection_and_tara_identity(self):
        # Portable schema 1 records only TARA runtime identity. Real archive
        # manifests additionally record the ENDF and ACE engine identities.
        original = json.loads(self.manifest_path.read_text())
        for extra in ({"njoy_sha256": "a" * 64, "njoy_release": "2016.78"},
                      {"njoy_sha256": "a" * 64, "ncrystal_version": "4.2.10"}):
            with self.subTest(extra=extra):
                expanded = json.loads(json.dumps(original))
                expanded["runtime"].update(extra)
                self.manifest_path.write_text(json.dumps(expanded))
                info = Ensemble(self.path).info()
                self.assertTrue(info["manifest_verified"])
                self.assertEqual(info["runtime"], original["runtime"])
                for key in ("tara_version", "tara_commit"):
                    for missing in (False, True):
                        changed = json.loads(json.dumps(expanded))
                        if missing:
                            changed["runtime"].pop(key)
                        else:
                            changed["runtime"][key] = "different"
                        self.manifest_path.write_text(json.dumps(changed))
                        with self.assertRaisesRegex(ValueError, "provenance differs"):
                            Ensemble(self.path)
                changed = json.loads(json.dumps(expanded))
                changed["selection"] = {"policy": "different"}
                self.manifest_path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "provenance differs"):
                    Ensemble(self.path)
        self.manifest_path.write_text(json.dumps(original))

    def test_runtime_requires_recorded_version_and_revision(self):
        def dist(version, revision):
            return SimpleNamespace(version=version, read_text=lambda name: json.dumps({"vcs_info": {"commit_id": revision}}))
        runtime = {"tara_version": "1.1.10", "tara_commit": "abc"}
        for version, revision, valid in (("1.1.10", "abc", True), ("1.1.15", "abc", False),
                                         ("1.1.10", "other", False)):
            with patch.object(api, "distribution", return_value=dist(version, revision)):
                if valid:
                    api._require_runtime(runtime)
                else:
                    with self.assertRaises(ValueError):
                        api._require_runtime(runtime)

    @unittest.skipUnless(sys.version_info >= (3, 13), "CLI requires Python 3.13+")
    def test_extracted_script_from_different_working_directory(self):
        script = self.root / "export_ensemble"
        shutil.copyfile(SCRIPT, script)
        env = {**os.environ, "TARA_SAMPLES_ROOT": str(ROOT), "TARA_SAMPLES_PYTHON": sys.executable}
        with tempfile.TemporaryDirectory() as directory:
            for command in ("info", "thermodynamics"):
                run = subprocess.run(["bash", str(script), command], cwd=directory,
                                     env=env, text=True, capture_output=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                if command == "info":
                    self.assertTrue(json.loads(run.stdout)["manifest_verified"])
            self.assertFalse((Path(directory) / "thermodynamics.csv").exists())
            self.assertTrue((self.root / "thermodynamics.csv").exists())


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_NATIVE_EXPORT") == "1", "Native export qualification is opt-in")
class NativeEnsembleExportTests(unittest.TestCase):
    def test_native_export_32_selected_spectra_and_serializers(self):
        """Check actual export bytes, support, values and script using the pinned runtime."""
        import numpy as np
        import tables
        from tara_samples.export import ncrystal_mf7

        runtime = fixtures.NativePortableEnsembleTests()._runtime()
        source = dataset._dataset_path("graphite")
        with tables.open_file(source, "r") as data:
            count = json.loads(data.root._v_attrs.metadata_json)["n_samples"]
        self.assertGreaterEqual(count, 32)
        ids = pipeline._select_ids(32, count, 42)
        manifest = fixtures._manifest(source, ids, runtime["tara_version"])
        manifest["runtime"] = runtime
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "ensemble.h5"
            descriptor = portable.write_ensemble(source, path, manifest)
            manifest["ensemble"] = descriptor
            (root / "manifest.json").write_text(json.dumps(manifest))
            e = Ensemble(path)
            shutil.copyfile(SCRIPT, root / "export_ensemble")
            env = {**os.environ, "TARA_SAMPLES_ROOT": str(ROOT), "TARA_SAMPLES_PYTHON": sys.executable}
            # Run the actual downloadable wrapper (no NJOY path, no original catalogue).
            subprocess.run(["bash", str(root / "export_ensemble"), "all"], cwd=root, env=env, check=True)
            rows = _csv(root / "vdos.csv")
            self.assertEqual(rows[0], ["energy_ev", *(f"sample_{i}" for i in range(33))])
            grid = np.array([float(row[0]) for row in rows[1:]])
            with tables.open_file(source, "r") as data:
                metadata = json.loads(data.root._v_attrs.metadata_json)
                reference = dataset._read_reference(data, metadata)
                params = dataset._read_json(data.root.reconstruction.ncrystal.parameters_json)
                section = ncrystal_mf7._template(params)
                spectra = iter([(0, reference)])
                from itertools import chain
                for index, (original, spectrum) in enumerate(chain(spectra, dataset._reconstruct(data, metadata, ids, reference=reference))):
                    self.assertEqual(original, [0, *ids][index])
                    length = len(spectrum.energy_grid)
                    np.testing.assert_array_equal(grid[:length], spectrum.energy_grid)
                    column = [row[index + 1] for row in rows[1:]]
                    np.testing.assert_array_equal([float(v) for v in column[:length]], spectrum.density_values)
                    self.assertEqual(column[length:], [""] * (len(grid) - length))
                    control = root / "control.ncmat"
                    ncrystal_mf7._prepare_ncmat(spectrum, params, section, control)
                    self.assertEqual(control.read_bytes(), (root / "ncmat" / f"sample_{index}.ncmat").read_bytes())
                for original, deck, _ in pipeline._leapr_calls(data, metadata, [*ids, 0], 293.6, root):
                    index = [0, *ids].index(original)
                    self.assertEqual(deck.encode(), (root / "leapr" / f"sample_{index}.leapr").read_bytes())
            thermo = e.thermodynamics()
            np.testing.assert_array_equal([[float(v) for v in row[3:]] for row in _csv(root / "thermodynamics.csv")[1:]], thermo["physical_values"])
            self.assertEqual(len(list((root / "leapr").glob("*.leapr"))), 33)
            self.assertEqual(len(list((root / "ncmat").glob("*.ncmat"))), 33)
            self.assertFalse(list(root.glob(".tara-export-*")))
