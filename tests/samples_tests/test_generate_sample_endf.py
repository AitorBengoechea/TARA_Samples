import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tara_samples.export import generate_sample_endf as cli, pipeline
from .test_portable_ensemble import write_ensemble_fixture
from .test_report_xs import fixture_report_xs


class GenerateSampleEndfTests(unittest.TestCase):
    def test_command_line_uses_statistical_selection(self):
        args = ["generate_sample_endf.py", "graphite", "293.6", "3", "out.zip",
                "--base-endf", "neutron.endf", "--seed", "42"]
        with patch("sys.argv", args), patch.object(cli, "generate_bundle") as generate:
            cli.main()
        self.assertTrue(generate.call_args.kwargs["statistical"])
        self.assertEqual(generate.call_args.kwargs["seed"], 42)

    def test_existing_export_imports_use_shared_implementation(self):
        """The public Python entry point and historical helper imports remain valid."""
        self.assertIs(cli.generate_bundle, pipeline.generate_bundle)
        for name in ("_select_ids", "_reconstruct", "_dataset_path", "_generate_endf",
                     "_sample_batch", "_checked_ace", "_publish_zip", "_bundle_manifest"):
            with self.subTest(name=name):
                self.assertIs(getattr(cli, name), getattr(pipeline, name))

    def test_hosted_export_does_not_import_direct_cli(self):
        """Staged execution depends on the shared implementation, not a CLI."""
        probe = """
import sys
sys.path.insert(0, sys.argv[1])
from tara_samples.export import hosted_endf, pipeline
assert hosted_endf.export is pipeline
assert 'tara_samples.export.generate_sample_endf' not in sys.modules
"""
        root = str(Path(__file__).resolve().parents[2])
        subprocess.run([sys.executable, "-I", "-B", "-c", probe, root], check=True)

    def test_seed_selects_distinct_positive_ids(self):
        selected = pipeline._select_ids(10, 100000, 42)
        self.assertEqual(selected, pipeline._select_ids(10, 100000, 42))
        self.assertEqual(len(set(selected)), 10)
        self.assertTrue(all(1 <= sample_id <= 100000 for sample_id in selected))
        with self.assertRaises(ValueError):
            pipeline._select_ids(11, 10, 42)

    def test_legacy_temperature_and_declared_fixed_vdos(self):
        legacy = {"state": "solid", "temperature_k": 293.6}
        pipeline._validate_temperature(legacy, 293.6)
        with self.assertRaisesRegex(ValueError, "recorded temperature"):
            pipeline._validate_temperature(legacy, 400.0)
        pipeline._validate_temperature({"state": "solid", "temperature_model": "fixed_vdos"}, 400.0)
        with self.assertRaises(ValueError):
            pipeline._validate_temperature(legacy, float("nan"))

    def test_ncrystal_archive_preserves_native_reference_and_writer_provenance(self):
        metadata = {"nuclear_data_library": "fixture", "n_samples": 100, "state": "solid"}
        data = SimpleNamespace(get_node=lambda path: object())

        started, release = Event(), Event()
        scenario = "success"

        def fake_ace(_path, _base, _temperature, _njoy, _work):
            """Require the auxiliary task to overlap later sample export."""
            started.set()
            if not release.wait(5):
                raise RuntimeError("No overlapping sample was generated")
            if scenario == "ace_failure":
                raise RuntimeError("ACE failed")
            return "ace"

        def fake_export(_parameters, _reference, _spectra, ids, temp, work, writer, _mode, *, on_sample=None):
            files, records = {}, {}
            for sample_id in [0, *ids]:
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                files[sample_id] = (path, temp)
                records[sample_id] = {"sample_id": sample_id, "encoded_temperature_k": temp,
                    "backend": "ncrystal", "role": "reference" if sample_id == 0 else "stochastic",
                    "writer": "native" if sample_id == 0 else writer, "sha256": pipeline._sha256(path)}
                if sample_id == ids[0]:
                    self.assertIsNotNone(on_sample)
                    on_sample(sample_id, path)
                    self.assertTrue(started.wait(5))
                elif sample_id == ids[1]:
                    self.assertFalse(release.is_set())
                    release.set()
                    if scenario == "sample_failure":
                        raise ValueError("Later sample failed")
                    if scenario == "mutated_receipt":
                        on_sample.__self__.future.result(timeout=5)
                        files[ids[0]][0].write_bytes(b"changed")
                    on_sample(sample_id, path)
            ref = files.pop(0)[0], records.pop(0)
            return files, ref, records, {"sample_writer": writer}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "fixture.h5"
            dataset.touch()
            base = root / "base.endf"
            base.touch()
            output = root / "samples.zip"
            tables = SimpleNamespace(open_file=lambda *a, **k: nullcontext(data))
            with (patch.dict("sys.modules", {"tables": tables}),
                  patch.object(pipeline, "_dataset_path", return_value=dataset),
                  patch.object(pipeline, "_dataset_metadata", return_value=(metadata, "fixture")),
                  patch.object(pipeline, "_read_json", return_value={"liquid": False, "fractions": {"C": 1.0}, "atom_label": "C"}),
                  patch.object(pipeline, "_read_reference"),
                  patch.object(pipeline, "_reconstruct"),
                  patch.object(pipeline.ncrystal_mf7, "export_samples", side_effect=fake_export),
                  patch.object(pipeline, "_runtime_provenance", return_value={}),
                  patch.object(pipeline.portable_ensemble, "write_ensemble", side_effect=write_ensemble_fixture),
                  patch.object(pipeline.report_xs, "calculate", side_effect=fixture_report_xs),
                  patch.object(pipeline, "_can_overlap_ncrystal_ace", return_value=True),
                  patch.object(pipeline, "_validate_ace", side_effect=fake_ace) as validate):
                pipeline.generate_bundle("graphite", 293.6, 2, output, seed=42, base_endf=base,
                    njoy_exec="fake", backend="ncrystal", sample_writer="one_pass", n_jobs=1)
                validate.assert_called_once()
                for scenario, error in (("ace_failure", "ACE failed"),
                                        ("sample_failure", "Later sample failed"),
                                        ("mutated_receipt", "receipt does not match")):
                    with self.subTest(scenario=scenario):
                        started.clear()
                        release.clear()
                        bad_output = root / f"{scenario}.zip"
                        with self.assertRaisesRegex((ValueError, RuntimeError), error):
                            pipeline.generate_bundle("graphite", 293.6, 2, bad_output, seed=42, base_endf=base,
                                njoy_exec="fake", backend="ncrystal", sample_writer="one_pass", n_jobs=1)
                        self.assertFalse(bad_output.exists())
                self.assertEqual(validate.call_count, 4)
            with ZipFile(output) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(archive.namelist(), ["report.html", "manifest.json", "ensemble.h5", "export_ensemble", "samples/sample_0.endf", "samples/sample_1.endf", "samples/sample_2.endf"])
                self.assertEqual(manifest["reference"]["writer"], "native")
                self.assertEqual(manifest["reference"]["role"], "reference")
                for index, record in enumerate([manifest["reference"], *manifest["samples"]]):
                    self.assertEqual(record["export_index"], index)
                    self.assertEqual(record["file"], f"samples/sample_{index}.endf")
                    self.assertEqual(archive.read(record["file"]), f"fixture-{record['sample_id']}".encode())
                self.assertTrue(all(record["writer"] == "one_pass" for record in manifest["samples"]))
                self.assertTrue(manifest["ncrystal"]["complete"])
                self.assertEqual(manifest["engine_roles"],
                                 {"endf_generation": "ncrystal", "ace_validation": "njoy"})

    def test_early_ace_respects_cpu_allocation_and_request(self):
        """Keep native, singleton and single-CPU requests sequential."""
        for cpus in (1, 2, 8):
            with self.subTest(cpus=cpus), patch.dict(sys.modules, {
                "parallel_execution": SimpleNamespace(get_n_cores=lambda reserve_cores: cpus)
            }):
                self.assertFalse(pipeline._can_overlap_ncrystal_ace("native", 10))
                self.assertFalse(pipeline._can_overlap_ncrystal_ace("one_pass", 1))
                self.assertEqual(pipeline._can_overlap_ncrystal_ace("one_pass", 10), cpus >= 2)

    def test_njoy_validation_reuses_actual_encoded_temperature(self):
        """Reuse the validated tuple and never read the temperature a second time."""
        from unittest.mock import Mock

        validator = Mock()
        validator.validate_sab_tape.return_value = True
        validator.validate_tsl_temperature.return_value = (293.601,)
        second_read = Mock(side_effect=AssertionError("redundant read"))
        with patch.dict(sys.modules, {
            "processing.validators.tsl_temperature": SimpleNamespace(read_tsl_temperatures=second_read)
        }):
            self.assertEqual(pipeline._validate_endf_file(validator, 7, Path("sample.endf"), 293.6), 293.601)
        validator.validate_sab_tape.assert_called_once_with("sample.endf")
        validator.validate_tsl_temperature.assert_called_once_with("sample.endf", 293.6, sample_id="7")
        second_read.assert_not_called()

    def test_njoy_validation_preserves_rejection_and_singleton_contract(self):
        """Preserve full-tape failure, temperature mismatches and tuple cardinality."""
        from unittest.mock import Mock

        validator = Mock()
        validator.validate_sab_tape.return_value = False
        with self.assertRaisesRegex(ValueError, "MF 7 / MT 4"):
            pipeline._validate_endf_file(validator, 7, Path("sample.endf"), 293.6)
        validator.validate_tsl_temperature.assert_not_called()
        validator.validate_sab_tape.return_value = True
        validator.validate_tsl_temperature.side_effect = ValueError("temperature mismatch")
        with self.assertRaisesRegex(ValueError, "temperature mismatch"):
            pipeline._validate_endf_file(validator, 7, Path("sample.endf"), 293.6)
        validator.validate_tsl_temperature.side_effect = None
        for temperatures in ((), (293.6, 600.0)):
            with self.subTest(temperatures=temperatures):
                validator.validate_tsl_temperature.return_value = temperatures
                with self.assertRaises(ValueError):
                    pipeline._validate_endf_file(validator, 7, Path("sample.endf"), 293.6)

    def test_ace_spot_check_gates_zip_publication(self):
        metadata = {
            "material": "graphite", "state": "solid", "temperature_k": 293.6,
            "n_samples": 100000, "nuclear_data_library": "JEFF-4.0",
        }
        attrs = SimpleNamespace(schema_version=6, dataset_id="fixture", metadata_json=json.dumps(metadata))
        data = SimpleNamespace(root=SimpleNamespace(_v_attrs=attrs))

        class FakeDataset:
            root = data.root

            def __contains__(self, path):
                return path == "/reconstruction/njoy/parameters_json"

        tables = SimpleNamespace(open_file=lambda *args, **kwargs: nullcontext(FakeDataset()))

        def fake_endf(_data, _metadata, sample_ids, temperature, _njoy, work, *, n_jobs=1):
            results = {}
            for sample_id in sample_ids:
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"test tape {sample_id}".encode())
                results[sample_id] = (path, temperature)
            return results

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.h5"
            source.write_bytes(b"test dataset")
            base = root / "neutron.endf"
            base.write_bytes(b"test base evaluation")
            output = root / "samples.zip"
            with (
                patch.dict("sys.modules", {"tables": tables}),
                patch.object(pipeline, "_dataset_path", return_value=source),
                patch.object(pipeline, "_generate_endf", side_effect=fake_endf),
                patch.object(pipeline, "_runtime_provenance", return_value={}),
                patch.object(pipeline.portable_ensemble, "write_ensemble", side_effect=write_ensemble_fixture) as portable_writer,
                patch.object(pipeline.report_xs, "calculate", side_effect=fixture_report_xs),
                patch.object(pipeline, "_validate_ace") as validate,
            ):
                request = ("graphite", 293.6, 10, output)
                options = {"seed": 42, "base_endf": base, "njoy_exec": "njoy", "n_jobs": 1}
                validate.side_effect = RuntimeError("ACE conversion failed")
                with self.assertRaisesRegex(RuntimeError, "ACE conversion failed"):
                    pipeline.generate_bundle(*request, **options)
                self.assertFalse(output.exists())

                def change_input(path, base_endf, *_):
                    """Replace the base during the serial ACE call."""
                    base_endf.write_bytes(b"changed evaluation")
                    return "ace-digest"

                validate.side_effect = change_input
                with self.assertRaisesRegex(ValueError, "ACE inputs changed"):
                    pipeline.generate_bundle(*request, **options)
                self.assertFalse(output.exists())
                base.write_bytes(b"test base evaluation")

                snapshots = []

                def change_after_ace(_):
                    """Change the base only at the final gate, after conversion."""
                    snapshots.append(None)
                    if len(snapshots) == 2:
                        base.write_bytes(b"changed after ACE")
                    return {}

                validate.side_effect = None
                validate.return_value = "ace-digest"
                with patch.object(pipeline, "_runtime_provenance", side_effect=change_after_ace):
                    with self.assertRaisesRegex(ValueError, "ACE receipt does not match"):
                        pipeline.generate_bundle(*request, **options)
                self.assertFalse(output.exists())
                base.write_bytes(b"test base evaluation")

                with patch.object(pipeline, "_runtime_provenance", side_effect=[{}, {"njoy_sha256": "changed"}]):
                    with self.assertRaisesRegex(ValueError, "runtimes changed"):
                        pipeline.generate_bundle(*request, **options)
                self.assertFalse(output.exists())
                portable_writer.assert_not_called()
                validate.reset_mock(side_effect=True)
                validate.return_value = "ace-digest"
                pipeline.generate_bundle(*request, **options)
                validate.assert_called_once()
                portable_writer.assert_called_once()

            with ZipFile(output) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                sample_ids = [entry["sample_id"] for entry in manifest["samples"]]
                self.assertEqual(sample_ids, pipeline._select_ids(10, 100000, 42))
                self.assertEqual(archive.namelist(), ["report.html", "manifest.json", "ensemble.h5", "export_ensemble"] + [f"samples/sample_{i}.endf" for i in range(11)])
                reference = manifest["reference"]
                self.assertEqual(reference, {"sample_id": 0, "export_index": 0, "file": "samples/sample_0.endf",
                                             "backend": "njoy", "writer": "native", "role": "reference",
                                             "encoded_temperature_k": 293.6})
                for index, item in enumerate([reference, *manifest["samples"]]):
                    self.assertEqual(item["export_index"], index)
                    self.assertEqual(item["file"], f"samples/sample_{index}.endf")
                    self.assertEqual(archive.read(item["file"]), f"test tape {item['sample_id']}".encode())
                self.assertEqual(manifest["engine_roles"],
                                 {"endf_generation": "njoy", "ace_validation": "njoy"})
                self.assertEqual(manifest["ace_validation"]["export_index"], 1)
                self.assertEqual(manifest["ace_validation"]["sample_id"], sample_ids[0])
                self.assertEqual(manifest["ace_validation"]["ace_sha256"], "ace-digest")
                self.assertEqual(validate.call_args.args[0].name, f"sample_{sample_ids[0]:06d}.endf")
