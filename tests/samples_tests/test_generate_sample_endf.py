import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tara_samples.export import generate_sample_endf as cli, pipeline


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
                path.write_bytes(b"test tape")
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

                def change_after_ace(_):
                    """Change the base at the final gate, after conversion succeeded."""
                    base.write_bytes(b"changed after ACE")
                    return {}

                validate.side_effect = None
                validate.return_value = "ace-digest"
                with patch.object(pipeline, "_runtime_provenance", side_effect=change_after_ace):
                    with self.assertRaisesRegex(ValueError, "ACE receipt does not match"):
                        pipeline.generate_bundle(*request, **options)
                self.assertFalse(output.exists())
                base.write_bytes(b"test base evaluation")

                validate.reset_mock(side_effect=True)
                validate.return_value = "ace-digest"
                pipeline.generate_bundle(*request, **options)
                validate.assert_called_once()

            with ZipFile(output) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                sample_ids = [entry["sample_id"] for entry in manifest["samples"]]
                self.assertEqual(sample_ids, pipeline._select_ids(10, 100000, 42))
                self.assertEqual(len(archive.namelist()), 11)
                self.assertEqual(manifest["ace_validation"]["sample_id"], sample_ids[0])
                self.assertEqual(manifest["ace_validation"]["ace_sha256"], "ace-digest")
                self.assertEqual(validate.call_args.args[0].name, manifest["samples"][0]["file"])
