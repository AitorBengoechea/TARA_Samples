"""Exercise the staged workflow without requiring the native scientific runtime."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from scripts import generate_sample_endf as export
from scripts import hosted_endf as hosted


class HostedEndfTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "graphite.h5"
        self.dataset.write_bytes(b"dataset fixture")
        self.base = self.root / "base.endf"
        self.base.write_bytes(b"base evaluation")
        self.metadata = {"material": "graphite", "state": "solid", "temperature_model": "fixed_vdos",
                         "n_samples": 100, "nuclear_data_library": "JEFF-4.0",
                         "sources": {".leapr": "reference"}}
        attrs = SimpleNamespace(schema_version=6, dataset_id="fixture", metadata_json=json.dumps(self.metadata))

        class FakeDataset:
            root = SimpleNamespace(_v_attrs=attrs)

            def __contains__(self, path):
                return path == "/reconstruction/njoy/parameters_json"

        self.runtime = {"tara_version": "test", "tara_commit": "commit", "njoy_sha256": "digest"}
        modules = {"tables": SimpleNamespace(open_file=lambda *a, **k: nullcontext(FakeDataset())),
                   "processing.validators.endf_validator": SimpleNamespace(EndfValidator=lambda: object())}
        for mock in (patch.dict("sys.modules", modules),
                     patch.object(export, "_dataset_path", return_value=self.dataset),
                     patch.object(export, "_runtime_provenance", return_value=self.runtime)):
            mock.start()
            self.addCleanup(mock.stop)
        self.plan = hosted.select("graphite", 293.6, 4, 42)
        self.work = self.root / "generated"

    def generate_fixture(self):
        def raw(_data, _metadata, ids, _temperature, _njoy, work):
            # Completion order need not match ID order.
            for sample_id in reversed(ids):
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                yield sample_id, path

        with patch.object(export, "_generate_raw_endf", side_effect=raw), redirect_stdout(io.StringIO()) as log:
            hosted.generate(self.plan, self.work)
        return log.getvalue()

    def receipt(self):
        with (patch.object(export, "_validate_endf_file", return_value=293.6) as per_file,
              patch.object(export, "_validate_ace", return_value="ace-digest") as ace,
              redirect_stdout(io.StringIO()) as log):
            receipt = hosted.validate(self.plan, self.work, self.base)
        self.assertEqual(per_file.call_count, 4)
        ace.assert_called_once()
        self.assertEqual(ace.call_args.args[0].name, f"sample_{self.plan['sample_ids'][0]:06d}.endf")
        return receipt, log.getvalue()

    def test_staged_pipeline_matches_local_manifest_and_bytes(self):
        self.assertEqual(self.plan["sample_ids"], export._select_ids(4, 100, 42))
        generation_log = self.generate_fixture()
        receipt, validation_log = self.receipt()
        for log in (generation_log, validation_log):
            self.assertEqual([int(line.rsplit(' ', 1)[-1][:-1]) for line in log.splitlines()
                              if line.endswith('%')], [0, 25, 50, 75, 100])
        self.assertIn("Final NJOY ACE conversion: passed", validation_log)
        # Simulate artifact transfer to a separate runner.
        transferred = self.root / "downloaded"
        shutil.copytree(self.work, transferred)
        output = self.root / "hosted.zip"
        hosted.publish(self.plan, transferred, receipt, output)
        local = self.root / "local.zip"

        def local_endf(_data, _metadata, ids, temperature, _njoy, work):
            result = {}
            for sample_id in ids:
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                result[sample_id] = (path, temperature)
            return result

        with (patch.object(export, "_generate_endf", side_effect=local_endf),
              patch.object(export, "_validate_ace", return_value="ace-digest")):
            export.generate_bundle("graphite", 293.6, 4, local, seed=42,
                                   base_endf=self.base, njoy_exec="njoy")
        with ZipFile(output) as actual, ZipFile(local) as expected:
            self.assertEqual(actual.namelist(), expected.namelist())
            for name in expected.namelist():
                self.assertEqual(actual.read(name), expected.read(name))

    def test_changed_dataset_rejected_before_generation(self):
        self.dataset.write_bytes(b"different dataset")
        with patch.object(export, "_generate_raw_endf") as generate:
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                hosted.generate(self.plan, self.work)
            generate.assert_not_called()

    def test_changed_plan_rejected(self):
        self.generate_fixture()
        changed = dict(self.plan, temperature_k=600.0)
        with self.assertRaisesRegex(ValueError, "selection plan"):
            hosted.validate(changed, self.work, self.base)

    def test_failed_file_validation_never_reaches_ace(self):
        self.generate_fixture()
        with (patch.object(export, "_validate_endf_file", side_effect=ValueError("invalid ENDF")),
              patch.object(export, "_validate_ace") as ace, redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError, "invalid ENDF"):
                hosted.validate(self.plan, self.work, self.base)
            ace.assert_not_called()

    def test_ace_failure_never_returns_receipt(self):
        self.generate_fixture()
        with (patch.object(export, "_validate_endf_file", return_value=293.6),
              patch.object(export, "_validate_ace", side_effect=RuntimeError("ACE failed")),
              redirect_stdout(io.StringIO()) as log):
            with self.assertRaisesRegex(RuntimeError, "ACE failed"):
                hosted.validate(self.plan, self.work, self.base)
        self.assertNotIn("ACE conversion: passed", log.getvalue())

    def test_runtime_mismatch_rejected(self):
        self.generate_fixture()
        with patch.object(export, "_runtime_provenance", return_value={"tara_version": "different"}):
            with self.assertRaisesRegex(ValueError, "runtimes differ"):
                hosted.validate(self.plan, self.work, self.base)

    def test_changed_bytes_after_validation_prevent_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        path = next(self.work.glob("*.endf"))
        path.write_bytes(b"tampered")
        output = self.root / "not-published.zip"
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            hosted.publish(self.plan, self.work, receipt, output)
        self.assertFalse(output.exists())

    def test_changed_generation_record_prevents_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        record = self.work / "generation.json"
        record.write_text(record.read_text() + "\n")
        output = self.root / "not-published.zip"
        with self.assertRaisesRegex(ValueError, "receipt does not match"):
            hosted.publish(self.plan, self.work, receipt, output)
        self.assertFalse(output.exists())

    def test_missing_file_rejected(self):
        self.generate_fixture()
        next(self.work.glob("*.endf")).unlink()
        with self.assertRaisesRegex(ValueError, "missing generated ENDF"):
            hosted.validate(self.plan, self.work, self.base)

    def test_job_output_round_trip(self):
        output = self.root / "github-output"
        with patch.dict("os.environ", {"GITHUB_OUTPUT": str(output)}):
            hosted._job_output("plan", self.plan)
        key, value = output.read_text().strip().split("=", 1)
        self.assertEqual(key, "plan")
        self.assertEqual(json.loads(value), self.plan)
