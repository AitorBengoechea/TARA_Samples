"""Exercise the staged workflow without requiring the native scientific runtime."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tara_samples import dataset
from tara_samples.export import pipeline as export
from tara_samples.export import hosted_endf as hosted
from tara_samples.selection import selection_plan, statistical_selection, thermodynamic_scan
from .test_portable_ensemble import write_ensemble_fixture
from .test_report_xs import fixture_report_xs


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
                     patch.object(dataset, "_dataset_path", return_value=self.dataset),
                     patch.object(export, "_runtime_provenance", return_value=self.runtime),
                     patch.object(export.report_xs, "calculate", side_effect=fixture_report_xs),
                     patch.object(export.portable_ensemble, "write_ensemble", side_effect=write_ensemble_fixture)):
            mock.start()
            self.addCleanup(mock.stop)
        self.plan = hosted.select("graphite", 293.6, 4, 42)
        self.work = self.root / "generated"

    def generate_fixture(self, progress=None):
        def raw(_data, _metadata, ids, _temperature, _njoy, work, *, n_jobs=1):
            # Completion order need not match ID order.
            for sample_id in reversed(ids):
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                yield sample_id, path

        with patch.object(export, "_generate_raw_endf", side_effect=raw), redirect_stdout(io.StringIO()) as log:
            hosted.generate(self.plan, self.work, progress=progress)
        return log.getvalue()

    def receipt(self, progress=None):
        with (patch.object(export, "_validate_endf_file", return_value=293.6) as per_file,
              patch.object(export, "_validate_ace", return_value="ace-digest") as ace,
              redirect_stdout(io.StringIO()) as log):
            receipt = hosted.validate(self.plan, self.work, self.base, progress=progress)
        self.assertEqual(per_file.call_count, 5)
        ace.assert_called_once()
        self.assertEqual(ace.call_args.args[0].name, f"sample_{self.plan['sample_ids'][0]:06d}.endf")
        return receipt, log.getvalue()

    def statistical_plan(self):
        """Use a controlled set of IDs from the statistical selection stage."""
        policy = {"method": "ensemble_statistical", "dataset_id": "fixture", "requested_count": 4,
                  "candidate_count": 100, "inlier_count": 80, "first_sample_id": 1,
                  "temperature_k": 293.6, "seed": 42, "properties": ("cv", "teff", "entropy")}
        ids = (2, 3, 7, 90)
        characterization = {"dataset_id": "fixture", "temperature_k": 293.6,
                            "tara_version": "test", "thermodynamics": None,
                            "spectra": {"selected_count": 4, "energy_ev": [0., .1, .2],
                                        "source_sample_ids": list(ids), "reference_per_ev": [0., 10., 0.],
                                        "mean_per_ev": [0., 10., 0.], "std_per_ev": [0., 0., 0.],
                                        "min_per_ev": [0., 10., 0.], "max_per_ev": [0., 10., 0.],
                                        "previews": [{"sample_id": sample_id, "export_index": i,
                                                      "density_per_ev": [0., 10., 0.]}
                                                     for i, sample_id in enumerate(ids, 1)]}}
        result = SimpleNamespace(selected_ids=ids, policy=policy, characterization=characterization)
        with (patch.object(thermodynamic_scan, "ThermodynamicScan") as scan,
              patch.object(statistical_selection, "select_from_scan", return_value=result) as select):
            plan = hosted.select("graphite", 293.6, 4, 42, statistical=True, n_jobs=2)
        select.assert_called_once_with(scan.return_value, 4, seed=42, characterize=True)
        self.assertEqual(scan.call_args.args[3], 100)
        self.assertEqual(scan.call_args.kwargs["n_jobs"], 2)
        return plan

    def test_seeded_plan_is_owned_by_selection_and_keeps_legacy_values(self):
        """The draw and plan need only published data access, not export helpers."""
        self.assertIs(export._select_ids, selection_plan.select_seeded_ids)
        with (patch.object(export, "_dataset_path", side_effect=AssertionError("Unexpected export read")),
              patch.object(export, "_dataset_metadata", side_effect=AssertionError("Unexpected export metadata")),
              patch.object(export, "_sha256", side_effect=AssertionError("Unexpected export hash"))):
            for seed, ids in ((0, [6, 50, 54, 98]), (42, [4, 15, 82, 95]),
                              (-42, [4, 15, 82, 95]), (2**64 + 3, [3, 13, 60, 64])):
                with self.subTest(seed=seed):
                    plan = hosted.select("graphite", 293.6, 4, seed)
                    self.assertEqual(plan, {
                        "material": "graphite", "temperature_k": 293.6, "selection_seed": seed,
                        "sample_ids": ids, "dataset_id": "fixture",
                        "dataset_sha256": hashlib.sha256(self.dataset.read_bytes()).hexdigest(),
                    })
                    selection_plan.validate_seeded_plan(plan, "fixture", 100)

    def test_generation_uses_owning_dataset_and_execution_modules(self):
        """Staged generation does not obtain low-level helpers from export."""
        with (patch.object(export, "_dataset_path", side_effect=AssertionError("Unexpected export read")),
              patch.object(export, "_dataset_metadata", side_effect=AssertionError("Unexpected export metadata")),
              patch.object(export, "_sha256", side_effect=AssertionError("Unexpected export hash")),
              patch.object(export, "parallel_tasks", None)):
            self.generate_fixture()
        record = json.loads((self.work / "generation.json").read_text())
        self.assertEqual(record["plan"], self.plan)
        self.assertEqual(record["runtime"], self.runtime)
        self.assertEqual(record["sha256"], {
            str(sample_id): hashlib.sha256(
                (self.work / f"sample_{sample_id:06d}.endf").read_bytes()).hexdigest()
            for sample_id in [*self.plan["sample_ids"], 0]
        })

    def test_seeded_plan_rejects_changed_identity_seed_or_order(self):
        """Keep the staged pre-generation gate for seeded draws."""
        for altered in (dict(self.plan, dataset_id="other"), dict(self.plan, selection_seed=0),
                        dict(self.plan, sample_ids=list(reversed(self.plan["sample_ids"])))):
            with self.subTest(plan=altered), patch.object(export, "_generate_raw_endf") as generate:
                with self.assertRaisesRegex(ValueError, "selected sample IDs or dataset identity changed"):
                    hosted.generate(altered, self.root / "tampered")
                generate.assert_not_called()
            # Generation creates the staging directory before validating the plan.
            (self.root / "tampered").rmdir()

    def test_seeded_plan_rejects_dataset_replacement_during_selection(self):
        """Do not return a plan bound to obsolete dataset bytes."""
        draw = selection_plan.select_seeded_ids

        def replace_dataset(*args):
            ids = draw(*args)
            self.dataset.write_bytes(b"changed during draw")
            return ids

        with patch.object(selection_plan, "select_seeded_ids", side_effect=replace_dataset):
            with self.assertRaisesRegex(ValueError, "dataset changed during selection"):
                hosted.select("graphite", 293.6, 4, 42)

    def test_statistical_selection_is_used_without_reselection(self):
        self.plan = json.loads(json.dumps(self.statistical_plan()))
        output = self.root / "statistical.zip"
        with (patch.object(selection_plan, "select_seeded_ids", side_effect=AssertionError("Unexpected seeded draw")),
              patch.object(export, "_select_ids", side_effect=AssertionError("Unexpected seeded draw"))):
            self.generate_fixture()
            receipt, _ = self.receipt()
            hosted.publish(self.plan, self.work, receipt, output)
        with ZipFile(output) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            html = archive.read("report.html").decode()
            self.assertIn('<h2 id="spectra">Vibrational spectra</h2>', html)
            self.assertIn('<h2 id="thermo">Thermodynamic properties at 293.6 K</h2>', html)
            self.assertNotIn("sample_4 (dataset ID 90)", html)
            self.assertIn('<h2 id="xs-heading">Thermal neutron scattering cross sections at 293.6 K</h2>', html)
            self.assertEqual(manifest["xs_report"]["selected_count"], 4)
            self.assertNotIn("report-xs.json", archive.namelist())
            self.assertIn("Physical thermodynamic characterization is unavailable", html)
            self.assertNotIn("report_characterization", manifest)
        self.assertEqual([entry["sample_id"] for entry in manifest["samples"]], [2, 3, 7, 90])
        self.assertEqual(manifest["selection"]["policy"], self.plan["selection_policy"])
        self.assertEqual(manifest["selection"]["plan_sha256"], self.plan["selection_plan_sha256"])

    def test_tampered_statistical_plan_or_receipt_is_rejected(self):
        self.plan = self.statistical_plan()
        altered = dict(self.plan, sample_ids=[2, 3, 7, 91])
        with patch.object(export, "_generate_raw_endf") as generate:
            with self.assertRaisesRegex(ValueError, "plan checksum mismatch"):
                hosted.generate(altered, self.root / "tampered")
            generate.assert_not_called()
        self.generate_fixture()
        receipt, _ = self.receipt()
        receipt["manifest"].pop("selection")
        output = self.root / "tampered.zip"
        with self.assertRaisesRegex(ValueError, "selection provenance"):
            hosted.publish(self.plan, self.work, receipt, output)
        self.assertFalse(output.exists())

    def test_staged_pipeline_matches_local_manifest_and_bytes(self):
        self.assertEqual(self.plan["sample_ids"], export._select_ids(4, 100, 42))
        generation_log = self.generate_fixture()
        receipt, validation_log = self.receipt()
        for log in (generation_log, validation_log):
            self.assertEqual([int(line.rsplit(' ', 1)[-1][:-1]) for line in log.splitlines()
                              if line.endswith('%')], [0, 20, 40, 60, 80, 100])
        self.assertIn("Final NJOY ACE conversion: passed", validation_log)
        # The workflow stages share the same workspace.
        output = self.root / "hosted.zip"
        hosted.publish(self.plan, self.work, receipt, output)
        local = self.root / "local.zip"

        def local_endf(_data, _metadata, ids, temperature, _njoy, work, *, n_jobs=1):
            result = {}
            for sample_id in ids:
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                result[sample_id] = (path, temperature)
            return result

        with (patch.object(export, "_generate_endf", side_effect=local_endf),
              patch.object(export, "_validate_ace", return_value="ace-digest")):
            export.generate_bundle("graphite", 293.6, 4, local, seed=42,
                                   base_endf=self.base, njoy_exec="njoy", n_jobs=1)
        with ZipFile(output) as actual, ZipFile(local) as expected:
            self.assertEqual(actual.namelist(), expected.namelist())
            for name in expected.namelist():
                self.assertEqual(actual.read(name), expected.read(name))

    def test_combined_local_validation_reuses_checked_files_and_performs_ace(self):
        def combined(_data, _metadata, ids, temperature, _njoy, work, *, n_jobs, progress):
            self.assertEqual(n_jobs, -1)
            result = {}
            for i in reversed(ids):
                path = work / f"sample_{i:06d}.endf"
                path.write_bytes(f"fixture-{i}".encode())
                result[i] = (path, temperature)
                progress(len(result), len(ids))
            return result

        with (patch.object(export.parallel_tasks, "worker_count", return_value=2),
              patch.object(export, "_generate_endf", side_effect=combined),
              patch.object(export, "_validated_files") as duplicate_validation,
              patch.object(export, "_validate_ace", return_value="ace-digest") as ace,
              redirect_stdout(io.StringIO())):
            checked = hosted.generate(self.plan, self.work, n_jobs=-1, combine_validation=True)
            receipt = hosted.validate(self.plan, self.work, self.base, n_jobs=-1, checked=checked)
            duplicate_validation.assert_not_called()
            ace.assert_called_once()
            self.assertEqual(ace.call_args.args[0], checked[self.plan['sample_ids'][0]][0])
            output = self.root / "combined.zip"
            hosted.publish(self.plan, self.work, receipt, output)
            self.assertTrue(output.is_file())
            # Changed bytes after in-process validation still fail the staged checksum check.
            checked[self.plan['sample_ids'][0]][0].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                hosted.validate(self.plan, self.work, self.base, n_jobs=-1, checked=checked)

    def test_combined_local_validation_accepts_bound_early_ace_once(self):
        self.generate_fixture()
        _, raw = hosted._read_generation(self.work, self.plan)
        checked = {i: (path, 293.6) for i, path in raw.items()}
        ace_id = self.plan['sample_ids'][0]
        receipt = {'sample_id': ace_id, 'endf_sha256': export._sha256(raw[ace_id]),
                   'base_endf_sha256': export._sha256(self.base), 'ace_sha256': 'early-ace'}
        with (patch.object(export, '_validate_ace') as ace,
              patch.object(export, '_validated_files') as duplicate_validation,
              redirect_stdout(io.StringIO())):
            result = hosted.validate(self.plan, self.work, self.base, checked=checked, ace_receipt=receipt)
            self.assertEqual(result['manifest']['ace_validation']['ace_sha256'], 'early-ace')
            self.base.write_bytes(b'changed base')
            with self.assertRaisesRegex(ValueError, 'receipt does not match'):
                hosted.validate(self.plan, self.work, self.base, checked=checked, ace_receipt=receipt)
            ace.assert_not_called()
            duplicate_validation.assert_not_called()

    def test_progress_callbacks_follow_completed_files_and_ace(self):
        generation, validation = [], []
        self.generate_fixture(lambda p, phase: generation.append((p, phase)))
        self.receipt(lambda p, phase: validation.append((p, phase)))
        self.assertEqual(generation, [(p, None) for p in (0, 20, 40, 60, 80, 100)])
        self.assertEqual(validation, generation + [(100, "ace")])

    def test_changed_dataset_rejected_before_generation(self):
        self.dataset.write_bytes(b"different dataset")
        with patch.object(export, "_generate_raw_endf") as generate:
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                hosted.generate(self.plan, self.work)
            generate.assert_not_called()

    def test_dataset_replacement_during_direct_and_staged_generation(self):
        """Reject detected file replacement whether the dataset ID changes or stays the same."""
        for direct in (True, False):
            for dataset_id in ("fixture", "replacement"):
                with self.subTest(direct=direct, dataset_id=dataset_id):
                    self.dataset.write_bytes(b"dataset fixture")
                    output = self.root / "replacement.zip"
                    work = self.root / f"staged-{dataset_id}"

                    def replace_during_generation(_data, _metadata, ids, temp, _njoy, directory, **_):
                        """Simulate pathname replacement after the parent has opened the dataset."""
                        files = {}
                        for sample_id in ids:
                            path = directory / f"sample_{sample_id:06d}.endf"
                            path.write_bytes(b"sample")
                            files[sample_id] = (path, temp)
                        replacement = self.dataset.with_suffix(".replacement")
                        replacement.write_bytes(f"new payload, dataset ID {dataset_id}".encode())
                        replacement.replace(self.dataset)
                        return files

                    with (patch.object(export, "_generate_endf", side_effect=replace_during_generation),
                          patch.object(export, "_validate_ace", return_value="ace-digest"),
                          redirect_stdout(io.StringIO())):
                        with self.assertRaisesRegex(ValueError, "dataset changed"):
                            if direct:
                                export.generate_bundle(
                                    "graphite", 293.6, 4, output, seed=42, base_endf=self.base,
                                    njoy_exec="njoy", n_jobs=1,
                                )
                            else:
                                hosted.generate(self.plan, work, combine_validation=True)
                    self.assertFalse(output.exists())
                    self.assertFalse((work / "generation.json").exists())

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

    def test_changed_serial_ace_input_prevents_receipt(self):
        """Detect changed base or first sample bytes without a successful staged receipt."""
        self.generate_fixture()
        first = self.work / f"sample_{self.plan['sample_ids'][0]:06d}.endf"

        for target in (self.base, first):
            with self.subTest(target=target):
                original = target.read_bytes()

                def change_input(*args):
                    """Replace the selected ACE input during conversion."""
                    target.write_bytes(b"replacement")
                    return "ace-digest"

                with (patch.object(export, "_validate_endf_file", return_value=293.6),
                      patch.object(export, "_validate_ace", side_effect=change_input) as ace,
                      redirect_stdout(io.StringIO())):
                    with self.assertRaisesRegex(ValueError, "ACE inputs changed"):
                        hosted.validate(self.plan, self.work, self.base)
                    ace.assert_called_once()
                target.write_bytes(original)

    def test_runtime_mismatch_rejected(self):
        self.generate_fixture()
        with patch.object(export, "_runtime_provenance", return_value={"tara_version": "different"}):
            with self.assertRaisesRegex(ValueError, "runtimes differ"):
                hosted.validate(self.plan, self.work, self.base)

    def test_runtime_changes_during_validation_are_rejected(self):
        self.generate_fixture()
        with patch.object(export, "_runtime_provenance", side_effect=[self.runtime, {"tara_version": "changed"}]):
            with self.assertRaisesRegex(ValueError, "Validation runtime changed"):
                self.receipt()

    def test_changed_engine_roles_prevent_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        receipt["manifest"]["engine_roles"]["ace_validation"] = "ncrystal"
        output = self.root / "not-published.zip"
        with self.assertRaisesRegex(ValueError, "executed engine roles"):
            hosted.publish(self.plan, self.work, receipt, output)
        self.assertFalse(output.exists())

    def test_changed_xs_summary_prevents_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        summary = self.work / "report-xs.json"
        summary.write_bytes(summary.read_bytes() + b" ")
        output = self.root / "bad-xs.zip"
        with self.assertRaisesRegex(ValueError, "XS report checksum"):
            hosted.publish(self.plan, self.work, receipt, output)
        self.assertFalse(output.exists())

    def test_changed_bytes_after_validation_prevent_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        path = next(self.work.glob("*.endf"))
        path.write_bytes(b"tampered")
        output = self.root / "not-published.zip"
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            hosted.publish(self.plan, self.work, receipt, output)
        self.assertFalse(output.exists())

    def test_changed_report_metadata_prevents_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        receipt["manifest"]["dataset_sample_count"] = 999
        output = self.root / "not-published.zip"
        with self.assertRaisesRegex(ValueError, "dataset report metadata"):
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

    def test_reference_tampering_and_missing_reference_block_publication(self):
        self.generate_fixture()
        receipt, _ = self.receipt()
        output = self.root / "not-published.zip"
        reference = self.work / "sample_000000.endf"
        original = reference.read_bytes()
        reference.write_bytes(b"changed reference")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            hosted.publish(self.plan, self.work, receipt, output)
        reference.write_bytes(original)
        receipt["manifest"]["reference"]["file"] = "samples/sample_1.endf"
        with self.assertRaisesRegex(ValueError, "sequential ENDF filenames"):
            hosted.publish(self.plan, self.work, receipt, output)
        reference.unlink()
        with self.assertRaisesRegex(ValueError, "missing generated ENDF"):
            hosted.validate(self.plan, self.work, self.base)
        self.assertFalse(output.exists())

    def test_reference_must_pass_file_validation_before_ace(self):
        self.generate_fixture()

        def validate(_validator, sample_id, *_):
            if sample_id == 0:
                raise ValueError("invalid reference")
            return 293.6

        with (patch.object(export, "_validate_endf_file", side_effect=validate),
              patch.object(export, "_validate_ace") as ace, redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError, "invalid reference"):
                hosted.validate(self.plan, self.work, self.base)
            ace.assert_not_called()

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

    def test_step_output_handoff_in_one_workspace(self):
        """Exercise the CLI handoffs used by the single-job workflow."""
        step_output = self.root / "github-output"
        output = self.root / "hosted.zip"

        def run_step(*arguments, **environment):
            step_output.write_text("", encoding="utf-8")
            with (patch.dict("os.environ", {"GITHUB_OUTPUT": str(step_output), **environment}),
                  patch("sys.argv", ["hosted_endf.py", *map(str, arguments)]),
                  redirect_stdout(io.StringIO())):
                hosted.main()
            return dict(line.split("=", 1) for line in step_output.read_text().splitlines())

        def raw(_data, _metadata, ids, _temperature, _njoy, work, *, n_jobs=1):
            for sample_id in reversed(ids):
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                yield sample_id, path

        with patch.object(hosted.secrets, "randbits", return_value=42):
            selected = run_step("select", "graphite", 293.6, 4)["plan"]
        self.assertEqual(json.loads(selected), self.plan)
        with patch.object(export, "_generate_raw_endf", side_effect=raw):
            run_step("generate", self.work, SELECTION_PLAN=selected)
        self.assertFalse(output.exists())
        with (patch.object(export, "_validate_endf_file", return_value=293.6),
              patch.object(export, "_validate_ace", return_value="ace-digest")):
            receipt = run_step("validate", self.work, self.base, SELECTION_PLAN=selected)["receipt"]
        self.assertFalse(output.exists())
        run_step("publish", self.work, output, SELECTION_PLAN=selected, VALIDATION_RECEIPT=receipt)
        with ZipFile(output) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual([item["sample_id"] for item in manifest["samples"]], self.plan["sample_ids"])
            self.assertEqual(archive.namelist(), ["report.html", "manifest.json", "ensemble.h5", "export_ensemble"] + [f"samples/sample_{i}.endf" for i in range(5)])
            self.assertEqual(manifest["reference"]["sample_id"], 0)
            self.assertEqual(manifest["reference"]["export_index"], 0)
            self.assertEqual(manifest["reference"]["role"], "reference")
            for index, item in enumerate([manifest["reference"], *manifest["samples"]]):
                self.assertEqual(item["file"], f"samples/sample_{index}.endf")
                self.assertEqual(item["export_index"], index)
                self.assertEqual(archive.read(item["file"]), f"fixture-{item['sample_id']}".encode())
