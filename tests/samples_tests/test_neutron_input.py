"""Exercise neutron-source routing with real HDF5 metadata, no native engines."""

from copy import deepcopy
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tables

from tara_samples import dataset
from tara_samples._shared import source_inputs
from tara_samples.export import generate_sample_endf as cli, hosted_endf, neutron_input, pipeline, report
from tara_samples.local import launch


PAYLOAD = b"fixture neutron evaluation"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://example.org/carbon.endf"


class Response(BytesIO):
    def geturl(self):
        return URL


class NeutronInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hdf5 = self.root / "graphite.h5"
        self.base = self.root / "offline-copy.endf"
        self.base.write_bytes(PAYLOAD)
        self.wrong = self.root / "wrong.endf"
        self.wrong.write_bytes(b"not the declared evaluation")
        thermal = {"filename": "graphite.leapr", "nuclear_data_library": "thermal-fixture",
                   "sha256": "a" * 64}
        self.metadata = {"material": "graphite", "state": "solid", "temperature_model": "fixed_vdos",
                         "n_samples": 3, "nuclear_data_library": "thermal-fixture",
                         "sources": {".leapr": thermal}, "external_sources": {"version": 1, "sources": {
                             "leapr": dict(thermal, acquisition="local"),
                             "neutron_endf": {"filename": "carbon.endf", "nuclear_data_library": "neutron-fixture",
                                              "sha256": DIGEST, "acquisition": "remote", "url": URL}}}}
        self.write_dataset(self.metadata)
        stack = ExitStack()
        self.addCleanup(stack.close)
        for owner in (dataset, pipeline):
            stack.enter_context(patch.object(owner, "_dataset_path", return_value=self.hdf5))
        self.network = stack.enter_context(patch.object(source_inputs, "_open_remote",
                                                        side_effect=lambda *args: Response(PAYLOAD)))

    def write_dataset(self, metadata):
        with tables.open_file(self.hdf5, mode="w") as h:
            attrs = h.root._v_attrs
            attrs.schema_version = 6
            attrs.dataset_id = "fixture-id"
            attrs.metadata_json = json.dumps(metadata)
            recon = h.create_group("/", "reconstruction")
            njoy = h.create_group(recon, "njoy")
            h.create_array(njoy, "parameters_json", [123, 125])

    def plan(self):
        return hosted_endf.select("graphite", 293.6, 2, 42)

    def test_remote_and_offline_copies_preserve_identity_and_cleanup(self):
        records = []
        for override in (None, self.base):
            with neutron_input.resolve(self.metadata, override, parent=self.root) as resolved:
                self.assertEqual(resolved.path.read_bytes(), PAYLOAD)
                self.assertNotEqual(resolved.path, self.base)
                records.append(resolved.provenance)
                neutron_input.validate_ace_source(self.metadata, resolved.provenance, DIGEST)
            self.assertFalse(resolved.path.exists())
        self.assertEqual(records[0]["acquisition"], "remote")
        self.assertEqual(records[0]["url"], URL)
        self.assertEqual(records[1]["acquisition"], "local")
        self.assertNotIn("url", records[1])
        for key in ("filename", "sha256", "nuclear_data_library"):
            self.assertEqual(records[0][key], records[1][key])
        self.assertNotIn(str(self.root), json.dumps(records))
        self.network.assert_called_once()
        self.assertEqual(self.base.read_bytes(), PAYLOAD)

    def test_invalid_remote_or_local_checksum_and_cleanup(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            with neutron_input.resolve(self.metadata, self.wrong, parent=self.root):
                self.fail("Wrong local bytes were accepted")
        self.network.assert_not_called()
        self.network.side_effect = lambda *args: Response(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            with neutron_input.resolve(self.metadata, parent=self.root):
                self.fail("Changed remote bytes were accepted")
        self.assertFalse(list(self.root.glob("tara-inputs-*")))
        self.assertEqual(self.wrong.read_bytes(), b"not the declared evaluation")

    def test_local_only_declaration_requires_explicit_matching_copy(self):
        meta = deepcopy(self.metadata)
        rec = meta["external_sources"]["sources"]["neutron_endf"]
        rec.pop("url")
        rec["acquisition"] = "local"
        self.write_dataset(meta)
        plan = self.plan()
        with self.assertRaisesRegex(ValueError, "--base-endf"):
            with neutron_input.resolve_for_plan(plan, legacy_base_endf=self.base):
                self.fail("Historical fallback was used for a declared local-only source")
        with neutron_input.resolve_for_plan(plan, self.base) as resolved:
            self.assertEqual(resolved.provenance, rec)
        self.network.assert_not_called()

    def test_historical_explicit_path_and_hosted_fallback(self):
        meta = deepcopy(self.metadata)
        meta.pop("external_sources")
        self.write_dataset(meta)
        plan = self.plan()
        with self.assertRaisesRegex(ValueError, "Historical dataset"):
            with neutron_input.resolve_for_plan(plan):
                self.fail("Historical file guessed a neutron source")
        for kwargs in ({"base_endf": self.base}, {"legacy_base_endf": self.base}):
            with neutron_input.resolve_for_plan(plan, **kwargs) as resolved:
                self.assertEqual(resolved.path, self.base.resolve())
                self.assertIsNone(resolved.provenance)
        self.network.assert_not_called()

    def test_invalid_plan_and_invalid_source_extension_never_download(self):
        plan = dict(self.plan(), dataset_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "dataset changed"):
            with neutron_input.resolve_for_plan(plan):
                self.fail("Stale selection plan accepted")
        meta = deepcopy(self.metadata)
        meta["external_sources"]["version"] = 2
        with self.assertRaisesRegex(ValueError, "provenance version"):
            with neutron_input.resolve(meta):
                self.fail("Unknown source provenance version accepted")
        self.network.assert_not_called()

    def test_source_record_cannot_disagree_with_ace_or_declaration(self):
        with neutron_input.resolve(self.metadata) as resolved:
            for provenance, digest in ((None, DIGEST), (resolved.provenance, "0" * 64),
                                       (dict(resolved.provenance, url="https://example.org/other"), DIGEST)):
                with self.assertRaises(ValueError):
                    neutron_input.validate_ace_source(self.metadata, provenance, digest)

    def test_cli_no_override_is_automatic(self):
        args = ["generate_sample_endf.py", "graphite", "293.6", "2", "fixture.zip", "--seed", "42"]
        with patch("sys.argv", args), patch.object(cli, "generate_bundle") as generate:
            cli.main()
        self.assertIsNone(generate.call_args.kwargs["base_endf"])
        self.assertTrue(generate.call_args.kwargs["statistical"])

    def routes(self, stack):
        """Run actual orchestration/receipt code with explicitly fake scientific functions."""
        self.ace_paths, self.manifests, self.encoded = [], [], []

        def generate(_data, _metadata, ids, temp, _njoy, work, *, n_jobs=1,
                     progress=None, ace_base=None, ace_results=None):
            files = {}
            for sample_id in ids:
                path = work / f"sample_{sample_id:06d}.endf"
                path.write_bytes(f"fixture-{sample_id}".encode())
                files[sample_id] = (path, temp)
            if ace_base is not None:
                ace_results.append(pipeline._checked_ace(ids[0], files[ids[0]][0], ace_base, temp, _njoy, work))
            if progress is not None:
                progress(len(ids), len(ids))
            return files

        def raw(data, metadata, ids, temp, njoy, work, *, n_jobs):
            return ((i, path) for i, (path, _) in generate(data, metadata, ids, temp, njoy, work).items())

        def ace(path, base, *_):
            self.ace_paths.append(base)
            self.assertEqual(base.read_bytes(), PAYLOAD)
            return hashlib.sha256(path.read_bytes() + base.read_bytes()).hexdigest()

        def package(output, archive, files, manifest, **kwargs):
            self.manifests.append(deepcopy(manifest))
            self.encoded.append({i: path.read_bytes() for i, (path, _) in files.items()})
            output.write_bytes(b"mock package")

        stack.enter_context(patch.object(pipeline, "_generate_endf", side_effect=generate))
        stack.enter_context(patch.object(pipeline, "_generate_raw_endf", side_effect=raw))
        stack.enter_context(patch.object(pipeline, "_validated_files", side_effect=lambda files, temperature, **kwargs:
                                        ((i, (p, temperature)) for i, p in files.items())))
        from .test_report_xs import fixture_report_xs
        stack.enter_context(patch.object(pipeline.report_xs, "calculate", side_effect=fixture_report_xs))
        stack.enter_context(patch.object(pipeline, "_validate_ace", side_effect=ace))
        stack.enter_context(patch.object(pipeline, "_runtime_provenance", return_value={}))
        stack.enter_context(patch.object(pipeline, "_publish_zip", side_effect=package))
        stack.enter_context(patch.object(pipeline.parallel_tasks, "worker_count", side_effect=lambda jobs, count: 1 if jobs == 1 else 2))

    def test_direct_export_remote_local_and_receipt_identity(self):
        with ExitStack() as stack:
            self.routes(stack)
            package = pipeline._publish_zip.side_effect

            def live(*args, **kwargs):
                self.assertTrue(self.ace_paths[-1].is_file())
                package(*args, **kwargs)

            pipeline._publish_zip.side_effect = live
            for i, override in enumerate((None, self.base)):
                pipeline.generate_bundle("graphite", 293.6, 2, self.root / f"direct-{i}.zip",
                                         seed=42, base_endf=override, njoy_exec="fake", n_jobs=1)
                self.assertFalse(self.ace_paths[-1].exists())
            self.assertEqual(self.encoded[0], self.encoded[1])
            a, b = [m["ace_validation"] for m in self.manifests]
            self.assertEqual(a["ace_sha256"], b["ace_sha256"])
            self.assertEqual(a["base_endf_sha256"], DIGEST)
            self.assertEqual(b["base_endf_sha256"], DIGEST)
            self.assertEqual(a["base_endf_source"]["acquisition"], "remote")
            self.assertEqual(b["base_endf_source"]["acquisition"], "local")
        self.assertEqual(self.base.read_bytes(), PAYLOAD)
        self.network.assert_called_once()

    def test_ncrystal_declared_source_uses_same_ace_resolution(self):
        meta = deepcopy(self.metadata)
        ncmat = {"filename": "graphite.ncmat", "nuclear_data_library": "thermal-fixture",
                 "sha256": "c" * 64}
        meta["sources"][".ncmat"] = ncmat
        meta["external_sources"]["sources"]["ncmat"] = dict(ncmat, acquisition="local")
        self.write_dataset(meta)
        with tables.open_file(self.hdf5, mode="a") as h:
            group = h.create_group(h.root.reconstruction, "ncrystal")
            h.create_array(group, "parameters_json", [123, 125])

        def generate(_parameters, _reference, _spectra, ids, temp, work, writer, mode):
            files, records = {}, {}
            for i in [0, *ids]:
                path = work / f"sample_{i:06d}.endf"
                path.write_bytes(f"fixture-{i}".encode())
                files[i] = (path, temp)
                records[i] = {"sample_id": i, "encoded_temperature_k": temp}
            reference = files.pop(0)[0], records.pop(0)
            return files, reference, records, {"sample_writer": writer}

        with ExitStack() as stack:
            self.routes(stack)
            stack.enter_context(patch.object(pipeline, "_read_json", return_value={
                "liquid": False, "fractions": {"C": 1.0}, "atom_label": "C",
            }))
            stack.enter_context(patch.object(pipeline, "_read_reference"))
            stack.enter_context(patch.object(pipeline, "_reconstruct"))
            stack.enter_context(patch.object(pipeline.ncrystal_mf7, "export_samples", side_effect=generate))
            pipeline.generate_bundle("graphite", 293.6, 2, self.root / "ncrystal.zip", seed=42,
                                     njoy_exec="fake", backend="ncrystal", n_jobs=1)
        self.assertEqual(self.manifests[-1]["engine"], "ncrystal")
        self.assertEqual(self.manifests[-1]["ace_validation"]["base_endf_sha256"], DIGEST)
        self.assertFalse(self.ace_paths[-1].exists())
        self.network.assert_called_once()

    def test_direct_wrong_override_blocks_generation(self):
        with ExitStack() as stack:
            self.routes(stack)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                pipeline.generate_bundle("graphite", 293.6, 2, self.root / "wrong.zip",
                                         seed=42, base_endf=self.wrong, njoy_exec="fake", n_jobs=1)
            pipeline._generate_endf.assert_not_called()
            pipeline._publish_zip.assert_not_called()
        self.assertFalse((self.root / "wrong.zip").exists())
        self.network.assert_not_called()

    def test_staged_acquisition_ignores_historical_fallback_and_checks_receipt(self):
        with ExitStack() as stack:
            self.routes(stack)
            plan = self.plan()
            work = self.root / "staged"
            hosted_endf.generate(plan, work)
            receipt = hosted_endf.validate(plan, work, legacy_base_endf=self.wrong)
            self.assertFalse(self.ace_paths[-1].exists())
            self.assertEqual(receipt["manifest"]["ace_validation"]["base_endf_source"]["url"], URL)
            altered = deepcopy(receipt)
            altered["manifest"]["ace_validation"]["base_endf_sha256"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "ACE digest"):
                hosted_endf.publish(plan, work, altered, self.root / "tampered.zip")
            pipeline._publish_zip.assert_not_called()
            hosted_endf.publish(plan, work, receipt, self.root / "staged.zip")
            self.assertEqual(self.manifests[-1], receipt["manifest"])
        self.network.assert_called_once()

    def test_local_parallel_reuses_one_snapshot_until_packaging(self):
        with ExitStack() as stack:
            self.routes(stack)
            plan = self.plan()
            stack.enter_context(patch.object(hosted_endf, "select", return_value=plan))
            package = pipeline._publish_zip.side_effect

            def live(*args, **kwargs):
                self.assertTrue(self.ace_paths[-1].is_file())
                package(*args, **kwargs)

            pipeline._publish_zip.side_effect = live
            launch.run_pipeline({"material": "graphite", "temperature_k": 293.6, "count": 2},
                                self.root, lambda *args: None, njoy_exec="fake", n_jobs=2, seed=42)
            self.assertEqual(len(self.ace_paths), 1)
            self.assertFalse(self.ace_paths[0].exists())
            self.assertEqual(self.manifests[-1]["ace_validation"]["base_endf_sha256"], DIGEST)
        self.network.assert_called_once()

    def test_failure_after_acquisition_removes_snapshot(self):
        with ExitStack() as stack:
            self.routes(stack)
            pipeline._publish_zip.side_effect = RuntimeError("package failed")
            with self.assertRaisesRegex(RuntimeError, "package failed"):
                pipeline.generate_bundle("graphite", 293.6, 2, self.root / "failed.zip",
                                         seed=42, njoy_exec="fake", n_jobs=1)
        self.assertFalse(self.ace_paths[-1].exists())
        self.assertFalse((self.root / "failed.zip").exists())

    def test_report_names_actual_base_without_local_path(self):
        with ExitStack() as stack:
            self.routes(stack)
            pipeline.generate_bundle("graphite", 293.6, 2, self.root / "report.zip",
                                     seed=42, base_endf=self.base, njoy_exec="fake", n_jobs=1)
            with patch.object(report, "_logo", return_value="data:image/png;base64,AA=="):
                html = report.render_report(self.manifests[-1])
        self.assertIn("Base neutron evaluation: neutron-fixture", html)
        self.assertIn("carbon.endf", html)
        self.assertIn("local acquisition", html)
        self.assertNotIn(str(self.root), html)


if __name__ == "__main__":
    unittest.main()
