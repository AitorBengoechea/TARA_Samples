"""Bind remote archive/member identities to actual neutron-source receipts."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import tables

from tara_samples import dataset
from tara_samples._shared import source_inputs
from tara_samples.export import neutron_input


PAYLOAD = b"fixture neutron evaluation"
MEMBER = "neutrons/C12.endf"
URL = "https://example.invalid/neutrons.zip"


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Response(BytesIO):
    def geturl(self):
        return URL


class ArchiveNeutronTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.local = self.root / "local-copy.endf"
        self.local.write_bytes(PAYLOAD)
        stream = BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(MEMBER, PAYLOAD)
        self.archive = stream.getvalue()
        thermal = {"filename": "graphite.leapr", "sha256": "a" * 64, "nuclear_data_library": "thermal"}
        self.record = {"filename": "C12.endf", "sha256": digest(PAYLOAD),
                       "nuclear_data_library": "neutron", "acquisition": "remote", "url": URL,
                       "archive_member": MEMBER, "archive_sha256": digest(self.archive)}
        self.metadata = {"material": "graphite", "state": "solid", "temperature_model": "fixed_vdos",
                         "n_samples": 2, "nuclear_data_library": "thermal", "sources": {".leapr": thermal},
                         "external_sources": {"version": 1, "sources": {
                             "leapr": dict(thermal, acquisition="local"), "neutron_endf": self.record}}}
        self.hdf5 = self.root / "graphite.h5"
        with tables.open_file(self.hdf5, mode="w") as h:
            h.root._v_attrs.schema_version = 6
            h.root._v_attrs.dataset_id = "fixture"
            h.root._v_attrs.metadata_json = json.dumps(self.metadata)
            recon = h.create_group("/", "reconstruction")
            njoy = h.create_group(recon, "njoy")
            h.create_array(njoy, "parameters_json", [123, 125])
        self.plan = {"material": "graphite", "temperature_k": 293.6, "dataset_id": "fixture",
                     "dataset_sha256": dataset._sha256(self.hdf5)}
        self.patcher = patch.object(dataset, "_dataset_path", return_value=self.hdf5)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_automatic_resolution_and_receipt_validate_full_archive_identity(self):
        with patch.object(source_inputs, "_open_remote", return_value=Response(self.archive)) as fetch:
            with neutron_input.resolve_for_plan(self.plan, parent=self.root) as resolved:
                self.assertEqual(resolved.path.read_bytes(), PAYLOAD)
                self.assertEqual(resolved.provenance, self.record)
                self.assertEqual(resolved.plan_binding, neutron_input.plan_binding(self.plan))
                neutron_input.validate_ace_source(self.metadata, resolved.provenance, digest(PAYLOAD))
                for change in ({"archive_member": "other.endf"}, {"archive_sha256": "b" * 64},
                               {"url": "https://example.invalid/other"}):
                    with self.assertRaises(ValueError):
                        neutron_input.validate_ace_source(self.metadata, dict(resolved.provenance, **change), digest(PAYLOAD))
                for key in ("archive_member", "archive_sha256"):
                    invalid = dict(resolved.provenance)
                    invalid.pop(key)
                    with self.assertRaises(ValueError):
                        neutron_input.validate_ace_source(self.metadata, invalid, digest(PAYLOAD))
            self.assertFalse(resolved.path.exists())
            fetch.assert_called_once_with(URL, source_inputs.DEFAULT_TIMEOUT)

    def test_offline_copy_requires_only_member_identity_and_no_network(self):
        with patch.object(source_inputs, "_open_remote", side_effect=AssertionError("offline")):
            with neutron_input.resolve_for_plan(self.plan, self.local, parent=self.root) as resolved:
                self.assertEqual(resolved.path.read_bytes(), PAYLOAD)
                self.assertEqual(resolved.provenance, {"filename": "C12.endf", "sha256": digest(PAYLOAD),
                                                       "nuclear_data_library": "neutron", "acquisition": "local"})
                neutron_input.validate_ace_source(self.metadata, resolved.provenance, digest(PAYLOAD))
                with self.assertRaises(ValueError):
                    neutron_input.validate_ace_source(self.metadata, dict(resolved.provenance, archive_member=MEMBER), digest(PAYLOAD))
            self.assertFalse(resolved.path.exists())
            self.assertEqual(self.local.read_bytes(), PAYLOAD)
            self.local.write_bytes(b"incorrect")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                with neutron_input.resolve_for_plan(self.plan, self.local, parent=self.root):
                    self.fail("Wrong offline bytes accepted")

    def test_changed_archive_and_dataset_identity_block_resolution(self):
        with patch.object(source_inputs, "_open_remote", return_value=Response(b"changed")) as fetch:
            with self.assertRaisesRegex(ValueError, "Archive SHA-256 mismatch"):
                with neutron_input.resolve_for_plan(self.plan, parent=self.root):
                    self.fail("Wrong archive accepted")
            fetch.assert_called_once()
            fetch.reset_mock()
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                with neutron_input.resolve_for_plan(dict(self.plan, dataset_sha256="c" * 64), parent=self.root):
                    self.fail("Wrong dataset accepted")
            fetch.assert_not_called()
        self.assertFalse(list(self.root.glob("tara-inputs-*")))

    def test_verified_mirror_and_authoritative_distribution_in_real_hdf5(self):
        self.record.pop("archive_member")
        self.record.pop("archive_sha256")
        mirror = "https://example.invalid/mirror/C12.endf"
        self.record.update(url=mirror, distribution_url=URL, distribution_member=MEMBER,
                           distribution_sha256=digest(self.archive),
                           registry_library="test", registry_version="1.0")
        with tables.open_file(self.hdf5, mode="a") as data:
            data.root._v_attrs.metadata_json = json.dumps(self.metadata)
        self.plan["dataset_sha256"] = dataset._sha256(self.hdf5)
        with patch.object(source_inputs, "_open_remote", return_value=Response(PAYLOAD)) as fetch:
            with neutron_input.resolve_for_plan(self.plan, parent=self.root) as resolved:
                self.assertEqual(resolved.provenance, self.record)
                self.assertEqual(resolved.path.read_bytes(), PAYLOAD)
                neutron_input.validate_ace_source(self.metadata, resolved.provenance, digest(PAYLOAD))
                for field in source_inputs.DISTRIBUTION_FIELDS:
                    invalid = dict(resolved.provenance)
                    invalid.pop(field)
                    with self.assertRaises(ValueError):
                        neutron_input.validate_ace_source(self.metadata, invalid, digest(PAYLOAD))
            fetch.assert_called_once_with(mirror, source_inputs.DEFAULT_TIMEOUT)
        with patch.object(source_inputs, "_open_remote", side_effect=AssertionError("offline")):
            with neutron_input.resolve_for_plan(self.plan, self.local, parent=self.root) as resolved:
                self.assertEqual(resolved.provenance["distribution_url"], URL)
                self.assertNotIn("url", resolved.provenance)
                neutron_input.validate_ace_source(self.metadata, resolved.provenance, digest(PAYLOAD))
        self.assertFalse(resolved.path.exists())
