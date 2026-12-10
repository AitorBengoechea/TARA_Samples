"""Resolve explicit releases and verified file identities without provider discovery."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from dataset_generation.workflow.material_definition import load_definition
from dataset_generation.workflow.prepared_inputs import prepare_templates, read_stage, write_stage
from tara_samples._shared import library_registry as registry, source_inputs as inputs
from tara_samples.export import neutron_input

PAYLOAD = b"fixture nuclear evaluation"
MEMBER = "library/carbon.endf"
URL = "https://example.invalid/library.zip"


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Response(BytesIO):
    def geturl(self):
        return URL


class RegistryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = self.root / "local.endf"
        self.original.write_bytes(PAYLOAD)
        stream = BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(MEMBER, PAYLOAD)
        self.archive = stream.getvalue()
        self.record = {"url": URL, "sha256": digest(PAYLOAD),
                       "archive_member": MEMBER, "archive_sha256": digest(self.archive)}
        self.registry = {"test": {"releases": {
            "1.0": {"label": "Test-1.0", "files": {"neutron_endf": {"carbon.endf": self.record}}},
            "2.0": {"label": "Test-2.0", "files": {"neutron_endf": {"carbon.endf": {
                "url": "https://example.invalid/v2/carbon.endf", "sha256": digest(b"v2")}}}}}}}
        self.table = {"library": "test", "version": "1.0", "file": "carbon.endf"}

    def spec(self, **changes):
        return registry.resolve_source(dict(self.table, **changes), role="neutron_endf",
                                       base_dir=self.root, registry=self.registry)

    def test_explicit_releases_same_filename_have_distinct_identities(self):
        first, second = self.spec(), self.spec(version="2.0")
        self.assertEqual(first.archive_member, MEMBER)
        self.assertEqual(first.library, "Test-1.0")
        self.assertEqual(second.library, "Test-2.0")
        self.assertNotEqual(first.sha256, second.sha256)
        self.assertNotEqual(first.url, second.url)
        self.assertEqual(first.registry_version, "1.0")
        self.assertEqual(second.registry_version, "2.0")

    def test_unregistered_or_mixed_declarations_fail_before_network(self):
        for change in ({"version": "latest"}, {"version": None}, {"library": "unknown"},
                       {"file": "missing.endf"}, {"file": "../carbon.endf"},
                       {"url": URL}, {"path": "local.endf"}, {"sha256": "0" * 64}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.spec(**change)
        with self.assertRaisesRegex(ValueError, "No verified registry entry"):
            registry.resolve_source(self.table, role="leapr", base_dir=self.root, registry=self.registry)
        for key in ("sha256", "url", "archive_member", "archive_sha256"):
            with self.subTest(key=key):
                altered = deepcopy(self.record)
                self.record.pop(key)
                try:
                    with self.assertRaises(ValueError):
                        self.spec()
                finally:
                    self.record.update(altered)

    def test_registered_local_copy_retains_public_locator_and_checks_bytes(self):
        spec = self.spec(local_path="local.endf")
        self.assertEqual(spec.path, self.original)
        with patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            with inputs.acquire_sources({"neutron_endf": spec}, parent=self.root) as sources:
                item = sources["neutron_endf"]
                self.assertEqual(item.path.read_bytes(), PAYLOAD)
                self.assertNotEqual(item.path, self.original)
                record = item.provenance()
                self.assertEqual(record["acquisition"], "local")
                self.assertEqual(record["url"], URL)
                self.assertEqual(record["archive_member"], MEMBER)
                self.assertEqual(record["registry_version"], "1.0")
                self.assertNotIn(str(self.root), str(record))
                snapshot = item.path
            self.assertFalse(snapshot.exists())
            self.original.write_bytes(b"incorrect")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                with inputs.acquire_sources({"neutron_endf": spec}, parent=self.root):
                    self.fail("Wrong local bytes accepted")
            self.original.unlink()
            with self.assertRaises(FileNotFoundError):
                with inputs.acquire_sources({"neutron_endf": spec}, parent=self.root):
                    self.fail("Missing local file accepted")
        self.assertFalse(list(self.root.glob("tara-inputs-*")))

    def definition(self):
        thermal = self.root / "graphite.ncmat"
        thermal.write_bytes(b"thermal")
        path = self.root / "graphite.toml"
        path.write_text('''[material]
material_state = "solid"
atom_label = "C"
[sources.ncmat]
library = "fixture-reference"
path = "graphite.ncmat"
[sources.neutron_endf]
library = "test"
version = "1.0"
file = "carbon.endf"
local_path = "local.endf"
''')
        with patch("dataset_generation.workflow.material_definition.load_registry", return_value=self.registry):
            return load_definition(path)

    def test_offline_hpc_and_future_utilization_use_resolved_identity(self):
        definition = self.definition()
        stage = self.root / "stage"
        metadata = {"sources": {".ncmat": {"filename": "graphite.ncmat", "sha256": digest(b"thermal"),
                                          "nuclear_data_library": "fixture-reference"}}}
        with ExitStack() as stack, patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            prepared = prepare_templates(definition, stack)
            prepared.extend_metadata(metadata)
            write_stage(stage, ("graphite",), [("graphite", None, prepared, None)])
        self.original.unlink()
        with ExitStack() as stack, patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            restored = prepare_templates(definition, stack, read_stage(stage, ("graphite",)))
            self.assertEqual(restored.records, metadata["external_sources"]["sources"])
            self.assertEqual(restored.acquired["neutron_endf"].path.read_bytes(), PAYLOAD)
        # Generation used local bytes. A later request downloads the published
        # locator, even if the registry is missing or has since changed.
        with patch.object(registry, "load_registry", side_effect=AssertionError("utilization used registry")), \
             patch.object(inputs, "_open_remote", return_value=Response(self.archive)):
            with neutron_input.resolve(metadata, parent=self.root) as resolved:
                self.assertEqual(resolved.path.read_bytes(), PAYLOAD)
                self.assertEqual(resolved.provenance["acquisition"], "remote")
                neutron_input.validate_ace_source(metadata, resolved.provenance, digest(PAYLOAD))
                with self.assertRaises(ValueError):
                    neutron_input.validate_ace_source(metadata, dict(resolved.provenance, registry_version="2.0"),
                                                      digest(PAYLOAD))
        self.original.write_bytes(PAYLOAD)
        with patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            with neutron_input.resolve(metadata, self.original, parent=self.root) as resolved:
                self.assertEqual(resolved.provenance["acquisition"], "local")
                self.assertNotIn("url", resolved.provenance)
                neutron_input.validate_ace_source(metadata, resolved.provenance, digest(PAYLOAD))

    def test_registry_change_invalidates_only_affected_stage(self):
        definition = self.definition()
        stage = self.root / "stage"
        with ExitStack() as stack:
            prepared = prepare_templates(definition, stack)
            write_stage(stage, ("graphite",), [("graphite", None, prepared, None)])
        self.registry["test"]["releases"]["2.0"]["label"] = "Unrelated release edit"
        self.assertEqual(self.definition().configuration_sha256, definition.configuration_sha256)
        self.record["url"] = "https://example.invalid/revised.zip"
        changed = self.definition()
        self.assertNotEqual(changed.configuration_sha256, definition.configuration_sha256)
        with ExitStack() as stack, self.assertRaisesRegex(ValueError, "match material definition"):
            prepare_templates(changed, stack, read_stage(stage, ("graphite",)))

    def test_builtin_registry_has_verified_ncmat_and_explicit_releases(self):
        data = registry.load_registry()
        spec = registry.resolve_source({"library": "ncrystal", "version": "4.2.10",
                                       "file": "C_sg194_pyrolytic_graphite.ncmat"},
                                       role="ncmat", base_dir=self.root, registry=data)
        self.assertEqual(spec.sha256, "2b3c6ea311fe386e0db744453cf57e1a2f9919425724a8702a7f418859706f07")
        for library, version, role, file in (("endf", "VIII.0", "leapr", "unregistered_fixture.leapr"),
                                             ("jeff", "4.0", "neutron_endf", "unregistered_fixture.endf")):
            self.assertIn(version, data[library]["releases"])
            with self.assertRaisesRegex(ValueError, "No verified registry entry"):
                registry.resolve_source({"library": library, "version": version, "file": file},
                                        role=role, base_dir=self.root, registry=data)

    def test_qualified_graphite_definition_resolves_all_three_sources(self):
        root = Path(__file__).resolve().parents[3]
        definition = load_definition(root / "docs/dataset_generation/graphite.toml")
        sources = definition.sources
        self.assertEqual(set(sources), {"leapr", "ncmat", "neutron_endf"})
        self.assertTrue(sources["leapr"].zip_ranges)
        self.assertEqual(sources["leapr"].sha256, "519a871dc03cd664af3957c30c0713ed2a94fae5137de6c1a3bc6346ee0f70b0")
        neutron = sources["neutron_endf"]
        self.assertEqual(neutron.sha256, "09af11fe72d5d6cdb9f6dff7c6a8a03dfa9f11a8fb6887336fa9bbb326dbad8b")
        self.assertEqual(neutron.distribution_sha256, "202c43e8bbea9ed530b6368cc7ef9fc919776e87bc79db5d4bbde937a999472f")
        self.assertIsNone(neutron.archive_member)
        self.assertIn("raw.githubusercontent.com", neutron.url)

    def test_distribution_identity_survives_offline_staging_and_utilization(self):
        self.record.clear()
        self.record.update(url="https://example.invalid/mirror/carbon.endf", sha256=digest(PAYLOAD),
                           distribution_url=URL, distribution_member=MEMBER,
                           distribution_sha256=digest(self.archive))
        definition = self.definition()
        stage = self.root / "stage"
        with ExitStack() as stack:
            prepared = prepare_templates(definition, stack)
            metadata = {"sources": {".ncmat": {key: value for key, value in prepared.records["ncmat"].items()
                         if key in {"filename", "sha256", "nuclear_data_library"}}}}
            prepared.extend_metadata(metadata)
            write_stage(stage, ("graphite",), [("graphite", None, prepared, None)])
        with ExitStack() as stack, patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            restored = prepare_templates(definition, stack, read_stage(stage, ("graphite",)))
            self.assertEqual(restored.records, metadata["external_sources"]["sources"])
            with neutron_input.resolve(metadata, self.original, parent=self.root) as resolved:
                self.assertEqual(resolved.provenance["distribution_url"], URL)
                neutron_input.validate_ace_source(metadata, resolved.provenance, digest(PAYLOAD))
                with self.assertRaises(ValueError):
                    neutron_input.validate_ace_source(metadata, dict(resolved.provenance, distribution_member="wrong"), digest(PAYLOAD))
        with patch.object(inputs, "_open_remote", return_value=Response(PAYLOAD)) as network:
            with neutron_input.resolve(metadata, parent=self.root) as resolved:
                self.assertEqual(resolved.path.read_bytes(), PAYLOAD)
                self.assertEqual(resolved.provenance["distribution_sha256"], digest(self.archive))
                neutron_input.validate_ace_source(metadata, resolved.provenance, digest(PAYLOAD))
            network.assert_called_once_with(self.record["url"], inputs.DEFAULT_TIMEOUT)

    def test_partial_distribution_fields_rejected(self):
        self.record["distribution_url"] = URL
        with self.assertRaises(ValueError):
            self.spec()

    def test_range_policy_preserved_for_offline_hpc_stage(self):
        self.record["zip_ranges"] = True
        definition = self.definition()
        stage = self.root / "stage"
        with ExitStack() as stack, patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            prepared = prepare_templates(definition, stack)
            self.assertTrue(prepared.records["neutron_endf"]["zip_ranges"])
            write_stage(stage, ("graphite",), [("graphite", None, prepared, None)])
        with ExitStack() as stack, patch.object(inputs, "_open_remote", side_effect=AssertionError("offline")):
            restored = prepare_templates(definition, stack, read_stage(stage, ("graphite",)))
            self.assertEqual(restored.records, prepared.records)

    def test_publisher_download_flag_is_descriptive_only(self):
        self.record.update(distribution_url=URL + "?download=1", distribution_member=MEMBER,
                           distribution_sha256=digest(self.archive))
        self.assertEqual(self.spec().distribution_url, URL + "?download=1")
        with self.assertRaises(ValueError):
            inputs._public_url(self.spec().distribution_url)
        for value in (URL + "?token=secret", "https://user:password@example.invalid/file?download=1"):
            self.record["distribution_url"] = value
            with self.assertRaises(ValueError):
                self.spec()
