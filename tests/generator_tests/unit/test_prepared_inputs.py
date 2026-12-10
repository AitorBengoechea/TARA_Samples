"""Exercise the acquisition-to-generator interface without native calculations."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dataset_generation import dataset_parameters as config
from dataset_generation.workflow.material_definition import load_definition
from dataset_generation.workflow.material_inputs import _selected_materials
from dataset_generation.workflow.prepared_inputs import prepare_templates, read_stage, write_stage
from tara_samples._shared import source_inputs


NCMAT = b"synthetic reference"
NEUTRON = b"synthetic neutron evaluation"


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Response(BytesIO):
    def geturl(self):
        return "https://example.invalid/carbon.endf"


class PreparedInputsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.definitions = self.root / "definitions"
        self.definitions.mkdir()
        self.definition_path = self.definitions / "graphite.toml"
        self.local = self.root / "graphite.ncmat"
        self.local.write_bytes(NCMAT)
        self.definition_path.write_text('''[material]
material_state = "solid"
atom_label = "C"
[sources.ncmat]
library = "fixture-reference"
path = "../graphite.ncmat"
[sources.neutron_endf]
library = "fixture-neutron"
url = "https://example.invalid/carbon.endf"
sha256 = "''' + digest(NEUTRON) + '"\n')
        self.definition = load_definition(self.definition_path)
        self.stage = self.root / "stage"
        self.patches = patch.multiple(config, SOURCE_MATERIALS_ROOT=self.definitions,
                                     SELECTED_MATERIALS=None, MATERIAL_PARAMETERS={}, create=True)
        self.patches.start()
        self.addCleanup(self.patches.stop)

    def acquire(self, stack):
        with patch.object(source_inputs, "_open_remote", return_value=Response(NEUTRON)) as opened:
            templates = prepare_templates(self.definition, stack)
            opened.assert_called_once()
        return templates

    def test_discovery_mixes_layouts_and_rejects_ambiguity(self):
        (self.definitions / "beryllium").mkdir()
        (self.definitions / "material.toml").touch()
        self.assertEqual(_selected_materials(), ("beryllium", "graphite"))
        with patch.object(config, "SELECTED_MATERIALS", ("graphite", "beryllium")):
            self.assertEqual(_selected_materials(), ("graphite", "beryllium"))
        (self.definitions / "graphite").mkdir()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            _selected_materials()
        with patch.object(config, "SELECTED_MATERIALS", "graphite"), self.assertRaisesRegex(ValueError, "Ambiguous"):
            _selected_materials()

    def test_legacy_python_conflict_not_pruned(self):
        parameters = {"graphite": {}}
        with patch.object(config, "MATERIAL_PARAMETERS", parameters):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                _selected_materials()
        self.assertIn("graphite", parameters)

    def test_snapshots_and_metadata_extension(self):
        with ExitStack() as stack:
            templates = self.acquire(stack)
            self.assertEqual(set(templates), {".ncmat"})
            self.assertEqual(templates[".ncmat"].read_bytes(), NCMAT)
            neutron = templates.acquired["neutron_endf"].path
            self.assertEqual(neutron.read_bytes(), NEUTRON)
            metadata = {"sources": {".ncmat": {"filename": "graphite.ncmat", "sha256": digest(NCMAT),
                                                  "nuclear_data_library": "fixture-reference"}}}
            old = deepcopy(metadata["sources"])
            templates.extend_metadata(metadata)
            self.assertEqual(metadata["sources"], old)
            records = source_inputs.validate_external_sources(metadata)
            self.assertEqual(records["neutron_endf"]["sha256"], digest(NEUTRON))
            self.assertEqual(records["neutron_endf"]["url"], self.definition.sources["neutron_endf"].url)
            self.assertNotIn("path", records["ncmat"])
            self.assertNotIn(str(self.root), str(metadata))
            templates.verify()
            self.local.write_bytes(b"changed local original")
            self.assertEqual(templates[".ncmat"].read_bytes(), NCMAT)
            templates[".ncmat"].write_bytes(b"changed snapshot")
            with self.assertRaisesRegex(ValueError, "source changed"):
                templates.verify()
        self.assertFalse(neutron.exists())
        self.assertEqual(self.local.read_bytes(), b"changed local original")

    def test_offline_stage_round_trip_preserves_origin_and_bytes(self):
        with ExitStack() as stack:
            templates = self.acquire(stack)
            records = deepcopy(templates.records)
            write_stage(self.stage, ("graphite",), [("graphite", None, templates, None)])
        self.local.unlink()
        with ExitStack() as stack, patch.object(source_inputs, "_open_remote", side_effect=AssertionError("offline")):
            templates = prepare_templates(self.definition, stack, read_stage(self.stage, ("graphite",)))
            self.assertEqual(templates[".ncmat"].read_bytes(), NCMAT)
            self.assertEqual(templates.records, records)
            staged = templates[".ncmat"]
        self.assertFalse(staged.exists())
        self.assertTrue(self.stage.is_dir())
        with self.assertRaisesRegex(ValueError, "selected materials"):
            read_stage(self.stage, ("other",))
        (self.stage / "graphite/neutron_endf/carbon.endf").write_bytes(b"tampered")
        with ExitStack() as stack, self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prepare_templates(self.definition, stack, read_stage(self.stage, ("graphite",)))

    def test_archive_members_preserve_origin_through_offline_staging(self):
        import zipfile

        stream = BytesIO()
        member = "neutrons/C12.endf"
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(member, NEUTRON)
            archive.writestr("neutrons/other.endf", b"not selected")
        payload = stream.getvalue()
        self.definition_path.write_text(self.definition_path.read_text() +
                                        f'archive_member = "{member}"\narchive_sha256 = "{digest(payload)}"\n')
        definition = load_definition(self.definition_path)
        with ExitStack() as stack, patch.object(source_inputs, "_open_remote", return_value=Response(payload)) as fetch:
            templates = prepare_templates(definition, stack)
            records = deepcopy(templates.records)
            self.assertEqual(records["neutron_endf"]["archive_member"], member)
            self.assertEqual(records["neutron_endf"]["archive_sha256"], digest(payload))
            self.assertEqual(templates.acquired["neutron_endf"].path.read_bytes(), NEUTRON)
            self.assertEqual(set(templates), {".ncmat"})
            write_stage(self.stage, ("graphite",), [("graphite", None, templates, None)])
            fetch.assert_called_once()
        self.assertEqual(sorted(p.name for p in (self.stage / "graphite/neutron_endf").iterdir()), ["C12.endf"])
        self.local.unlink()
        with ExitStack() as stack, patch.object(source_inputs, "_open_remote", side_effect=AssertionError("offline")):
            templates = prepare_templates(definition, stack, read_stage(self.stage, ("graphite",)))
            self.assertEqual(templates.records, records)
            metadata = {"sources": {".ncmat": {"filename": "graphite.ncmat", "sha256": digest(NCMAT),
                                                  "nuclear_data_library": "fixture-reference"}}}
            templates.extend_metadata(metadata)
            self.assertEqual(source_inputs.validate_external_sources(metadata), records)
            templates.verify()
            for change in (lambda record: record.pop("archive_sha256"),
                           lambda record: record.update(archive_member="../wrong"),
                           lambda record: record.update(archive_sha256="bad"),
                           lambda record: record.update(acquisition="local")):
                invalid = deepcopy(metadata)
                change(invalid["external_sources"]["sources"]["neutron_endf"])
                with self.assertRaises(ValueError):
                    source_inputs.validate_external_sources(invalid)

    def test_archive_thermal_member_is_the_only_reconstruction_input(self):
        import zipfile

        stream = BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("thermal/graphite.ncmat", NCMAT)
            archive.writestr("thermal/other.ncmat", b"not selected")
        payload = stream.getvalue()
        self.definition_path.write_text(self.definition_path.read_text().replace(
            'path = "../graphite.ncmat"',
            'url = "https://example.invalid/thermal.zip"\n'
            'archive_member = "thermal/graphite.ncmat"\n'
            f'archive_sha256 = "{digest(payload)}"\nsha256 = "{digest(NCMAT)}"'))
        definition = load_definition(self.definition_path)
        with ExitStack() as stack, patch.object(source_inputs, "_open_remote", side_effect=[Response(payload), Response(NEUTRON)]) as fetch:
            templates = prepare_templates(definition, stack)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(set(templates), {".ncmat"})
            self.assertEqual(templates[".ncmat"].read_bytes(), self.local.read_bytes())
            self.assertEqual(templates[".ncmat"].name, "graphite.ncmat")
            self.assertEqual(list(templates[".ncmat"].parent.iterdir()), [templates[".ncmat"]])
            metadata = {"sources": {".ncmat": {"filename": "graphite.ncmat", "sha256": digest(NCMAT),
                                                  "nuclear_data_library": "fixture-reference"}}}
            templates.extend_metadata(metadata)
            self.assertEqual(metadata["external_sources"]["sources"]["ncmat"]["archive_sha256"], digest(payload))
            self.assertEqual(metadata["sources"][".ncmat"]["sha256"], digest(NCMAT))
            path = templates[".ncmat"]
        self.assertFalse(path.exists())

    def test_stage_rejects_changed_definition_and_existing_destination(self):
        with ExitStack() as stack:
            templates = self.acquire(stack)
            write_stage(self.stage, ("graphite",), [("graphite", None, templates, None)])
            with self.assertRaises(FileExistsError):
                write_stage(self.stage, ("graphite",), [])
        self.definition_path.write_text(self.definition_path.read_text() + "# changed\n")
        with ExitStack() as stack, self.assertRaisesRegex(ValueError, "match material definition"):
            prepare_templates(load_definition(self.definition_path), stack, read_stage(self.stage, ("graphite",)))
        self.assertTrue(self.stage.is_dir())

    def test_stage_failure_removes_only_new_directory(self):
        with ExitStack() as stack:
            templates = self.acquire(stack)
            templates[".ncmat"].write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "source changed"):
                write_stage(self.stage, ("graphite",), [("graphite", None, templates, None)])
            self.assertFalse(self.stage.exists())
        self.assertEqual(self.local.read_bytes(), NCMAT)

    def test_extension_validation_is_optional_but_strict_when_present(self):
        metadata = {"sources": {".ncmat": {"filename": "graphite.ncmat", "sha256": digest(NCMAT),
                                              "nuclear_data_library": "fixture-reference"}}}
        self.assertIsNone(source_inputs.validate_external_sources(metadata))
        with ExitStack() as stack:
            self.acquire(stack).extend_metadata(metadata)
        for change in (lambda x: x.update(version=True),
                       lambda x: x["sources"].pop("neutron_endf"),
                       lambda x: x["sources"]["ncmat"].update(sha256=digest(b"wrong")),
                       lambda x: x["sources"]["ncmat"].update(path="/private"),
                       lambda x: x["sources"]["neutron_endf"].update(url="http://example.invalid/input")):
            invalid = deepcopy(metadata)
            change(invalid["external_sources"])
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                source_inputs.validate_external_sources(invalid)

    def test_publication_gate_validates_present_extension_without_network(self):
        import json
        import tables
        from dataset_generation.persistence.json_arrays import write_json_array
        from dataset_generation.persistence.publication_validation import _validate_provenance

        hashes = {"core/fixture.py": digest(b"source code")}
        metadata = {"generator_version": "fixture", "tara_version": "fixture",
                    "tara_commit": "a" * 40, "generator_commit": None,
                    "generator_sha256": digest(b"generator"),
                    "tara_python_source_sha256": digest(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()),
                    "reference_format": "ncmat", "source_sha256": digest(NCMAT), "random_seed": 42,
                    "sampling_configuration": {},
                    "sources": {".ncmat": {"filename": "graphite.ncmat", "sha256": digest(NCMAT),
                                           "nuclear_data_library": "fixture-reference"}}}
        with tables.open_file(self.root / "provenance.h5", mode="w") as info:
            write_json_array(info, info.root, "tara_source_manifest_json", hashes)
            _validate_provenance(info, metadata)
            with ExitStack() as stack:
                self.acquire(stack).extend_metadata(metadata)
            with patch.object(source_inputs, "_open_remote", side_effect=AssertionError("offline")):
                _validate_provenance(info, metadata)
                metadata["external_sources"]["sources"]["neutron_endf"]["sha256"] = "invalid"
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    _validate_provenance(info, metadata)
