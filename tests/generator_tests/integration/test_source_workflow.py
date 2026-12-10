"""Flat source lifetime across the production CLI and native acceptance seam."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dataset_generation import dataset_parameters as config
from dataset_generation import sampling_parameters as sampling
from dataset_generation.persistence import manifest
from dataset_generation.workflow import production as entry
from dataset_generation.workflow.material_definition import load_definition
from dataset_generation.workflow.prepared_inputs import PreparedTemplates, prepare_templates
from tara_samples._shared import source_inputs


_GENERATE_DATASET = entry._generate_dataset


class SourceWorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source_materials"
        self.source.mkdir()
        self.output = self.root / "generated_materials"
        self.public = self.root / "materials"
        self.public.mkdir()
        self.ref = self.root / "reference.ncmat"
        self.neutron = self.root / "neutron.endf"
        self.ref.write_bytes(b"reference")
        self.neutron.write_bytes(b"neutron")
        (self.source / "graphite.toml").write_text('''[material]
material_state = "solid"
atom_label = "C"
[sources.ncmat]
library = "fixture-reference"
path = "../reference.ncmat"
[sources.neutron_endf]
library = "fixture-neutron"
path = "../neutron.endf"
[sampling]
n_samples = 12
''')
        self._patch(config, DATASET_ROOT=self.root, SOURCE_MATERIALS_ROOT=self.source,
                    PUBLIC_MATERIALS_ROOT=self.public, MATERIALS_ROOT=self.output,
                    SELECTED_MATERIALS="graphite", MATERIAL_PARAMETERS={})
        self._patch(sampling, RANDOM_SEED=42)
        self.paths = []
        self.events = []
        self.backend = Mock()
        self._patch(entry, require_backend=Mock(return_value=self.backend),
                    _load_validated_reference=Mock(side_effect=self._preflight),
                    _check_generation_readiness=Mock(side_effect=self._readiness),
                    _generate_dataset=Mock(side_effect=self._generate),
                    validate_all=Mock(side_effect=self._accept), write_material_reports=Mock())
        self._patch(manifest, _dataset_summary=Mock(return_value={"n_samples": 1}))
        software = patch.dict(sys.modules, {"dataset_generation.reporting.provenance":
                               SimpleNamespace(software_metadata=lambda: {})})
        software.start()
        self.addCleanup(software.stop)

    def _patch(self, obj, **kwargs):
        p = patch.multiple(obj, create=True, **kwargs)
        p.start()
        self.addCleanup(p.stop)

    def invoke(self, *args):
        with (patch.object(sys, "argv", ["create_dataset.py", *map(str, args)]),
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            entry.main()

    def _preflight(self, settings, path):
        self.assertEqual(settings.n_samples, 12)
        self.assertEqual(settings.random_seed, 42)
        self.assertEqual(path.read_bytes(), b"reference")
        self.paths.append(path)
        self.events.append("preflight")

    def _readiness(self, settings, templates):
        self.assertIsInstance(templates, PreparedTemplates)
        self.assertEqual(set(templates), {".ncmat"})
        self._preflight(settings, templates[".ncmat"])
        self.paths.append(templates.acquired["neutron_endf"].path)

    def _generate(self, settings, material, templates, destination, *, software):
        self.events.append("generate")
        self.assertEqual(material, "graphite")
        self.assertEqual(templates[".ncmat"], self.paths[0])
        self.assertEqual(templates.acquired["neutron_endf"].path, self.paths[1])
        self.assertTrue(all(path.is_file() for path in self.paths))
        destination.write_bytes(b"generated")
        return {0: "fixture"}

    def _accept(self, *args, **kwargs):
        self.events.append("accept")
        self.assertTrue(all(path.is_file() for path in self.paths))

    def test_normal_preflight_does_not_leave_files_or_outputs(self):
        self.invoke("--check-inputs")
        self.assertEqual(self.events, ["preflight"])
        self.assertFalse(self.output.exists())
        self.assertTrue(all(not path.exists() for path in self.paths))
        self.assertEqual(self.ref.read_bytes(), b"reference")

    def test_full_workflow_uses_offline_staged_sources_and_releases_snapshots(self):
        stage = self.root / "stage"
        self.invoke("--check-inputs", "--stage-inputs", stage)
        self.assertTrue(stage.is_dir())
        self.assertTrue(all(not path.exists() for path in self.paths))
        self.events.clear()
        self.paths.clear()
        self.ref.unlink()
        self.neutron.unlink()
        with patch.object(source_inputs, "_open_remote", side_effect=AssertionError("offline")):
            self.invoke("--staged-inputs", stage)
        self.assertEqual(self.events, ["preflight", "generate", "accept"])
        self.assertTrue(all(not path.exists() for path in self.paths))
        self.assertEqual((self.output / "graphite.h5").read_bytes(), b"generated")
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["materials"][0]["material_id"], "graphite")
        self.assertTrue(stage.is_dir())

    def test_acceptance_failure_releases_sources_and_preserves_output(self):
        self.output.mkdir()
        previous = self.output / "graphite.h5"
        previous.write_bytes(b"previous")
        entry.validate_all.side_effect = RuntimeError("rejected")
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.invoke()
        self.assertEqual(previous.read_bytes(), b"previous")
        self.assertTrue(all(not path.exists() for path in self.paths))
        self.assertEqual(self.neutron.read_bytes(), b"neutron")

    def test_changed_snapshot_after_acceptance_blocks_publication(self):
        def change(*args, **kwargs):
            self._accept(*args, **kwargs)
            self.paths[1].write_bytes(b"tampered")
        entry.validate_all.side_effect = change
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.invoke()
        self.assertFalse((self.output / "graphite.h5").exists())
        self.assertTrue(all(not path.exists() for path in self.paths))

    def test_generation_metadata_binds_acquired_sources_before_storage(self):
        definition = load_definition(self.source / "graphite.toml")
        reference = object()
        writer = Mock(return_value={0: "fixture"})
        modules = {
            "dataset_generation.sampling_engine.cases": SimpleNamespace(sampling_cases=Mock(return_value=[])),
            "dataset_generation.reporting.provenance": SimpleNamespace(metadata=Mock(return_value={})),
            "dataset_generation.workflow.streaming": SimpleNamespace(write_dataset=writer),
            "dataset_generation.analysis.reference_calculation": SimpleNamespace(calculate_reference=Mock()),
        }
        entry._load_validated_reference.side_effect = None
        entry._load_validated_reference.return_value = (reference, None, None)
        with ExitStack() as stack, patch.dict(sys.modules, modules), patch.object(entry, "extract_parameters", return_value={}):
            templates = prepare_templates(definition, stack)
            settings = entry._settings("graphite", templates, definition=definition)
            _GENERATE_DATASET(settings, "graphite", templates, self.root / "stage.h5", software={})
            stored = writer.call_args.args[5]
            self.assertEqual(stored["sources"][".ncmat"]["sha256"], templates.acquired["ncmat"].sha256)
            self.assertEqual(set(stored["sources"]), {".ncmat"})
            self.assertEqual(source_inputs.validate_external_sources(stored)["neutron_endf"]["sha256"],
                             templates.acquired["neutron_endf"].sha256)
            self.assertNotIn(str(self.root), json.dumps(stored))
