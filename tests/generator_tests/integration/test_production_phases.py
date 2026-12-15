"""Exercise the complete generator orchestration with controlled scientific seams."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dataset_generation import create_dataset as entry
from dataset_generation import dataset_parameters as config
from dataset_generation import sampling_parameters as sampling
from dataset_generation.persistence import manifest


class ProductionPhasesTests(unittest.TestCase):
    """Check ordering, acceptance gates, and transaction/report boundaries."""

    materials = ("graphite", "beryllium")
    seeds = {"graphite": 41, "beryllium": 42}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sources = self.root / "source_materials"
        self.output = self.root / "generated_materials"
        self.public = self.root / "materials"
        self.public.mkdir()
        self.public_file = self.public / "graphite.h5"
        self.public_file.write_bytes(b"public reference")
        self.addCleanup(lambda: self.assertEqual(self.public_file.read_bytes(), b"public reference"))
        for name in self.materials:
            folder = self.sources / name
            folder.mkdir(parents=True)
            (folder / "reference.ncmat").write_text("synthetic reference")
            (folder / "material.toml").write_text(
                '[material]\nmaterial_state = "solid"\natom_label = "C"\n'
                'nuclear_data_library = "fixture-library"\nreference_format = "ncmat"\n')
        self.events = []
        self.reports = []
        self.software = {"fixture": "provenance"}
        self.backend = Mock()
        self._patch(config, DATASET_ROOT=self.root, SOURCE_MATERIALS_ROOT=self.sources,
                    PUBLIC_MATERIALS_ROOT=self.public, MATERIALS_ROOT=self.output,
                    SELECTED_MATERIALS=self.materials, MATERIAL_PARAMETERS={})
        self._patch(sampling, RANDOM_SEED=None)
        self._patch(entry.secrets, randbits=Mock(side_effect=list(self.seeds.values())))
        self._patch(entry, require_backend=Mock(return_value=self.backend),
                    _check_generation_readiness=Mock(side_effect=self._readiness),
                    _load_validated_reference=Mock(),
                    _generate_dataset=Mock(side_effect=self._generate),
                    validate_all=Mock(side_effect=self._accept),
                    write_material_reports=Mock(side_effect=self._report))
        patcher = patch.dict(sys.modules, {
            "dataset_generation.reporting.provenance": SimpleNamespace(
                software_metadata=Mock(return_value=self.software)),
        })
        patcher.start()
        self.addCleanup(patcher.stop)
        self._patch(manifest, _dataset_summary=Mock(side_effect=self._inspect))

    def _patch(self, obj, **kwargs):
        patcher = patch.multiple(obj, create=True, **kwargs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _invoke(self, *args):
        with (patch.object(sys, "argv", ["create_dataset.py", *args]),
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            entry.main()

    def _readiness(self, settings, templates):
        name = templates[".ncmat"].parent.name
        self.assertEqual(settings.random_seed, self.seeds[name])
        self.events.append(("preflight", name))

    def _generate(self, settings, material, templates, destination, *, software):
        self.assertEqual(settings.random_seed, self.seeds[material])
        self.assertIs(software, self.software)
        self.assertEqual(destination.parent.parent, self.output)
        self.events.append(("generate", material))
        destination.write_bytes(material.encode())
        return {0: material}

    def _accept(self, staging, materials, seed, expected, **kwargs):
        self.events.append(("accept", None))
        self.assertEqual(materials, list(self.materials))
        self.assertEqual(seed, self.seeds)
        self.assertEqual(expected, {name: {0: name} for name in self.materials})
        self.assertEqual(kwargs, {"report_dir": self.root / "validation_report",
                                  "validation_temperature_k": 600.0,
                                  "require_reference_thermodynamics": True,
                                  "require_ensemble_thermodynamics": True,
                                  "require_ensemble_vdos": True,
                                  "require_ensemble_xs": True})
        for name in self.materials:
            self.assertEqual((staging / f"{name}.h5").read_bytes(), name.encode())
            path = self.output / f"{name}.h5"
            if path.exists():
                self.assertEqual(path.read_bytes(), b"previous")

    def _inspect(self, path, material):
        self.assertEqual(path.parent, self.output)
        self.assertEqual(path.read_bytes(), material.encode())
        self.events.append(("catalogue", material))
        return {"n_samples": 1}

    def _report(self, root, performance):
        self.assertEqual(root, self.root / "performance_report")
        self.reports.append(performance)

    def _assert_staging_removed(self):
        self.assertFalse(list(self.output.glob(".tara-staging-*")))
        self.assertFalse(list(self.output.glob(".publication-recovery-*")))

    def _existing_publication(self):
        self.output.mkdir()
        previous = self.output / "graphite.h5"
        previous.write_bytes(b"previous")
        old_manifest = self.output / "manifest.json"
        old_manifest.write_bytes(b'{"materials": []}\n')
        return previous, old_manifest

    def test_manifest_only_bypasses_native_and_production_reports(self):
        self._invoke("--manifest-only")
        entry.require_backend.assert_not_called()
        entry._generate_dataset.assert_not_called()
        self.assertFalse(self.events)
        self.assertFalse(self.reports)
        self.assertEqual(json.loads((self.output / "manifest.json").read_text()), {"materials": []})

    def test_input_check_keeps_readiness_and_generation_separate(self):
        self._invoke("--check-inputs")
        self.backend.check_generation_api.assert_called_once_with()
        self.backend.check_environment.assert_not_called()
        self.assertEqual(self.backend.check_sampling_configuration.call_count, 2)
        self.assertEqual(entry._load_validated_reference.call_count, 2)
        entry._check_generation_readiness.assert_not_called()
        entry._generate_dataset.assert_not_called()
        entry.validate_all.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.reports)

    def test_production_preserves_order_seeds_and_stage_counts(self):
        self._invoke("--validation-temperature-k", "600")
        self.assertEqual(self.events, [("preflight", name) for name in self.materials]
                         + [("generate", name) for name in self.materials]
                         + [("accept", None)]
                         + [("catalogue", name) for name in sorted(self.materials)])
        self.backend.check_environment.assert_called_once_with({".ncmat"})
        self.assertEqual(len(self.reports), 1)
        run, = self.reports
        self.assertTrue(run.production and run.published)
        self.assertIsNone(run.error)
        self.assertEqual(run.calls, {"acceptance_all": 1, "publication": 1, "run_total": 1})
        self.assertEqual(tuple(run.materials), self.materials)
        for metrics in run.materials.values():
            self.assertEqual(metrics.calls, {"configuration": 1, "reference_preflight": 1,
                                             "generation_total": 1})
            self.assertGreater(metrics.staged_hdf5_bytes, 0)
        self.assertEqual([item["material_id"] for item in
                          json.loads((self.output / "manifest.json").read_text())["materials"]],
                         sorted(self.materials))
        self._assert_staging_removed()

    def test_late_preflight_failure_blocks_every_generation(self):
        entry._check_generation_readiness.side_effect = [None, RuntimeError("late preflight")]
        with self.assertRaises(SystemExit) as failure:
            self._invoke()
        self.assertEqual(failure.exception.code, 2)
        self.assertFalse(self.output.exists())
        entry._generate_dataset.assert_not_called()
        entry.validate_all.assert_not_called()
        run, = self.reports
        self.assertFalse(run.published)
        self.assertEqual(run.error, "RuntimeError: late preflight")
        self.assertEqual(run.materials["beryllium"].failed_calls, {"reference_preflight": 1})

    def test_acceptance_failure_keeps_previous_publication(self):
        previous, old_manifest = self._existing_publication()
        entry.validate_all.side_effect = RuntimeError("acceptance failure")
        with self.assertRaisesRegex(RuntimeError, "acceptance failure"):
            self._invoke("--validation-temperature-k", "600")
        self.assertEqual(previous.read_bytes(), b"previous")
        self.assertEqual(old_manifest.read_bytes(), b'{"materials": []}\n')
        self.assertFalse((self.output / "beryllium.h5").exists())
        manifest._dataset_summary.assert_not_called()
        run, = self.reports
        self.assertFalse(run.published)
        self.assertEqual(run.error, "RuntimeError: acceptance failure")
        self.assertEqual(run.failed_calls, {"acceptance_all": 1, "run_total": 1})
        self._assert_staging_removed()

    def test_catalogue_failure_rolls_back_both_datasets(self):
        previous, old_manifest = self._existing_publication()
        manifest._dataset_summary.side_effect = RuntimeError("catalogue failure")
        with self.assertRaisesRegex(RuntimeError, "catalogue failure"):
            self._invoke("--validation-temperature-k", "600")
        self.assertEqual(previous.read_bytes(), b"previous")
        self.assertEqual(old_manifest.read_bytes(), b'{"materials": []}\n')
        self.assertFalse((self.output / "beryllium.h5").exists())
        run, = self.reports
        self.assertFalse(run.published)
        self.assertEqual(run.error, "RuntimeError: catalogue failure")
        self.assertEqual(run.failed_calls, {"publication": 1, "run_total": 1})
        self._assert_staging_removed()
