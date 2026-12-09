"""Verify the generator's early settings and native readiness checks."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import importlib.util
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dataset_generation import create_dataset as entry
from dataset_generation import dataset_parameters as config
from dataset_generation import sampling_parameters as sampling
from dataset_generation.backends import tara as tara_backend


class ProductionPreflightTests(unittest.TestCase):
    """Keep settings and preparation failures ahead of publication and sampling."""

    def setUp(self):
        """Create two lightweight source directories and an absent output root."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sources = self.root / "source_materials"
        self.output = self.root / "materials"
        self.graphite = self._material("graphite")
        self.water = self._material("water")
        settings = patch.multiple(
            config, DATASET_ROOT=self.root, SOURCE_MATERIALS_ROOT=self.sources,
            MATERIALS_ROOT=self.output, MATERIAL_PARAMETERS={}, SELECTED_MATERIALS=("graphite", "water"),
            create=True,
        )
        settings.start()
        self.addCleanup(settings.stop)

    def _material(self, name):
        """Write a synthetic source and its valid material configuration."""
        folder = self.sources / name
        folder.mkdir(parents=True)
        (folder / "reference.ncmat").write_text("fixture")
        (folder / "material.toml").write_text(
            '[material]\nmaterial_state = "solid"\natom_label = "C"\n'
            'nuclear_data_library = "fixture-library"\nreference_format = "ncmat"\n')
        return folder

    def test_equivalent_global_and_toml_sampling(self):
        """Preserve equivalent effective settings and ordered manual ranges with gaps."""
        material_config = self.water / "material.toml"
        with material_config.open("a") as stream:
            stream.write(
                '\n[sampling]\nn_samples = 12\nfreeze_origin = [true, false]\n'
                'max_energy_shift_mev = 2.0\ngrid_partition_method = "manual"\n'
                'manual_energy_ranges = [[0.0, 0.01], [0.02, 0.03]]\n'
                '[sampling_provenance]\nbasis = "experimental_information"\n'
                'scientific_justification = "fixture evidence"\n')
        with patch.object(sampling, "RANDOM_SEED", 42):
            with patch.multiple(sampling, N_SAMPLES=12, FREEZE_ORIGIN=(True, False),
                                MAX_ENERGY_SHIFT_MEV=2., GRID_PARTITION_METHOD="manual",
                                MANUAL_ENERGY_RANGES=[(0., .01), (.02, .03)]):
                global_settings = entry._settings("graphite", entry._material_templates("graphite"))
            toml_settings = entry._settings("water", entry._material_templates("water"))
        for settings in (global_settings, toml_settings):
            entry._validate_run_options(settings)
        self.assertEqual(replace(global_settings, sampling_configuration=None),
                         replace(toml_settings, sampling_configuration=None))
        self.assertEqual(toml_settings.manual_energy_ranges, [(0., .01), (.02, .03)])
        self.assertNotEqual(global_settings.sampling_configuration, toml_settings.sampling_configuration)

    def test_invalid_effective_options_fail_before_native_preflight(self):
        """Reject invalid inherited settings with a CLI error before engine access."""
        invalid = (
            ("MAX_ENERGY_SHIFT_MEV", -1, "max_energy_shift_mev"),
            ("MAX_AMPLITUDE_SHIFT_PCT", float("nan"), "max_amplitude_shift_pct"),
            ("FREEZE_ORIGIN", [True, True], "freeze_origin"),
            ("HDF5_CHUNK_ROWS", 0, "HDF5_CHUNK_ROWS"),
            ("MAX_BATCH_MATRIX_MIB", True, "MAX_BATCH_MATRIX_MIB"),
            ("MAX_BATCH_MATRIX_MIB", float("nan"), "MAX_BATCH_MATRIX_MIB"),
            ("AMPLITUDE_METHOD", "invalid", "amplitude or spatial method"),
            ("FAST_AMPLITUDE_CONFIG", 1, "fast_amplitude_config"),
        )
        for name, value, message in invalid:
            with (self.subTest(setting=name, value=value),
                  patch.object(sampling, name, value),
                  patch.object(entry, "require_backend") as backend,
                  patch.object(sys, "argv", ["create_dataset.py", "--check-inputs"]),
                  redirect_stderr(StringIO()) as errors,
                  self.assertRaises(SystemExit) as failure):
                entry.main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn(message, errors.getvalue())
            self.assertNotIn("Traceback", errors.getvalue())
            backend.assert_not_called()
            self.assertFalse(self.output.exists())

    @unittest.skipUnless(importlib.util.find_spec("core"), "Native TARA is not installed")
    def test_dispatcher_reports_native_configuration_error_before_loading_reference(self):
        """Use TARA's config validation for native sampling choices."""
        with (patch.object(sampling, "SAMPLING_METHOD", "invalid"),
              patch.object(entry, "_load_validated_reference") as load,
              patch.object(sys, "argv", ["create_dataset.py", "--check-inputs"]),
              redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure):
            entry.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Invalid TARA sampling configuration: sampling_method", errors.getvalue())
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(shutil.which("bash"), "Bash is required for the dispatcher")
    def test_dispatcher_stops_before_sbatch_when_settings_invalid(self):
        """Run the existing dispatcher with invalid settings and a stub sbatch."""
        repo = Path(__file__).resolve().parents[3]
        wrapper_dir = self.root / "hpc"
        wrapper_dir.mkdir()
        dispatcher = wrapper_dir / "dispatch_manual.sh"
        shutil.copyfile(repo / "hpc/dispatch_manual.sh", dispatcher)
        package = self.root / "dataset_generation"
        shutil.copytree(repo / "dataset_generation", package, ignore=shutil.ignore_patterns("__pycache__"))
        (package / "create_dataset.py").write_text(
            "from pathlib import Path\n"
            "from dataset_generation import dataset_parameters as config\n"
            "from dataset_generation import sampling_parameters as sampling\n"
            "from dataset_generation.workflow.production import main\n"
            "config.SOURCE_MATERIALS_ROOT = Path('source_materials')\n"
            "config.PUBLIC_MATERIALS_ROOT = Path('public_materials')\n"
            "config.MATERIALS_ROOT = Path('materials')\n"
            "sampling.HDF5_CHUNK_ROWS = 0\n"
            "main()\n")
        sbatch = self.root / "sbatch"
        sbatch.write_text("#!/bin/sh\ntouch sbatch-called\n")
        sbatch.chmod(0o700)
        env = dict(os.environ, PATH=os.pathsep.join((str(self.root), os.environ.get("PATH", ""))),
                   PYTHONPATH=str(repo), TARA_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(["bash", str(dispatcher)], cwd=self.root, env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("HDF5_CHUNK_ROWS", result.stderr)
        self.assertFalse((self.root / "sbatch-called").exists())
        self.assertFalse((wrapper_dir / "slurm_logs").exists())
        self.assertFalse(self.output.exists())

    def test_missing_physical_thermodynamics_capability_blocks_production(self):
        """Fail at the existing thermodynamics gate before preparing references."""
        from dataset_generation.analysis import physical_thermodynamics

        with (patch.object(physical_thermodynamics, "_tara_thermodynamics",
                           side_effect=RuntimeError("unaudited thermodynamics runtime")) as capability,
              patch.object(tara_backend, "check_generation_api"),
              patch.object(entry, "_load_validated_reference") as load,
              patch.object(entry, "_generate_dataset") as generate,
              patch.object(sys, "argv", ["create_dataset.py"]),
              redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure):
            entry.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("unaudited thermodynamics runtime", errors.getvalue())
        capability.assert_called_once_with()
        load.assert_not_called()
        generate.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_bad_later_auxiliary_case_or_batch_blocks_all_sampling(self):
        """Do not generate the first material if a later readiness check fails."""
        (self.water / "aux.leapr").write_text("fixture")
        with (self.water / "material.toml").open("a") as stream:
            stream.write('\n[material.source_libraries]\nleapr = "fixture-library"\n')
        for step, error in (("auxiliary", ValueError("invalid auxiliary source")),
                            ("case", ValueError("too few samples for the case plan")),
                            ("batch", MemoryError("batch exceeds the allocation guard"))):
            def reconstruction(settings, templates):
                """Resolve the selected and auxiliary inputs for the fixture."""
                if step == "auxiliary" and ".leapr" in templates:
                    raise error
                return {"ncrystal": {}}

            def plan(settings, reference):
                """Return a case or reject the second material's plan."""
                if step == "case" and reference == "water":
                    raise error
                return (reference,)

            def check_batch(settings, reference, case):
                """Reject the second material's estimated batch if requested."""
                if step == "batch" and reference == "water":
                    raise error

            batch_guard = Mock(side_effect=check_batch)
            modules = {
                "dataset_generation.analysis.reference_calculation": SimpleNamespace(
                    resolve_reference_mass=Mock(return_value=(12., "fixture"))),
                "dataset_generation.sampling_engine.cases": SimpleNamespace(
                    sampling_cases=plan, check_batch_matrix_limit=batch_guard),
            }
            with (self.subTest(step=step), patch.dict(sys.modules, modules),
                  patch.object(entry, "require_backend"),
                  patch.object(entry, "extract_parameters", side_effect=reconstruction),
                  patch.object(entry, "_load_validated_reference",
                               side_effect=lambda settings, path: (path.parent.name, None, None)),
                  patch.object(entry, "_generate_dataset") as generate,
                  patch.object(sys, "argv", ["create_dataset.py"]),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors,
                  self.assertRaises(SystemExit) as failure):
                entry.main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn(str(error), errors.getvalue())
            self.assertEqual([call.args[1] for call in batch_guard.call_args_list],
                             ["graphite", "water"] if step == "batch" else ["graphite"])
            generate.assert_not_called()
            self.assertFalse(self.output.exists())
