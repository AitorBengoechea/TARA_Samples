"""Package entry point, configuration ownership and scheduler invocation."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from dataset_generation import dataset_parameters as config
from dataset_generation import sampling_parameters as sampling
from dataset_generation.workflow import material_inputs, production, settings

ROOT = Path(__file__).resolve().parents[3]
MODULE = "dataset_generation.create_dataset"


class GeneratorEntrypointTests(unittest.TestCase):
    def test_configuration_paths_and_singletons(self):
        self.assertEqual(config.DATASET_ROOT, ROOT)
        for attribute, directory in (("SOURCE_MATERIALS_ROOT", "source_materials"),
                                     ("PUBLIC_MATERIALS_ROOT", "materials"),
                                     ("MATERIALS_ROOT", "generated_materials")):
            self.assertEqual(getattr(config, attribute), ROOT / directory)
        for owner in (production, settings, material_inputs):
            self.assertIs(owner.dataset, config)
        for owner in (production, settings):
            self.assertIs(owner.sampling, sampling)
        for name in ("create_dataset.py", "dataset_parameters.py", "sampling_parameters.py"):
            self.assertTrue((ROOT / "dataset_generation" / name).is_file())
            self.assertFalse((ROOT / name).exists())

    def test_module_help(self):
        result = subprocess.run([sys.executable, "-E", "-s", "-B", "-m", MODULE, "--help"],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ("--check-inputs", "--manifest-only", "--validation-temperature-k",
                       "--stage-inputs", "--staged-inputs"):
            self.assertIn(option, result.stdout)

    def test_catalogue_entrypoint_uses_shared_configuration(self):
        # A fresh process avoids runpy warnings from the existing import alias.
        probe = """
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from unittest.mock import patch
from dataset_generation import dataset_parameters as config
with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / 'generated_materials'
    module = sys.argv[1]
    with patch.object(config, 'MATERIALS_ROOT', output), patch.object(sys, 'argv', [module, '--manifest-only']):
        runpy.run_module(module, run_name='__main__', alter_sys=True)
        manifest = output / 'manifest.json'
        assert json.loads(manifest.read_text()) == {'materials': []}
        shutil.copyfile(config.PUBLIC_MATERIALS_ROOT / 'graphite.h5', output / 'graphite.h5')
        runpy.run_module(module, run_name='__main__', alter_sys=True)
        assert json.loads(manifest.read_text())['materials'][0]['material_id'] == 'graphite'
"""
        result = subprocess.run([sys.executable, "-E", "-s", "-B", "-c", probe, MODULE],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_legacy_and_packaged_comparator_entrypoints(self):
        from tests.generator_tests.verify_refactor import generator_module
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Invalid generator checkout"):
                generator_module(legacy)
            (legacy / "create_dataset.py").touch()
            self.assertEqual(generator_module(legacy), "create_dataset")
            self.assertEqual(generator_module(ROOT), MODULE)


    def test_comparator_injects_identical_configuration_in_both_layouts(self):
        probe = """
from pathlib import Path
import sys
import tempfile
from tests.generator_tests import verify_refactor as verifier
with tempfile.TemporaryDirectory() as directory:
    code = Path(directory)
    packaged = sys.argv[1] == 'package'
    if packaged:
        package = code / 'dataset_generation'
        package.mkdir()
        (package / '__init__.py').touch()
        (package / 'create_dataset.py').touch()
    else:
        (code / 'create_dataset.py').touch()
    sys.path.insert(0, str(code))
    for name in ('dataset_parameters', 'sampling_parameters'):
        module = verifier.load_configuration(name, code)
        qualified = 'dataset_generation.' + name if packaged else name
        assert sys.modules[qualified] is module
        assert Path(module.__file__).resolve() == verifier.ROOT / 'dataset_generation' / (name + '.py')
        if packaged:
            assert getattr(sys.modules['dataset_generation'], name) is module
    verifier.check_checkout_imports(code)
"""
        for layout in ("legacy", "package"):
            with self.subTest(layout=layout):
                result = subprocess.run([sys.executable, "-E", "-s", "-B", "-c", probe, layout],
                                        cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(shutil.which("bash"), "Bash is required for the HPC launcher")
class HPCInvocationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.root = self.parent / "repository with spaces"
        hpc = self.root / "hpc"
        hpc.mkdir(parents=True)
        self.dispatcher = hpc / "dispatch_manual.sh"
        self.launcher = hpc / "launcher.sh"
        for path in (self.dispatcher, self.launcher):
            shutil.copyfile(ROOT / "hpc" / path.name, path)
        self.python_log = self.parent / "python.log"
        self.sbatch_log = self.parent / "sbatch.log"
        interpreter = self.parent / "scientific-python"
        interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$NUMBA_NUM_THREADS" "$@" > "$PYTHON_LOG"\nexit "${PYTHON_STATUS:-0}"\n')
        interpreter.chmod(0o700)
        sbatch = self.parent / "sbatch"
        sbatch.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$SBATCH_LOG"\nprintf "123;fixture\\n"\n')
        sbatch.chmod(0o700)
        self.env = dict(os.environ, PATH=str(self.parent) + os.pathsep + os.environ.get("PATH", ""),
                        TARA_PYTHON=str(interpreter), PYTHON_LOG=str(self.python_log),
                        SBATCH_LOG=str(self.sbatch_log), SLURM_CPUS_PER_TASK="7")
        self.env.pop("NUMBA_NUM_THREADS", None)

    def invoke(self, script, *args):
        return subprocess.run(["bash", str(script), *map(str, args)], cwd=self.parent,
                              env=self.env, capture_output=True, text=True, timeout=30)

    def test_dispatcher_resolves_root_and_submits_module(self):
        result = self.invoke(self.dispatcher)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = self.python_log.read_text().splitlines()
        self.assertEqual(command[:-1], [str(self.root), "", "-m", MODULE, "--check-inputs", "--stage-inputs"])
        stage = Path(command[-1])
        self.assertEqual(stage.name, "sources")
        self.assertEqual(stage.parent.parent, self.root / "hpc")
        self.assertTrue(stage.parent.name.startswith(".tara-inputs."))
        self.assertTrue((stage.parent / ".dispatch-owned").is_file())
        self.assertEqual(self.sbatch_log.read_text().splitlines()[-6:],
                         [str(self.launcher), str(self.root), "-m", MODULE, "--staged-inputs", str(stage)])
        stage.mkdir()
        (stage / "fixture").write_bytes(b"source")
        launched = self.invoke(self.launcher, self.root, "-m", MODULE, "--staged-inputs", stage)
        self.assertEqual(launched.returncode, 0, launched.stderr)
        self.assertFalse(stage.parent.exists())
        self.assertIn("--job-name=create_dataset", self.sbatch_log.read_text().splitlines())
        self.assertIn("job 123", result.stdout)

    def test_dispatcher_preserves_preflight_failure(self):
        self.env["PYTHON_STATUS"] = "2"
        result = self.invoke(self.dispatcher)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.sbatch_log.exists())
        self.assertFalse((self.root / "hpc/slurm_logs").exists())
        self.assertFalse(list((self.root / "hpc").glob(".tara-inputs.*")))

    def test_launcher_failure_cleans_owned_stage_but_preserves_user_stage(self):
        owned = self.root / "hpc/.tara-inputs.abc123"
        owned.mkdir()
        (owned / ".dispatch-owned").write_text("TARA_Samples dispatcher\n")
        (owned / "sources").mkdir()
        self.env["PYTHON_STATUS"] = "7"
        result = self.invoke(self.launcher, self.root, "-m", MODULE, "--staged-inputs", owned / "sources")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertFalse(owned.exists())
        user = self.root / "user-stage"
        user.mkdir()
        result = self.invoke(self.launcher, self.root, "-m", MODULE, "--staged-inputs", user)
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertTrue(user.exists())

    def test_launcher_module_and_historical_script_modes(self):
        result = self.invoke(self.launcher, self.root, "-m", MODULE, "--manifest-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.python_log.read_text().splitlines(),
                         [str(self.root), "7", "-m", MODULE, "--manifest-only"])
        (self.root / "other.py").touch()
        result = self.invoke(self.launcher, self.root, "other.py", "argument with spaces")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.python_log.read_text().splitlines(),
                         [str(self.root), "7", "other.py", "argument with spaces"])
        self.assertEqual(self.invoke(self.launcher, self.root, "-m").returncode, 2)
        self.assertEqual(self.invoke(self.launcher, self.root, "missing.py").returncode, 1)
