"""Structural regression checks for the package layout and shared-helper contracts."""
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import tables

from dataset_generation.persistence.json_arrays import write_json_array, decode_json_array
from tests.generator_tests.verify_refactor import compare_datasets, check_checkout_imports


class RefactorContractTests(unittest.TestCase):
    def test_no_flat_module_aliases_and_canonical_paths(self):
        import dataset_generation

        root = Path(dataset_generation.__file__).resolve().parent
        self.assertEqual({path.name for path in root.glob("*.py")},
                         {"__init__.py", "create_dataset.py", "dataset_parameters.py", "sampling_parameters.py"})
        for name in ("create_dataset.py", "dataset_parameters.py", "sampling_parameters.py"):
            self.assertFalse((root.parent / name).exists())
        pairs = {
            "characterization": "analysis.physical_thermodynamics",
            "duplicate_index": "sampling_engine.duplicate_index",
            "ensemble_property_store": "persistence.ensemble_property_store",
            "ensemble_statistics": "analysis.ensemble_statistics",
            "ensemble_thermodynamics": "analysis.ensemble_thermodynamics",
            "ensemble_thermodynamics_storage": "persistence.ensemble_thermodynamics",
            "manifest": "persistence.manifest",
            "material_catalog": "workflow.material_catalog",
            "performance": "reporting.performance",
            "performance_report": "reporting.performance_report",
            "provenance": "reporting.provenance",
            "publication": "persistence.publication",
            "reconstruction": "persistence.reconstruction",
            "reference": "backends.reference",
            "reference_thermodynamics": "persistence.reference_thermodynamics",
            "sampling": "sampling_engine.cases",
            "storage": "workflow.streaming",
            "tara_backend": "backends.tara",
            "thermodynamics": "analysis.duplicate_descriptors",
            "validation": "acceptance.scientific",
        }
        for old, new in pairs.items():
            with self.subTest(module=old):
                self.assertIsNone(importlib.util.find_spec("dataset_generation." + old))
                # Check the package layout without eagerly importing optional TARA modules.
                spec = importlib.util.find_spec("dataset_generation." + new)
                self.assertIsNotNone(spec)
                self.assertEqual(Path(spec.origin).resolve(), root / (new.replace(".", "/") + ".py"))
        self.assertIs(importlib.import_module("dataset_generation.create_dataset"),
                      importlib.import_module("dataset_generation.workflow.production"))

    def test_json_array_unchanged(self):
        value = {"z": [1, "é"], "a": False}
        with tempfile.TemporaryDirectory() as temp, tables.open_file(Path(temp) / "fixture.h5", "w") as h:
            write_json_array(h, h.root, "payload", value)
            expected = json.dumps(value, allow_nan=False, sort_keys=True).encode("utf-8")
            self.assertEqual(h.root.payload[:].tobytes(), expected)
            self.assertEqual(h.root.payload.dtype, np.dtype("uint8"))
            self.assertEqual(decode_json_array(h.root.payload[:]), value)
            with self.assertRaises(ValueError):
                write_json_array(h, h.root, "bad", {"x": float("nan")})

    def test_comparator_rejects_foreign_shared_source(self):
        root = Path(__file__).resolve().parents[3]
        wrong = SimpleNamespace(__file__=str(root.parent / "foreign/shared.py"))
        with patch.dict(sys.modules, {"tara_samples._shared.replay": wrong}):
            with self.assertRaisesRegex(RuntimeError, "outside the intended checkout"):
                check_checkout_imports(root)

    def test_equivalence_verifier_checks_ensemble_leaves_and_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a.h5", Path(temp) / "b.h5"
            for i, path in enumerate((a, b)):
                with tables.open_file(path, "w") as h:
                    h.root._v_attrs.dataset_id = f"fixture-{i}"
                    h.root._v_attrs.schema_version = 6
                    h.root._v_attrs.metadata_json = json.dumps(dict(n_samples=3, generator_sha256=str(i), generator_version="0.6.0"))
                    e = h.create_group("/", "ensemble")
                    t = h.create_group(e, "thermodynamics")
                    h.create_array(t, "counts", np.array([1, 2], dtype=np.int64))
                    h.create_array(t, "constant", np.asarray(np.nan))
            result = compare_datasets(a, b)
            self.assertEqual(result["ensemble_leaves"], 2)
            with tables.open_file(b, "a") as h:
                h.root.ensemble.thermodynamics.counts[0] = 2
            with self.assertRaises(AssertionError):
                compare_datasets(a, b)
            with tables.open_file(b, "a") as h:
                h.root.ensemble.thermodynamics.counts[0] = 1
                h.root._v_attrs.metadata_json = json.dumps(dict(n_samples=3, generator_sha256="1", generator_version="changed"))
            with self.assertRaisesRegex(RuntimeError, "provenance differs"):
                compare_datasets(a, b)
