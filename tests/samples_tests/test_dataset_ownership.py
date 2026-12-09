"""The selection layer must depend on published data access, not export."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tables

from tara_samples import dataset
from tara_samples.selection import selection_plan, statistical_selection, thermodynamic_scan


class DatasetOwnershipTests(unittest.TestCase):
    def test_selection_does_not_import_export(self):
        root = str(Path(__file__).resolve().parents[2])
        probe = """
import sys
sys.path.insert(0, sys.argv[1])
from tara_samples.selection import thermodynamic_scan, selection_plan, statistical_selection
assert not any(name.startswith('tara_samples.export') for name in sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", probe, root], check=True)

    def test_statistical_plan_binds_data_through_lower_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.h5"
            metadata = {"material": "fixture", "state": "solid", "temperature_model": "fixed_vdos",
                        "n_samples": 3}
            with tables.open_file(path, "w") as h:
                h.root._v_attrs.schema_version = 6
                h.root._v_attrs.dataset_id = "fixture-id"
                h.root._v_attrs.metadata_json = json.dumps(metadata)
                recon = h.create_group("/", "reconstruction")
                njoy = h.create_group(recon, "njoy")
                h.create_array(njoy, "parameters_json", [123, 125])
            policy = {"method": "ensemble_statistical", "dataset_id": "fixture-id",
                      "requested_count": 2, "candidate_count": 3, "first_sample_id": 1,
                      "inlier_count": 3, "temperature_k": 293.6, "seed": 42,
                      "properties": thermodynamic_scan.QUALIFICATION_PROPERTIES}
            result = statistical_selection.StatisticalSelection(
                selected_ids=(1, 3), inlier_mask=np.ones(3, dtype=bool),
                policy=policy, timings={},
            )
            with (patch.object(dataset, "_dataset_path", return_value=path),
                  patch.object(thermodynamic_scan, "ThermodynamicScan") as scan,
                  patch.object(statistical_selection, "select_from_scan", return_value=result) as select):
                plan = selection_plan.build_statistical_plan("fixture", 293.6, 2, 42, backend="njoy", n_jobs=1)
                scan.assert_called_once_with(path, 293.6, thermodynamic_scan.QUALIFICATION_PROPERTIES, 3, n_jobs=1)
                select.assert_called_once_with(scan.return_value, 2, seed=42, characterize=True)
                self.assertIsNone(selection_plan.report_data(plan))
                self.assertEqual(plan["sample_ids"], [1, 3])
                self.assertEqual(plan["dataset_sha256"], dataset._sha256(path))
                self.assertEqual(plan["selection_plan_sha256"], selection_plan._digest(plan))
                selection_plan.validate_statistical_plan(plan, "fixture-id", 3)

                def change_dataset(*args, **kwargs):
                    path.write_bytes(b"changed")
                    return result
                select.side_effect = change_dataset
                with self.assertRaisesRegex(ValueError, "dataset changed during statistical selection"):
                    selection_plan.build_statistical_plan("fixture", 293.6, 2, 42, backend="njoy", n_jobs=1)
