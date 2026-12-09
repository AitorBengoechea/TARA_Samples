"""Exercise the strict public-transfer gate on real, synthetic schema-6 HDF5."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tables

from dataset_generation import SCHEMA_VERSION
from dataset_generation.analysis.duplicate_descriptors import (
    VALIDATION_TEMPERATURE_K, RELATIVE_TOLERANCE, MSD_MASS_AMU, PROPERTY_NAMES,
)
from dataset_generation.analysis.ensemble_statistics import summarize_ensemble, histogram_ensemble
from dataset_generation.persistence.ensemble_thermodynamics import write_ensemble_thermodynamics
from dataset_generation.persistence.inspection import inspect_dataset
from dataset_generation.persistence.json_arrays import decode_json_array, write_json_array
from dataset_generation.persistence.publication_validation import validate_publication_dataset
from dataset_generation.persistence.reference_thermodynamics import write_reference_thermodynamics
from tests.generator_tests.fixtures.compact import make_file
from tests.generator_tests.fixtures.thermodynamics import result_fixture


class PublicationValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "graphite.h5"
        make_file(self.path, ("ncrystal",), n_samples=4)

    def metadata(self, **updates):
        with tables.open_file(self.path, "a") as info:
            meta = json.loads(info.root._v_attrs.metadata_json)
            meta.update(updates)
            info.root._v_attrs.metadata_json = json.dumps(meta)

    def complete(self):
        """Use production writers and retain provenance from a synthetic run."""
        reference = result_fixture()
        reference["tara_version"] = "1.1.16"
        refs = np.r_[reference["temperature_independent"]["values"],
                     np.ravel(reference["temperature_dependent"]["values"])]
        values = refs[None, :] * np.array([.98, .99, 1.01, 1.02])[:, None]
        hashes = {"core/fixture.py": "a" * 64, "input_output/fixture.py": "b" * 64}
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with tables.open_file(self.path, "a") as info:
            meta = json.loads(info.root._v_attrs.metadata_json)
            meta.pop("temperature_k")
            meta.update(temperature_model="fixed_vdos", evaluation_mode="stochastic",
                        spectra_storage="tara_reference_and_original_multipliers",
                        generator_version="0.6.1", generator_commit="c" * 64,
                        generator_sha256="d" * 64, tara_version="1.1.16", tara_commit="e" * 40,
                        tara_python_source_sha256=digest, source_sha256="0" * 64,
                        random_seed=42, sampling_configuration={"type": "default"},
                        has_reference_thermodynamics=True, has_ensemble_thermodynamics=True,
                        thermodynamic_validation=dict(
                            temperature_k=VALIDATION_TEMPERATURE_K, relative_tolerance=RELATIVE_TOLERANCE,
                            properties=list(PROPERTY_NAMES), msd_mass_amu=MSD_MASS_AMU,
                            equality="symmetric_relative", policy="keep_first_no_replacement",
                            includes_reference=True, candidate_samples=4, accepted_samples=4,
                            rejected_duplicates=0), acceptance_sample_ids={"ncrystal": 1})
            config = decode_json_array(info.root.samples.case_000001.config_json[:])
            write_json_array(info, info.root, "candidate_cases_json", [dict(
                configuration=config, accepted_samples=4, stored_case_id=1)])
            write_json_array(info, info.root, "tara_source_manifest_json", hashes)
            write_reference_thermodynamics(info, reference)
            write_ensemble_thermodynamics(info, summarize_ensemble(values, refs),
                                          histogram_ensemble(values, refs), accepted_samples=4)
            info.root._v_attrs.metadata_json = json.dumps(meta)

    def assert_rejected_read_only(self, pattern):
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, pattern):
            validate_publication_dataset(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_older_schema_rejected(self):
        with tables.open_file(self.path, "a") as info:
            info.root._v_attrs.schema_version = SCHEMA_VERSION - 1
        self.assert_rejected_read_only(f"schema version {SCHEMA_VERSION}")

    def test_historical_schema6_remains_readable_but_not_publishable(self):
        before = self.path.read_bytes()
        self.assertEqual(inspect_dataset(self.path, "graphite")["n_samples"], 4)
        self.assert_rejected_read_only("fixed-VDOS solid production dataset")
        self.assertEqual(self.path.read_bytes(), before)

    def test_complete_current_file_passes_without_rewrite(self):
        self.complete()
        before = self.path.read_bytes()
        self.assertEqual(validate_publication_dataset(self.path),
                         {"material_id": "graphite", **inspect_dataset(self.path, "graphite")})
        self.assertEqual(self.path.read_bytes(), before)

    def test_missing_characterization_flags_rejected(self):
        self.complete()
        for field in ("has_reference_thermodynamics", "has_ensemble_thermodynamics"):
            with self.subTest(field=field):
                self.metadata(**{field: False})
                self.assert_rejected_read_only("thermodynamics metadata flag")
                self.metadata(**{field: True})

    def test_missing_reference_group_rejected(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            info.remove_node("/reference/thermodynamics", recursive=True)
        self.assert_rejected_read_only("reference thermodynamics group")

    def test_missing_ensemble_group_rejected(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            info.remove_node("/ensemble/thermodynamics", recursive=True)
        self.assert_rejected_read_only("ensemble thermodynamics group")

    def test_population_and_histogram_corruption_rejected(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            info.root.ensemble.thermodynamics._v_attrs.accepted_samples = 3
        self.assert_rejected_read_only("population mismatch")
        with tables.open_file(self.path, "a") as info:
            ensemble = info.root.ensemble.thermodynamics
            ensemble._v_attrs.accepted_samples = 4
            counts = ensemble.temperature_independent.zero_point_energy.histogram.counts
            counts[0] += 1
        self.assert_rejected_read_only("[Hh]istogram")

    def test_reference_unit_corruption_rejected(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            info.root.reference.thermodynamics.temperature_independent.zero_point_energy._v_attrs.unit = "eV"
        self.assert_rejected_read_only("Invalid reference thermodynamics dataset")

    def test_missing_or_inconsistent_provenance_rejected(self):
        self.complete()
        self.metadata(tara_commit=None)
        self.assert_rejected_read_only("TARA commit provenance")
        self.metadata(tara_commit="e" * 40, tara_version="another-version")
        self.assert_rejected_read_only("TARA version differs")
        self.metadata(tara_version="1.1.16", tara_python_source_sha256="f" * 64)
        self.assert_rejected_read_only("source manifest fingerprint mismatch")

    def test_duplicate_validation_policy_required(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            meta = json.loads(info.root._v_attrs.metadata_json)
            meta["thermodynamic_validation"]["policy"] = "different-policy"
            info.root._v_attrs.metadata_json = json.dumps(meta)
        self.assert_rejected_read_only("duplicate-validation provenance")

    def test_interior_sample_id_and_multiplier_checks(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            block = info.root.samples.case_000001.block_000000
            block.sample_id[1] = 3
        self.assert_rejected_read_only("Invalid stochastic sample ID")
        with tables.open_file(self.path, "a") as info:
            block = info.root.samples.case_000001.block_000000
            block.sample_id[1] = 2
            block.spatial_multipliers[1, 0] = 1.01
        self.assert_rejected_read_only("Invalid stochastic multiplier")

    def test_cli_reports_failure_and_success(self):
        command = [sys.executable, "-m", "dataset_generation.persistence.publication_validation", str(self.path)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Publication validation FAILED", result.stderr)
        self.complete()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Publication storage PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
