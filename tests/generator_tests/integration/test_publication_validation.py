"""Exercise the strict public-transfer gate on real, synthetic schema-6 HDF5."""
import hashlib
import json
import shutil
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
from dataset_generation.persistence.ensemble_vdos import write_ensemble_vdos
from dataset_generation.persistence.ensemble_cross_sections import write_ensemble_xs
from tests.generator_tests.fixtures.cross_sections import xs_summary
from dataset_generation.persistence.inspection import inspect_dataset
from dataset_generation.persistence.json_arrays import decode_json_array, write_json_array
from dataset_generation.persistence.publication_validation import validate_publication_dataset
from dataset_generation.persistence.reference_thermodynamics import write_reference_thermodynamics
from tests.generator_tests.fixtures.compact import make_file
from tests.generator_tests.fixtures.thermodynamics import result_fixture
from tools.check_material_publication import check_collection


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
                        has_ensemble_vdos=True, has_ensemble_cross_sections=True,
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
            x, y = info.root.reference.energy_ev[:], info.root.reference.density_per_ev[:]
            write_ensemble_vdos(info, dict(energy_ev=x, mean_per_ev=y, std_per_ev=np.zeros_like(y),
                                          min_per_ev=y, max_per_ev=y), accepted_samples=4)
            write_ensemble_xs(info, xs_summary(meta), accepted_samples=4, metadata=meta)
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

    def test_missing_vdos_rejected_for_publication_but_legacy_readable(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            info.remove_node("/ensemble/vdos", recursive=True)
        self.assert_rejected_read_only("VDOS metadata flag or group")
        self.metadata(has_ensemble_vdos=False)
        self.assertEqual(inspect_dataset(self.path, "graphite")["n_samples"], 4)
        self.assert_rejected_read_only("Missing required ensemble VDOS group")

    def test_missing_xs_rejected_for_publication_but_legacy_readable(self):
        self.complete()
        with tables.open_file(self.path, "a") as info:
            info.remove_node("/ensemble/cross_sections", recursive=True)
        self.assert_rejected_read_only("XS metadata flag or group")
        self.metadata(has_ensemble_cross_sections=False)
        self.assertEqual(inspect_dataset(self.path, "graphite")["n_samples"], 4)
        self.assert_rejected_read_only("Missing required ensemble XS group")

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


    def collection(self):
        """Set up a real Git baseline containing an unchanged historical file."""
        root = self.path.parent
        materials = root / "materials"
        materials.mkdir()
        self.path = self.path.rename(materials / self.path.name)
        self.manifest = materials / "manifest.json"
        self.refresh_catalogue()
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        self.git(root, "add", "-f", "--", "materials/")
        self.git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                 "commit", "-qm", "Historical public dataset")
        return root, self.git(root, "rev-parse", "HEAD").strip()

    @staticmethod
    def git(root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True)

    def refresh_catalogue(self):
        entries = [{"material_id": path.stem, **inspect_dataset(path, path.stem)}
                   for path in sorted(self.path.parent.glob("*.h5"))]
        self.manifest.write_text(json.dumps({"materials": entries}), encoding="utf-8")

    def test_collection_unchanged_legacy_is_read_only(self):
        root, base = self.collection()
        before = self.path.read_bytes(), self.manifest.read_bytes()
        self.assertEqual(check_collection(root, base=base), {"graphite": "catalogue"})
        self.assertEqual(check_collection(root), {"graphite": "catalogue"})
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)
        self.assertEqual(self.git(root, "status", "--porcelain"), "")

    def test_collection_changed_legacy_rejected_even_without_commit(self):
        root, base = self.collection()
        self.metadata(generator_version="old")
        # The catalogue fields are unchanged; actual file bytes must still be checked.
        with self.assertRaisesRegex(ValueError, "fixed-VDOS solid production dataset"):
            check_collection(root, base=base)

    def test_collection_current_replacement_passes_and_preserves_bytes(self):
        root, base = self.collection()
        self.complete()
        self.refresh_catalogue()
        before = self.path.read_bytes(), self.manifest.read_bytes()
        self.assertEqual(check_collection(root, base=base), {"graphite": "publication"})
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)

    def test_collection_current_new_file_and_unchanged_legacy(self):
        root, base = self.collection()
        self.path = self.path.with_name("beryllium.h5")
        make_file(self.path, ("ncrystal",), n_samples=4)
        self.complete()
        self.refresh_catalogue()
        self.assertEqual(check_collection(root, base=base),
                         {"graphite": "catalogue", "beryllium": "publication"})

    def test_collection_new_old_schema_rejected(self):
        root, base = self.collection()
        self.path = self.path.with_name("beryllium.h5")
        make_file(self.path, ("ncrystal",), n_samples=4)
        self.refresh_catalogue()
        with tables.open_file(self.path, "a") as info:
            info.root._v_attrs.schema_version = SCHEMA_VERSION - 1
        with self.assertRaisesRegex(ValueError, "beryllium.h5: Expected HDF5 schema version"):
            check_collection(root, base=base)

    def test_collection_incomplete_new_file_rejected(self):
        root, base = self.collection()
        self.path = self.path.with_name("beryllium.h5")
        make_file(self.path, ("ncrystal",), n_samples=4)
        self.refresh_catalogue()
        with self.assertRaisesRegex(ValueError, "beryllium.h5: New publication requires"):
            check_collection(root, base=base)

    def test_collection_unlisted_file_rejected(self):
        root, base = self.collection()
        make_file(self.path.with_name("unlisted.h5"), ("ncrystal",))
        with self.assertRaisesRegex(ValueError, "unlisted HDF5=.*unlisted"):
            check_collection(root, base=base)

    def test_collection_missing_file_and_complete_removal(self):
        root, base = self.collection()
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "missing HDF5=.*graphite"):
            check_collection(root, base=base)
        self.refresh_catalogue()
        self.assertEqual(check_collection(root, base=base), {})

    def test_collection_manifest_mismatch_and_duplicate_rejected(self):
        root, base = self.collection()
        entry = json.loads(self.manifest.read_text())["materials"][0]
        for field, value in (("n_samples", 99), ("has_reference", 1), ("extra", True)):
            with self.subTest(field=field):
                self.manifest.write_text(json.dumps({"materials": [dict(entry, **{field: value})]}))
                with self.assertRaisesRegex(ValueError, f"Manifest differs from HDF5: {field}"):
                    check_collection(root, base=base)
        self.manifest.write_text(json.dumps({"materials": [entry, dict(entry, material_id="Graphite")]}))
        with self.assertRaisesRegex(ValueError, "Conflicting material identifier"):
            check_collection(root, base=base)

    def test_collection_nested_hidden_and_linked_data_rejected(self):
        root, base = self.collection()
        materials = self.path.parent
        nested = materials / "nested"
        nested.mkdir()
        for candidate in (nested / "extra.h5", materials / ".hidden.h5", materials / "extra.H5"):
            with self.subTest(candidate=candidate):
                shutil.copyfile(self.path, candidate)
                with self.assertRaisesRegex(ValueError, "regular, direct public .h5 file"):
                    check_collection(root, base=base)
                candidate.unlink()
        link = materials / "alias.h5"
        link.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, "Symbolic link in public materials"):
            check_collection(root, base=base)
        link.unlink()
        self.manifest.unlink()
        self.manifest.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, "Symbolic link in public materials"):
            check_collection(root, base=base)

    def test_collection_rename_does_not_inherit_historical_exception(self):
        root, base = self.collection()
        self.path = self.path.rename(self.path.with_name("renamed.h5"))
        self.metadata(material="renamed")
        self.refresh_catalogue()
        with self.assertRaisesRegex(ValueError, "renamed.h5: New publication requires"):
            check_collection(root, base=base)

    def test_collection_invalid_baseline_fails_closed(self):
        root, base = self.collection()
        for invalid in ("HEAD", "", "0" * len(base), "f" * len(base)):
            with self.subTest(baseline=invalid), self.assertRaises(ValueError):
                check_collection(root, base=invalid)

    def test_replacement_regenerates_documentation_from_real_stored_values(self):
        from base64 import b64encode
        from tools import update_material_documentation as documentation
        from tools.update_materials_readme import CATALOGUE_TEMPLATE, render_readme
        from xml.etree import ElementTree

        # Extend the compact synthetic fixture with the documented case fields
        # consumed by the renderer. All characterization uses real HDF5 writers.
        with tables.open_file(self.path, "a") as info:
            rows = info.root.case_index[:]
            enriched = np.empty(rows.shape, dtype=rows.dtype.descr + [("n_domains", "i8"), ("freeze_origin", "?")])
            for field in rows.dtype.names:
                enriched[field] = rows[field]
            enriched["n_domains"] = 1
            enriched["freeze_origin"] = True
            info.remove_node("/case_index")
            info.create_table("/", "case_index", obj=enriched)
            group = info.root.samples.case_000001
            generation = decode_json_array(group.generation_json[:])
            generation.update(max_energy_shift_mev=5., max_amplitude_shift_pct=5., freeze_origin=True)
            info.remove_node(group, "generation_json")
            write_json_array(info, group, "generation_json", generation)
        root, base = self.collection()
        (root / "docs").mkdir()
        documentation.generate(root)
        page = root / "docs/materials/graphite.md"
        old = page.read_text()
        self.assertIn("does not contain physical reference or ensemble thermodynamic summaries", old)
        self.complete()
        self.refresh_catalogue()
        before = self.path.read_bytes(), self.manifest.read_bytes()
        self.assertEqual(check_collection(root, base=base), {"graphite": "publication"})
        with self.assertRaisesRegex(ValueError, "documentation is stale"):
            documentation.generate(root, check=True)
        self.assertEqual(page.read_text(), old)
        outputs = documentation.generate(root)
        self.assertEqual(documentation.generate(root, check=True), outputs)
        self.assertFalse(page.exists())
        updated = (root / "docs/materials/graphite.html").read_text()
        self.assertIn("Harmonic characterization", updated)
        self.assertIn("All 4 accepted stochastic spectra", updated)
        self.assertIn("SD [%]", updated)
        self.assertNotIn("does not contain physical reference or ensemble thermodynamic summaries", updated)
        self.assertNotIn("No stored physical thermodynamic summaries are available", updated)
        self.assertTrue((root / "docs/materials/graphite.html").is_file())
        figures = root / "docs/materials/figures/graphite"
        # The complete publication now contains two VDOS and eight XS figures.
        expected_figures = {"reference_vdos.svg", "ensemble_vdos.svg"}
        for index, temperature in enumerate((293.6, 600., 900., 1200.)):
            self.assertIn(f'id="xs-temperature-{index}"', updated)
            self.assertIn(f"<summary>{temperature:g} K</summary>", updated)
            for channel in ("total", "inelastic"):
                expected_figures.add(f"ensemble_xs_{channel}_t_{index:04d}.svg")
        self.assertIn("Approximate cross-section variability", updated)
        self.assertEqual(updated.count("data:image/svg+xml;base64,"), 10)
        self.assertEqual({p.name for p in figures.glob("*.svg")}, expected_figures)
        for name in sorted(expected_figures):
            with self.subTest(figure=name):
                raw = (figures / name).read_bytes()
                self.assertEqual(ElementTree.fromstring(raw).tag,
                                 "{http://www.w3.org/2000/svg}svg")
                self.assertIn("data:image/svg+xml;base64," + b64encode(raw).decode("ascii"),
                              updated)
        self.assertIn("Energy-resolved VDOS characterization</summary>", updated)
        self.assertIn("not percentile intervals", updated)
        self.assertNotIn("Distributions at", updated)
        obsolete_figures = ("cv_distribution.svg", "entropy_distribution.svg",
                            "internal_energy_distribution.svg", "msd_distribution.svg",
                            "cv_temperature.svg", "msd_temperature.svg")
        for name in obsolete_figures:
            self.assertFalse((figures / name).exists())
            (figures / name).write_text(documentation.MARKER + "\nobsolete figure")
        with self.assertRaisesRegex(ValueError, "documentation is stale"):
            documentation.generate(root, check=True)
        self.assertTrue(all((figures / name).exists() for name in obsolete_figures))
        documentation.generate(root)
        self.assertTrue(all(not (figures / name).exists() for name in obsolete_figures))
        self.assertEqual({p.name for p in figures.glob("*.svg")}, expected_figures)
        documentation.generate(root, check=True)
        catalogue = render_readme(CATALOGUE_TEMPLATE, json.loads(before[1])["materials"])
        self.assertIn("[Graphite](https://aitorbengoechea.github.io/TARA_Samples/materials/graphite.html)", catalogue)
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)

    def test_collection_catalogue_only_still_checks_schema(self):
        root, _ = self.collection()
        with tables.open_file(self.path, "a") as info:
            info.root._v_attrs.schema_version = SCHEMA_VERSION - 1
        with self.assertRaisesRegex(ValueError, "Expected HDF5 schema version"):
            check_collection(root)


if __name__ == "__main__":
    unittest.main()
