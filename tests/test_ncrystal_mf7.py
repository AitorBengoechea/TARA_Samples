import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tara_samples.export import generate_sample_endf as pipeline
from tara_samples.export import ncrystal_mf7 as mf7


PARAMETERS = {
    "atom_label": "C", "fractions": {"C": 1}, "liquid": False,
    "sections": [{"tag": "DYNINFO", "records": [["element", "C"]], "sampled_vdos": True}],
}


class NCrystalWriterTests(unittest.TestCase):
    def test_incompatible_requests_fail_before_export(self):
        with self.assertRaisesRegex(ValueError, "native writer for NJOY"):
            pipeline._check_writer("njoy", "one_pass", None)
        with self.assertRaisesRegex(ValueError, "monoatomic solid"):
            mf7._template({**PARAMETERS, "liquid": True})
        with patch.dict(sys.modules, {
            "NCrystal": SimpleNamespace(__version__="4.4.7"),
            "endf_parserpy": SimpleNamespace(__version__=mf7.PARSER_VERSION),
        }):
            with self.assertRaisesRegex(ValueError, "Select --sample-writer native"):
                mf7.writer_runtime("one_pass")

    def test_failed_control_blocks_later_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []

            def export(sample_id, temperature, elastic_mode, source, work, writer, *, control=False):
                """Return a staged reference and fail the first stochastic control."""
                calls.append((sample_id, writer, control))
                if control:
                    raise ValueError("failed control")
                path = work / "staged.endf"
                path.touch()
                return path, {"encoded_temperature_k": temperature}, None

            with (
                patch.object(mf7, "writer_runtime", return_value={}),
                patch.object(mf7, "_prepare_ncmat"),
                patch.object(mf7, "_export_sample", side_effect=export),
            ):
                with self.assertRaisesRegex(ValueError, "failed control"):
                    mf7.export_samples(
                        PARAMETERS, object(), [(9, object()), (12, object())],
                        [9, 12], 293.6, root, "one_pass", "mixed",
                    )
            self.assertEqual(calls, [(0, "native", False), (9, "one_pass", True)])

    def test_complete_comparison_rejects_one_changed_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "source.ncmat"
            source.write_bytes(b"fixture")

            def convert(options, *, writer):
                """Simulate a single differing byte in the two complete tapes."""
                target = Path(options["outdir"]) / "candidate.endf"
                target.parent.mkdir()
                target.write_bytes(b"tape" if writer == "native" else b"Tape")
                return target

            with (patch.object(mf7, "_convert", side_effect=convert),
                  patch.object(mf7, "_validate_tape") as validate):
                with self.assertRaisesRegex(ValueError, "differs byte-for-byte"):
                    mf7._export_sample(5, 293.6, "mixed", source, work, "one_pass", control=True)
            validate.assert_not_called()

    def test_wrong_encoded_temperature_is_rejected(self):
        parser = SimpleNamespace(parsefile=lambda path: {7: {4: {"T0": 600.0}}})
        with patch.dict(sys.modules, {"endf_parserpy": SimpleNamespace(EndfParserPy=lambda: parser)}):
            with self.assertRaisesRegex(ValueError, "293.6 K"):
                mf7._validate_tape(Path("sample.endf"), 293.6)


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_NATIVE_MF7") == "1", "Native MF7 validation is opt-in")
class NativeNCrystalWriterTests(unittest.TestCase):
    def test_same_input_pairs_at_two_temperatures(self):
        """Verify stock NCrystal and one_pass on held-out published spectra."""
        import tables
        from NCrystal._ncmat2endf_impl import EndfFile

        writer = EndfFile.write
        mf7.writer_runtime("one_pass")
        with tables.open_file(pipeline._dataset_path("graphite"), "r") as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
            parameters = pipeline._read_json(data.root.reconstruction.ncrystal.parameters_json)
            sample_ids = [metadata["n_samples"] // 3, metadata["n_samples"] * 8 // 9]
            spectra = list(pipeline._reconstruct(data, metadata, sample_ids))
        section = mf7._template(parameters)
        for temperature, elastic_mode in ((293.6, "mixed"), (600.0, "scaled"), (600.0, "greater")):
            for sample_id, spectrum in spectra:
                with self.subTest(sample=sample_id, temperature=temperature):
                    with tempfile.TemporaryDirectory() as directory:
                        work = Path(directory)
                        source = work / "sample.ncmat"
                        mf7._prepare_ncmat(spectrum, parameters, section, source)
                        candidate, record, comparison = mf7._export_sample(
                            sample_id, temperature, elastic_mode, source, work, "one_pass", control=True,
                        )
                        native, = (work / "native").glob("*.endf")
                        self.assertEqual(native.read_bytes(), candidate.read_bytes())
                        self.assertEqual(comparison["native_sha256"], record["sha256"])
                        self.assertEqual(record["encoded_temperature_k"], temperature)
        self.assertIs(EndfFile.write, writer)
