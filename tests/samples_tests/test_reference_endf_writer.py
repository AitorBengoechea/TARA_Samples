"""Structural tests independent of native backend availability."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tara_samples.export.reference_endf_writer import ReferenceTape, ZERO_CONTROL


def record(payload, mat, mf, mt, number):
    """Construct an 80-column synthetic ENDF record."""
    return payload.ljust(66) + f"{mat:4d}{mf:2d}{mt:3d}{number:5d}"


def tape(payloads, zero_control):
    """Create a structurally valid miniature tape with synthetic data fields."""
    terminator = ZERO_CONTROL if zero_control else ""
    return [
        record("synthetic tape ID", 1, 0, 0, 0),
        record("synthetic MF1 directory", 30, 1, 451, 1),
        record(terminator, 30, 1, 0, 99999),
        record(terminator, 30, 0, 0, 0),
        *[record(value, 30, 7, 4, i) for i, value in enumerate(payloads, 1)],
        record(terminator, 30, 7, 0, 99999),
        record(terminator, 30, 0, 0, 0),
        record(terminator, 0, 0, 0, 0),
        record(terminator, -1, 0, 0, 0),
    ]


class ReferenceTapeTests(unittest.TestCase):
    """Check that changed lengths and control conventions are handled."""

    def test_variable_length_for_both_control_conventions(self):
        """Reuse zero and blank reference controls at new section positions."""
        for zeros in (True, False):
            with self.subTest(zeros=zeros), TemporaryDirectory() as folder:
                p = Path(folder) / "reference.endf"
                p.write_text("\n".join(tape(["reference"], zeros)) + "\n")
                template = ReferenceTape.from_file(p)
                expected = ("\n".join(tape(["sample one", "sample two"], zeros)) + "\n").encode()
                actual = template.assemble(tape(["sample one", "sample two"], not zeros))
                self.assertEqual(actual, expected)

    def test_reference_payload_roundtrip_and_nonzero_rejection(self):
        """Transfer only the native template through the subprocess JSON boundary."""
        with TemporaryDirectory() as folder:
            ref = Path(folder) / "reference.endf"
            ref.write_text("\n".join(tape(["ref"], False)) + "\n")
            original = ReferenceTape.from_file(ref)
            payload = json.loads(json.dumps(original.to_payload()))
            self.assertEqual(ReferenceTape.from_payload(payload), original)
            payload["controls"][0] = record("nonzero", 30, 1, 0, 99999)
            with self.assertRaisesRegex(ValueError, "Invalid reference template"):
                ReferenceTape.from_payload(payload)

    def test_native_record_adapter_preserves_sample_data(self):
        """Retain each independently supplied sample datum and newline."""
        with TemporaryDirectory() as folder:
            ref, sample = Path(folder)/"reference.endf", Path(folder)/"sample.endf"
            ref.write_bytes("\r\n".join(tape(["ref"], True)).encode())
            sample.write_bytes("\r\n".join(tape(["new 1", "new 2"], True)).encode())
            self.assertEqual(ReferenceTape.from_file(ref).from_sample_file(sample), sample.read_bytes())

    def test_reject_nonzero_control_payload(self):
        """Fail if a supposedly reusable control carries actual data."""
        with TemporaryDirectory() as folder:
            ref = Path(folder)/"reference.endf"
            ref.write_text("\n".join(tape(["ref"], True)))
            template = ReferenceTape.from_file(ref)
            invalid = tape(["sample"], True)
            invalid[-1] = record("nonzero", -1, 0, 0, 0)
            with self.assertRaisesRegex(ValueError, "control record payload"):
                template.assemble(invalid)

    def test_reject_truncated_and_changed_material(self):
        """Stop on missing terminators and incompatible material identifiers."""
        with TemporaryDirectory() as folder:
            ref = Path(folder)/"reference.endf"
            ref.write_text("\n".join(tape(["ref"], True)))
            template = ReferenceTape.from_file(ref)
            with self.assertRaises(ValueError):
                template.assemble(tape(["sample"], True)[:-1])
            invalid = tape(["sample"], True)
            invalid[4] = record("sample", 31, 7, 4, 1)
            with self.assertRaisesRegex(ValueError, "Multiple materials"):
                template.assemble(invalid)

    def test_reject_changed_section(self):
        """Require the same section identities even when lengths vary."""
        with TemporaryDirectory() as folder:
            ref = Path(folder)/"reference.endf"
            ref.write_text("\n".join(tape(["ref"], True)))
            template = ReferenceTape.from_file(ref)
            invalid = tape(["sample"], True)
            invalid[4] = record("sample", 30, 7, 2, 1)
            with self.assertRaisesRegex(ValueError, "section identities"):
                template.assemble(invalid)


if __name__ == "__main__":
    unittest.main()
