"""Reference-based ENDF-6 writer for one-material tapes.

The caller supplies a complete independently evaluated sample dictionary or
complete sample-specific data records. Reference reuse is limited to the
invariant control records. Numerical evaluation belongs to the backend.
"""
from dataclasses import dataclass
from pathlib import Path

from tara_samples.execution import performance


# The compiled serializer emits the numeric zero representation for terminators.
ZERO_CONTROL = " 0.000000+0 0.000000+0          0          0          0          0"


def _record_key(line):
    """Read MAT, MF and MT from one 80-column ENDF record."""
    if len(line) != 80 or not line.isascii():
        raise ValueError("Expected an ASCII ENDF-6 record of 80 columns")
    return int(line[66:70]), int(line[70:72]), int(line[72:75])


def _zero_payload(line):
    """Check that the control payload is the supported zero or blank form."""
    return line[:66] in (" " * 66, ZERO_CONTROL)


def _structure(lines):
    """Identify contiguous section spans and ordered terminators.

    Parameters
    ----------
    lines : list of str
        Complete single-material ENDF-6 tape, without line endings.

    Returns
    -------
    sections : dict
        Ordered data-section spans keyed by (MAT, MF, MT).
    controls : list
        Ordered indices of SEND, FEND, MEND and TEND.
    """
    if not lines or _record_key(lines[0])[1:] != (0, 0):
        raise ValueError("Expected one tape identification record")
    sections = {}
    controls = []
    current = None
    start = None
    pending_mf = None
    material = None
    ended_material = False
    for index, line in enumerate(lines[1:], start=1):
        key = _record_key(line)
        mat, mf, mt = key
        if mt > 0:
            if mat <= 0 or mf <= 0 or ended_material:
                raise ValueError("Invalid or multiple material sections")
            if material is None:
                material = mat
            if mat != material:
                raise ValueError("Multiple materials are outside the reference writer")
            if current is None:
                if pending_mf not in (None, mf) or key in sections:
                    raise ValueError("Unexpected section order or duplicate section")
                current, start = key, index
                pending_mf = mf
            elif current != key:
                raise ValueError("Missing SEND between sections")
            continue
        if mt != 0 or not _zero_payload(line):
            raise ValueError("Unsupported control record payload")
        controls.append(index)
        if current is not None:
            if key != (current[0], current[1], 0):
                raise ValueError("Invalid SEND")
            sections[current] = (start, index)
            current = None
        elif pending_mf is not None:
            if key != (material, 0, 0):
                raise ValueError("Invalid FEND")
            pending_mf = None
        elif not ended_material:
            if key != (0, 0, 0) or not sections:
                raise ValueError("Invalid MEND")
            ended_material = True
        elif key != (-1, 0, 0) or index != len(lines) - 1:
            raise ValueError("Invalid TEND")
    if not ended_material or _record_key(lines[-1]) != (-1, 0, 0):
        raise ValueError("Incomplete tape")
    return sections, controls


def _read_tape(path):
    """Read a tape and preserve its newline convention and final newline."""
    raw = Path(path).read_bytes()
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.decode("ascii").splitlines()
    final_newline = raw.endswith(newline)
    if newline.join(line.encode("ascii") for line in lines) + (newline if final_newline else b"") != raw:
        raise ValueError("Unsupported mixed newline or record encoding")
    return lines, newline, final_newline


@dataclass(frozen=True)
class ReferenceTape:
    """Reusable native reference control records for one backend and material.

    Attributes
    ----------
    sections : tuple
        Ordered data section identities, independent of section lengths.
    controls : tuple
        Native zero/blank control records, in their original order.
    newline : bytes
        Native record delimiter.
    final_newline : bool
        Whether the native tape ends in a record delimiter.
    """

    sections: tuple
    controls: tuple
    newline: bytes
    final_newline: bool

    @classmethod
    def from_file(cls, path):
        """Construct a template from a complete native reference tape."""
        lines, newline, final = _read_tape(path)
        sections, controls = _structure(lines)
        return cls(tuple(sections), tuple(lines[i] for i in controls), newline, final)

    def to_payload(self):
        """Return a compact JSON-compatible template for isolated workers."""
        return {
            "sections": [list(key) for key in self.sections],
            "controls": list(self.controls),
            "newline": self.newline.decode("ascii"),
            "final_newline": self.final_newline,
        }

    @classmethod
    def from_payload(cls, payload):
        """Restore a template and validate its record conventions."""
        sections = tuple(tuple(key) for key in payload["sections"])
        controls = tuple(payload["controls"])
        newline = payload["newline"]
        final = payload["final_newline"]
        if (not sections or any(len(key) != 3 for key in sections)
                or len(set(sections)) != len(sections)
                or not controls or any(not _zero_payload(line) for line in controls)
                or newline not in ("\n", "\r\n") or type(final) is not bool):
            raise ValueError("Invalid reference template payload")
        for line in controls:
            _record_key(line)
        return cls(sections, controls, newline.encode("ascii"), final)

    def assemble(self, lines):
        """Reuse reference controls with the sample's complete formatted records.

        Parameters
        ----------
        lines : list of str
            Sample-specific records including the independently computed MF1
            directory and all MF/MT data sections.

        Returns
        -------
        bytes
            Complete native-style tape. The sample's identification and data
            records remain intact, including variable section lengths.
        """
        sections, controls = _structure(lines)
        if tuple(sections) != self.sections or len(controls) != len(self.controls):
            raise ValueError("Sample section identities or control layout differ from reference")
        # Only semantically empty terminators can be transferred from the reference.
        for index, reference in zip(controls, self.controls, strict=True):
            if _record_key(lines[index]) != _record_key(reference):
                raise ValueError("Control identity differs from reference")
            lines[index] = reference
        text = self.newline.decode("ascii").join(lines).encode("ascii")
        return text + self.newline if self.final_newline else text

    def from_sample_file(self, path):
        """Assemble directly from complete evaluated sample tape records.

        This adapter accepts native NJOY or NCrystal output. It is intended
        for equivalence tests and for sample-specific records already available.
        It cannot replace either backend's scientific calculation.
        """
        lines, newline, final = _read_tape(path)
        if (newline, final) != (self.newline, self.final_newline):
            raise ValueError("Sample record delimiter differs from reference")
        return self.assemble(lines)


def _directory_span(lines):
    """Locate one contiguous MF1/MT451 data section."""
    positions = [i for i, line in enumerate(lines) if line[70:75] == " 1451"]
    if not positions or positions[-1] - positions[0] + 1 != len(positions):
        raise ValueError("Expected a contiguous MF1/MT451 directory")
    return positions[0], positions[-1] + 1


class ReferenceWriter:
    """Serialize independently evaluated ENDF dictionaries in one full pass.

    The native reference owns only the formatting of empty control records.
    The compiled serializer formats the sample-specific numerical and
    descriptive fields. The supported dependency is endf-parserpy 0.19.0.
    """

    def __init__(self, reference):
        """Prepare a compiled serializer and native control template."""
        import endf_parserpy as ep

        if ep.__version__ != "0.19.0":
            raise ValueError("Reference writer requires endf-parserpy 0.19.0")
        self.reference = reference
        self.parser = ep.EndfParserCpp()

    def render(self, data):
        """Serialize a complete sample dictionary and refresh its directory.

        Parameters
        ----------
        data : dict or endf_parserpy.EndfDict
            Independently evaluated sample ENDF data. As with native formatting,
            MF1/MT451's directory is updated in place.

        Returns
        -------
        bytes
            Complete independently evaluated sample tape.
        """
        import endf_parserpy as ep

        with performance.measure("compiled_full_serialization"):
            lines = self.parser.write(data)
        with performance.measure("directory_refresh"):
            ep.update_directory(data, lines=lines, read_opts=self.parser.read_opts)
        with performance.measure("compiled_directory_serialization"):
            directory = self.parser.write(data, include=[(1, 451)])
        with performance.measure("directory_span_replacement"):
            start, stop = _directory_span(lines)
            first, last = _directory_span(directory)
            lines[start:stop] = directory[first:last]
        with performance.measure("reference_assembly"):
            return self.reference.assemble(lines)
