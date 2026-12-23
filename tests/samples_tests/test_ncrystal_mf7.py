import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tara_samples.export import generate_sample_endf as pipeline
from tara_samples.export import ncrystal_mf7 as mf7
from tara_samples.export.reference_endf_writer import ReferenceTape
from tara_samples.execution import performance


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

    def test_selected_component_is_native_mixed_only(self):
        parameters = {**PARAMETERS, "fractions": {"H": 2/3, "C": 1/3}}
        self.assertEqual(mf7.selected_component(parameters), "C")
        with self.assertRaisesRegex(ValueError, "monoatomic solid"):
            mf7._template(parameters)
        self.assertIs(mf7._template(parameters, allow_polyatomic=True), parameters["sections"][0])
        for writer, mode in (("one_pass", "mixed"), ("native", "scaled"), ("native", "greater")):
            with self.assertRaisesRegex(ValueError, "native mixed-elastic"):
                mf7.export_samples(parameters, None, [], [1], 293.6, None, writer, mode)
        with self.assertRaisesRegex(ValueError, "selected H or C"):
            mf7.selected_component({**parameters, "atom_label": "O"})

    def test_native_component_conversion_delegates_to_tara_and_fails_closed(self):
        from unittest.mock import Mock
        options = {"outdir": "/private", "ncmat_cfg": "intact.ncmat;temp=293.6K"}
        summary = {"files": ["opaque native receipt"]}
        tape = Path("/private/chosen.endf")
        converter = Mock(return_value=summary)
        select = Mock(return_value=(tape, 6000))
        validator = Mock()
        validator.validate_sab_tape.return_value = True
        modules = {
            "NCrystal": SimpleNamespace(ncmat2endf=SimpleNamespace(ncmat2endf=converter)),
            "processing.backends.ncrystal_processor": SimpleNamespace(select_solid_endf_component=select),
            "processing.validators.endf_validator": SimpleNamespace(EndfValidator=lambda: validator),
        }
        with patch.dict(sys.modules, modules):
            self.assertEqual(mf7._convert(options, writer="native", expected_component="C"), tape)
            select.assert_called_once_with(summary, Path("/private"), options["ncmat_cfg"], "C")
            validator.validate_sab_tape.assert_called_once_with(str(tape), expected_za=6000)
            validator.validate_sab_tape.return_value = False
            with self.assertRaisesRegex(ValueError, "Invalid native MF7"):
                mf7._convert(options, writer="native", expected_component="C")
            select.side_effect = ValueError("ambiguous receipt")
            with self.assertRaisesRegex(ValueError, "ambiguous receipt"):
                mf7._convert(options, writer="native", expected_component="H")

    def test_failed_control_blocks_later_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []
            from unittest.mock import Mock
            callback = Mock()

            def export(sample_id, temperature, elastic_mode, source, work, writer, *,
                       control=False, reference=None, worker=None):
                """Return a staged reference and fail the first stochastic control."""
                calls.append((sample_id, writer, control, reference))
                if control:
                    raise ValueError("failed control")
                path = work / "staged.endf"
                path.touch()
                return path, {"encoded_temperature_k": temperature}, None

            with (
                patch.object(mf7, "writer_runtime", return_value={}),
                patch.object(mf7, "_prepare_ncmat"),
                patch.object(ReferenceTape, "from_file",
                             return_value=SimpleNamespace(to_payload=lambda: {"fixture": True})) as template,
                patch.object(mf7, "_export_sample", side_effect=export),
                patch.object(mf7, "_PersistentWriter") as session,
            ):
                with self.assertRaisesRegex(ValueError, "failed control"):
                    mf7.export_samples(
                        PARAMETERS, object(), [(9, object()), (12, object())],
                        [9, 12], 293.6, root, "one_pass", "mixed", on_sample=callback, workers=2,
                    )
            self.assertEqual(calls, [(0, "native", False, None),
                                     (9, "one_pass", True, {"fixture": True})])
            template.assert_called_once()
            session.return_value.__exit__.assert_called_once()
            session.assert_called_once()
            callback.assert_not_called()

    def test_complete_comparison_rejects_one_changed_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "source.ncmat"
            source.write_bytes(b"fixture")

            def convert(options, *, writer, reference=None, worker=None):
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

    def test_persistent_worker_protocol_failure_reaps_process(self):
        """Reject mismatched receipts, worker errors, pipe closure and timeouts."""
        launch = subprocess.Popen
        prefix = (
            "import os,sys,json,time\n"
            "r=json.loads(sys.stdin.readline())\n"
            "print(json.dumps(dict(request_id=r['request_id'],pid=os.getpid(),status='ok')),flush=True)\n"
            "r=json.loads(sys.stdin.readline())\n"
        )
        cases = {
            "identity": "print(json.dumps(dict(request_id=999,pid=os.getpid(),status='ok')),flush=True)",
            "error": "print(json.dumps(dict(request_id=r['request_id'],pid=os.getpid(),status='error',error='test failure')),flush=True)",
            "crash": "sys.exit(3)",
            "timeout": "time.sleep(60)",
        }
        for name, suffix in cases.items():
            with self.subTest(case=name):
                def fake_launch(args, **kwargs):
                    """Launch a real short-lived test process with arbitrary receipts."""
                    return launch([sys.executable, "-u", "-c", prefix + suffix], **kwargs)

                session = mf7._PersistentWriter({}, timeout=1.0)
                with patch.object(mf7.subprocess, "Popen", side_effect=fake_launch):
                    with self.assertRaises(RuntimeError):
                        with session:
                            session.convert({})
                self.assertIsNotNone(session.process.poll())
                self.assertTrue(session.process.stdin.closed)
                self.assertTrue(session.process.stdout.closed)

    def test_persistent_worker_parent_failure_reaps_process(self):
        """Abort a live worker when a parent-side validation fails."""
        launch = subprocess.Popen
        code = ("import os,sys,json,time\n"
                "r=json.loads(sys.stdin.readline())\n"
                "print(json.dumps(dict(request_id=r['request_id'],pid=os.getpid(),status='ok')),flush=True)\n"
                "time.sleep(60)")
        session = mf7._PersistentWriter({}, timeout=2.0)
        with patch.object(mf7.subprocess, "Popen", side_effect=lambda args, **kw: launch([sys.executable,"-u","-c",code],**kw)):
            with self.assertRaisesRegex(ValueError, "validation"):
                with session:
                    raise ValueError("validation failed")
        self.assertIsNotNone(session.process.poll())
        self.assertTrue(session.process.stdin.closed)
        self.assertTrue(session.process.stdout.closed)

    def test_explicit_worker_allocation_reserves_ace_slot(self):
        """Keep the default serial and clamp explicit counts to the CPU allocation."""
        for cpus, expected in ((1, 1), (2, 1), (3, 2), (8, 4)):
            with self.subTest(cpus=cpus), patch.dict(sys.modules, {
                "parallel_execution": SimpleNamespace(get_n_cores=lambda reserve_cores: cpus)
            }):
                self.assertEqual(mf7.resolve_workers("one_pass", 4, 100), expected)
                self.assertEqual(mf7.resolve_workers("one_pass", 1, 100), 1)
                self.assertEqual(mf7.resolve_workers("one_pass", 4, 2), 1)
        with self.assertRaisesRegex(ValueError, "positive"):
            mf7.resolve_workers("one_pass", -1, 10)
        with self.assertRaisesRegex(ValueError, "one_pass"):
            mf7.resolve_workers("native", 2, 10)

    def test_dispatch_bounded_and_parent_owned(self):
        """Verify a single in-flight job per writer and parent-only acceptance."""
        from threading import Barrier, get_ident
        from time import sleep

        parent = get_ident()
        barrier = Barrier(2)
        class Writer:
            """Track exclusive requests without performing native conversion."""
            def __init__(self):
                self.active = False
                self.calls = 0
                self.interrupted = False
            def request(self, options):
                self_outer.assertFalse(self.active)
                self.active = True
                self.calls += 1
                try:
                    if self.calls == 1:
                        barrier.wait(timeout=5)
                    sleep(0.003)
                    return options["id"]
                finally:
                    self.active = False
            def interrupt(self):
                self.interrupted = True

        self_outer = self
        writers = [Writer(), Writer()]
        accepted = []
        def accept(writer, job, result):
            """Check each result in the same thread that prepared its request."""
            self.assertEqual(get_ident(), parent)
            self.assertEqual(job["options"]["id"], result)
            accepted.append(result)
        jobs = ({"options": {"id": n}} for n in range(7))
        mf7._dispatch_writer_requests(writers, jobs, accept)
        self.assertEqual(sorted(accepted), list(range(7)))
        self.assertTrue(all(w.calls > 0 and not w.interrupted for w in writers))

    def test_parallel_failure_interrupts_writers_without_more_submissions(self):
        """Stop both writer sessions if a conversion or parent acceptance fails."""
        from threading import Barrier
        from time import sleep
        from unittest.mock import Mock
        for failure in ("conversion", "acceptance"):
            with self.subTest(failure=failure):
                writers = [Mock(), Mock()]
                first = Barrier(2)
                submitted = []
                def request(options):
                    first.wait(timeout=5)
                    if failure == "conversion":
                        if options["id"] == 0:
                            raise RuntimeError("conversion failure")
                        sleep(0.05)  # Give the failed request the first completion.
                    return options["id"]
                for writer in writers:
                    writer.request.side_effect = request
                def jobs():
                    for i in range(6):
                        submitted.append(i)
                        yield {"options": {"id": i}}
                def accept(*args):
                    if failure == "acceptance":
                        raise ValueError("acceptance failure")
                with self.assertRaises((RuntimeError, ValueError)):
                    mf7._dispatch_writer_requests(writers, jobs(), accept)
                self.assertEqual(submitted, [0, 1])
                for writer in writers:
                    writer.interrupt.assert_called_once()

    def test_wrong_encoded_temperature_is_rejected(self):
        parser = SimpleNamespace(parsefile=lambda path: {7: {4: {"T0": 600.0}}})
        with patch.object(mf7, "_make_tape_parser", return_value=parser):
            with self.assertRaisesRegex(ValueError, "293.6 K"):
                mf7._validate_tape(Path("sample.endf"), 293.6)

    def test_shared_factory_is_used_without_retry(self):
        """Propagate parser rejection without selecting the Python fallback."""
        from unittest.mock import Mock

        parser = Mock()
        parser.parsefile.side_effect = ValueError("corrupt tape")
        factory = Mock(return_value=parser)
        fallback = Mock()
        with patch.dict(sys.modules, {
            "processing.validators.endf_validator": SimpleNamespace(make_endf_parser=factory),
            "endf_parserpy": SimpleNamespace(EndfParserPy=fallback),
        }):
            with self.assertRaisesRegex(ValueError, "corrupt tape"):
                mf7._validate_tape(Path("sample.endf"), 293.6)
        factory.assert_called_once_with()
        parser.parsefile.assert_called_once_with("sample.endf")
        fallback.assert_not_called()

    def test_legacy_tara_preserves_python_parser(self):
        """Retain the original parser for a TARA revision without the factory."""
        from unittest.mock import Mock

        parser = Mock()
        parser.parsefile.return_value = {7: {4: {"T0": 293.6}}}
        fallback = Mock(return_value=parser)
        with patch.dict(sys.modules, {
            "processing.validators.endf_validator": SimpleNamespace(),
            "endf_parserpy": SimpleNamespace(EndfParserPy=fallback),
        }):
            self.assertEqual(mf7._validate_tape(Path("sample.endf"), 293.6), 293.6)
        fallback.assert_called_once_with()
        parser.parsefile.assert_called_once_with("sample.endf")

    def test_missing_and_multiple_temperatures_are_rejected(self):
        """Preserve MF7/MT4 presence and single-temperature checks."""
        for data in ({}, {7: {}}, {7: {4: {"T0": 293.6, "T": {1: 600.0}}}}):
            with self.subTest(data=data), patch.object(
                mf7, "_make_tape_parser", return_value=SimpleNamespace(parsefile=lambda path: data)
            ):
                with self.assertRaises(ValueError):
                    mf7._validate_tape(Path("sample.endf"), 293.6)


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_NATIVE_MF7") == "1", "Native MF7 validation is opt-in")
class NativeNCrystalWriterTests(unittest.TestCase):
    def _check_corrupt_tapes(self, path, temperature):
        """Require both full parsers to reject damaged native records.

        Parameters
        ----------
        path : pathlib.Path
            Valid native reference tape.
        temperature : float
            Requested temperature in kelvin.
        """
        from endf_parserpy import EndfParserPy

        lines = path.read_bytes().splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines) if line[70:75] == b" 7  4") + 2
        damaged = lines.copy()
        damaged[index] = lines[index][:66] + b" 987" + lines[index][70:]
        for name, raw in (("control", b"".join(damaged)), ("truncated", b"".join(lines[:index + 1]))):
            corrupt = path.parent / f"{name}.endf"
            corrupt.write_bytes(raw)
            with self.subTest(corruption=name):
                with self.assertRaises(Exception):
                    mf7._validate_tape(corrupt, temperature)
                with patch.object(mf7, "_make_tape_parser", side_effect=EndfParserPy):
                    with self.assertRaises(Exception):
                        mf7._validate_tape(corrupt, temperature)

    def test_parallel_exports_match_individual_native_controls(self):
        """Check concurrent writers at both temperatures and all qualified elastic modes."""
        import tables
        from NCrystal._ncmat2endf_impl import EndfFile

        native_writer = EndfFile.write
        with tables.open_file(pipeline._dataset_path("graphite"), "r") as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
            parameters = pipeline._read_json(data.root.reconstruction.ncrystal.parameters_json)
            ids = [metadata["n_samples"] // 4, metadata["n_samples"] // 2, metadata["n_samples"] * 3 // 4]
            spectra = list(pipeline._reconstruct(data, metadata, ids))
            reference = pipeline._read_reference(data, metadata)
        for temperature, mode in ((293.6, "mixed"), (600.0, "scaled"), (600.0, "greater")):
            with self.subTest(temperature=temperature, mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                diagnostic = performance.Report(workers=2, request={"temperature": temperature})
                accepted = []
                with diagnostic.capture():
                    files, _, records, provenance = mf7.export_samples(
                        parameters, reference, iter(spectra), ids, temperature, root, "one_pass", mode,
                        workers=2, on_sample=lambda sample_id, path: accepted.append(sample_id),
                    )
                self.assertEqual(list(files), ids)
                self.assertEqual(list(records), ids)
                self.assertEqual(accepted[0], ids[0])
                self.assertEqual(sorted(accepted), ids)
                self.assertTrue(provenance["same_sample_control"]["byte_identical"])
                self.assertEqual(len(diagnostic.tasks["ncrystal_writer_child"]), 2)
                self.assertEqual(sum(x["tasks"] for x in diagnostic.tasks["ncrystal_writer_child"].values()), 3)
                self.assertEqual(diagnostic.stages["ncrystal_full_tape_validation"]["calls"], 4)
                self.assertEqual(diagnostic.stages["ncrystal_persistent_shutdown"]["calls"], 2)
                for sample_id in ids:
                    source = root / f"ncrystal-{sample_id}" / f"sample_{sample_id:06d}.ncmat"
                    native, _, _ = mf7._export_sample(sample_id, temperature, mode, source,
                                                        root / f"native-{sample_id}", "native")
                    self.assertEqual(files[sample_id][0].read_bytes(), native.read_bytes())
        self.assertIs(EndfFile.write, native_writer)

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
            reference = pipeline._read_reference(data, metadata)
        section = mf7._template(parameters)
        for temperature, elastic_mode in ((293.6, "mixed"), (600.0, "scaled"), (600.0, "greater")):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ref_source = root / "reference.ncmat"
                mf7._prepare_ncmat(reference, parameters, section, ref_source)
                ref_path, _, _ = mf7._export_sample(
                    0, temperature, elastic_mode, ref_source, root / "ref", "native",
                )
                if temperature == 293.6:
                    self._check_corrupt_tapes(ref_path, temperature)
                template = ReferenceTape.from_file(ref_path).to_payload()
                diagnostic = performance.Report(workers=1, request={"temperature": temperature})
                with diagnostic.capture(), mf7._PersistentWriter(template) as worker:
                    for sample_id, spectrum in spectra:
                        with self.subTest(sample=sample_id, temperature=temperature):
                            work = root / f"sample-{sample_id}"
                            work.mkdir()
                            source = work / "sample.ncmat"
                            mf7._prepare_ncmat(spectrum, parameters, section, source)
                            candidate, record, comparison = mf7._export_sample(
                                sample_id, temperature, elastic_mode, source, work, "one_pass",
                                control=True, reference=template, worker=worker,
                            )
                            native, = (work / "native").glob("*.endf")
                            self.assertEqual(native.read_bytes(), candidate.read_bytes())
                            self.assertEqual(comparison["one_pass_sha256"], record["sha256"])
                            self.assertEqual(record["encoded_temperature_k"], temperature)
                            # The prior full Python parser must recover the same temperature.
                            from endf_parserpy import EndfParserPy
                            old_parser = EndfParserPy()
                            with patch.object(mf7, "_make_tape_parser", return_value=old_parser):
                                self.assertEqual(mf7._validate_tape(candidate, temperature), temperature)
                            if sample_id == sample_ids[0]:
                                first_input = source
                                first_bytes = candidate.read_bytes()
                    repeat_work = root / "repeat-a"
                    repeated, _, _ = mf7._export_sample(
                        sample_ids[0], temperature, elastic_mode, first_input, repeat_work,
                        "one_pass", control=True, reference=template, worker=worker,
                    )
                    self.assertEqual(repeated.read_bytes(), first_bytes)
                self.assertEqual(diagnostic.stages["ncrystal_child_native_imports"]["calls"], 1)
                self.assertEqual(diagnostic.stages["ncrystal_child_worker_initialization"]["calls"], 1)
                self.assertEqual(diagnostic.stages["ncrystal_persistent_shutdown"]["calls"], 1)
                self.assertEqual(diagnostic.stages["ncrystal_child_evaluation_before_writer"]["calls"], 3)
                self.assertEqual(diagnostic.stages["ncrystal_full_tape_validation"]["calls"], 5)
                tasks = diagnostic.tasks["ncrystal_writer_child"]
                self.assertEqual(len(tasks), 1)
                self.assertEqual(next(iter(tasks.values()))["tasks"], 3)
                self.assertEqual(worker.process.returncode, 0)

        self.assertIs(EndfFile.write, writer)
