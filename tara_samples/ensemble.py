"""Read and export a portable selected ensemble without the source dataset.

All public indices are the ENDF indices (0 = reference). The stored
thermodynamics are read verbatim. Scientific replay and text serialization
remain with the existing TARA and TARA_Samples implementations.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import sys
from contextlib import contextmanager
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from . import dataset as published
from ._shared.thermodynamics import checked_native_values
from .export import portable_ensemble as portable


_FORMATS = {"vdos": "vdos.csv", "thermodynamics": "thermodynamics.csv",
            "leapr": "leapr", "ncmat": "ncmat"}
_BACKENDS = {"leapr": "njoy", "ncmat": "ncrystal"}


def _matrix(group, name, rows, columns):
    node = group._f_get_child(name)
    if node.dtype.name != "float64":
        raise ValueError(f"Invalid stored thermodynamic dtype: {name}.")
    return checked_native_values(node.read(), (rows, columns),
                                 invalid=f"Invalid stored thermodynamic matrix: {name}.")


def _require_runtime(runtime):
    """Use the same installed-version and revision convention as ENDF export."""
    tara = distribution("tara")
    if tara.version != runtime["tara_version"]:
        raise ValueError(f"TARA {runtime['tara_version']} is required; found {tara.version}.")
    expected = runtime.get("tara_commit")
    installed = json.loads(tara.read_text("direct_url.json") or "{}")
    revision = installed.get("vcs_info", {}).get("commit_id") or os.environ.get("TARA_SAMPLES_TARA_COMMIT")
    if expected and revision != expected:
        raise ValueError(f"Use the recorded TARA revision {expected}; installed revision is {revision or 'unverified'}.")


def _absent(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Export already exists: {path}")


def _publish_outputs(staged, targets):
    """Publish without replacing files/directories; roll back only our outputs."""
    created = []
    try:
        for name, target in targets.items():
            source = staged[name]
            if source.is_dir():
                target.mkdir()  # exclusive; never rename over an empty directory
                created.append((target, []))
                for member in sorted(source.iterdir()):
                    dest = target / member.name
                    dest.hardlink_to(member)
                    created[-1][1].append(dest)
            else:
                target.hardlink_to(source)
                created.append((target, None))
    except BaseException:
        for target, members in reversed(created):
            if members is None:
                target.unlink()
            else:
                for member in members:
                    member.unlink()
                target.rmdir()
        raise


class Ensemble:
    """Access a portable ensemble by local ENDF export index.

    Parameters
    ----------
    path : path-like
        Extracted ensemble.h5. If manifest.json is adjacent, verify its
        portable member checksum, sample mapping and provenance as well.
        A standalone portable file is also supported.
    """

    def __init__(self, path):
        import numpy as np
        import tables

        self.path = Path(path).resolve(strict=True)
        self._digest = published._sha256(self.path)
        manifest_path = self.path.with_name("manifest.json")
        manifest = None
        self._manifest_sha256 = None
        if manifest_path.exists():
            payload = manifest_path.read_bytes()
            self._manifest_sha256 = hashlib.sha256(payload).hexdigest()
            manifest = json.loads(payload.decode("utf-8"))
            desc = manifest.get("ensemble", {})
            if desc.get("sha256") != self._digest:
                raise ValueError("Portable ensemble checksum differs from manifest.json.")
        with tables.open_file(self.path, mode="r") as data:
            attrs = data.root._v_attrs
            if (attrs.schema_version != 6 or attrs.portable_schema_version != portable.PORTABLE_SCHEMA_VERSION
                    or attrs.dataset_kind != "selected_ensemble"):
                raise ValueError("Unsupported portable ensemble schema.")
            metadata = json.loads(attrs.metadata_json)
            count = metadata["n_samples"]
            if type(count) is not int or count < 1 or metadata.get("dataset_kind") != "selected_ensemble":
                raise ValueError("Invalid portable ensemble population.")
            mapping = data.root.sample_mapping
            indices, ids = mapping.export_index.read(), mapping.source_sample_id.read()
            if (indices.dtype.kind not in "iu" or ids.dtype.kind not in "iu"
                    or not np.array_equal(indices, np.arange(count + 1))
                    or ids.shape != indices.shape or ids[0] != 0 or np.any(ids[1:] <= ids[:-1])):
                raise ValueError("Invalid portable sample mapping.")
            source_ids = ids.tolist()
            provenance = published._read_json(data.root.provenance.source_json)
            component = provenance.get("selected_component")
            if component is not None and (
                    component not in ("H", "C") or metadata["atom_label"] != component
                    or provenance.get("xs_basis") != "selected_principal_atom"):
                raise ValueError("Invalid portable selected component.")
            self._selected_component = component
            temperature = provenance["temperature_k"]
            published._validate_temperature(metadata, temperature)
            if (metadata["material"] != provenance["material"] or ids[-1] > provenance["dataset_sample_count"]
                    or data.root.reference._v_attrs.sample_id != 0):
                raise ValueError("Portable source provenance does not match the dataset.")
            identity = hashlib.sha256(portable._json_bytes({"source": provenance, "source_sample_ids": source_ids,
                           "portable_schema_version": portable.PORTABLE_SCHEMA_VERSION})).hexdigest()
            if str(attrs.dataset_id) != identity:
                raise ValueError("Portable ensemble identity mismatch.")
            formats = published._read_json(data.root.provenance.reconstruction_formats_json)
            actual = [name for name, backend in _BACKENDS.items()
                      if f"/reconstruction/{backend}/parameters_json" in data]
            if formats != actual:
                raise ValueError("Portable reconstruction availability does not match stored records.")
            if manifest is not None:
                try:
                    expected_provenance = portable._source_provenance(manifest)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("Portable ensemble provenance differs from manifest.json.") from error
                if (desc.get("dataset_id") != identity or desc.get("reconstruction_records") != formats
                        or desc.get("portable_schema_version") != portable.PORTABLE_SCHEMA_VERSION
                        or portable._mapping(manifest) != source_ids
                        or provenance != expected_provenance):
                    raise ValueError("Portable ensemble provenance differs from manifest.json.")
            thermo = data.root.thermodynamics
            properties = published._read_json(thermo.properties_json)
            if (properties != list(portable.PROPERTIES) or thermo._v_attrs.temperature_k != temperature
                    or thermo._v_attrs.tara_version != provenance["runtime"]["tara_version"]
                    or thermo._v_attrs.method not in ("selection_features", "selected_only_replay")):
                raise ValueError("Invalid portable thermodynamic provenance.")
            native = _matrix(thermo, "native_values", count + 1, len(properties))
            physical = bool(thermo._v_attrs.physical_units_available)
            units = None
            values = None
            if physical:
                units = published._read_json(thermo.units_json)
                if (not isinstance(units, list) or len(units) != len(properties)
                        or any(not isinstance(unit, str) or not unit for unit in units)):
                    raise ValueError("Invalid stored physical units.")
                values = _matrix(thermo, "physical_values", count + 1, len(properties))
            elif "physical_values" in thermo._v_children or "units_json" in thermo._v_children:
                raise ValueError("Unexpected physical thermodynamic columns.")
            if manifest is not None and (desc.get("physical_units_available") != physical
                    or desc.get("thermodynamic_properties") != properties
                    or desc.get("thermodynamic_method") != thermo._v_attrs.method):
                raise ValueError("Portable thermodynamics differ from manifest.json.")
            from ._shared.selected_vdos import read_selected_vdos
            self._vdos_statistics = read_selected_vdos(
                data, metadata, count=count, source_id=provenance["dataset_id"],
                tara_version=provenance["runtime"]["tara_version"])
            has_vdos = self._vdos_statistics is not None
            if manifest is not None and desc.get("has_selected_vdos", False) is not has_vdos:
                raise ValueError("Portable VDOS availability differs from manifest.json.")
            self._metadata = metadata
            self._info = {"material": metadata["material"], "temperature_k": temperature,
                          "stochastic_count": count, "dataset_id": identity,
                          "source_dataset_id": provenance["dataset_id"],
                          "source_dataset_sha256": provenance["dataset_sha256"],
                          "runtime": provenance["runtime"], "available_formats": ["vdos", "thermodynamics", *formats],
                          "physical_units_available": physical, "thermodynamic_method": str(thermo._v_attrs.method),
                          "has_selected_vdos": has_vdos, "manifest_verified": manifest is not None}
            self._thermo = {"export_index": indices, "source_sample_id": ids, "temperature_k": temperature,
                            "properties": properties, "native_values": native,
                            "physical_values": values, "units": units}
        self._unchanged()

    def _unchanged(self):
        if published._sha256(self.path) != self._digest:
            raise ValueError("Portable ensemble changed after opening.")

    @contextmanager
    def _open(self):
        import tables

        self._unchanged()
        with tables.open_file(self.path, mode="r") as data:
            yield data
        self._unchanged()

    def info(self):
        """Return material, provenance, sample count and stored format availability."""
        self._unchanged()
        return copy.deepcopy(self._info)

    def thermodynamics(self):
        """Return stored native and optional physical arrays, without calculation."""
        self._unchanged()
        return copy.deepcopy(self._thermo)

    def vdos_statistics(self):
        """Return stored selected-only moments (None for historical portable files)."""
        self._unchanged()
        return copy.deepcopy(self._vdos_statistics)

    def _spectra(self, data, indices):
        reference = published._read_reference(data, self._metadata)
        positive = [index for index in indices if index != 0]
        if 0 in indices:
            yield 0, reference
        for index, (actual, spectrum) in zip(positive,
                published._reconstruct(data, self._metadata, positive, reference=reference), strict=True):
            if index != actual:
                raise ValueError("Portable replay changed the sample order.")
            yield index, spectrum

    def vdos(self, index):
        """Return exact physical energy [eV] and density [1/eV] arrays for one index."""
        if type(index) is not int or not 0 <= index <= self._info["stochastic_count"]:
            raise ValueError("Spectrum index must be an integer from 0 to N.")
        _require_runtime(self._info["runtime"])
        with self._open() as data:
            _, spectrum = next(self._spectra(data, [index]))
            return spectrum.energy_grid.copy(), spectrum.density_values.copy()

    def _write_vdos(self, data, target):
        import numpy as np

        # Store only physical density prefixes and one exact shared grid.
        # The disk-backed matrix avoids retaining N full arrays in RAM.
        n = self._info["stochastic_count"] + 1
        grid = None
        lengths = []
        with TemporaryFile() as rows, TemporaryFile() as backing:
            for index, spectrum in self._spectra(data, list(range(n))):
                x, y = spectrum.energy_grid, spectrum.density_values
                if (x.ndim != 1 or len(x) < 2 or y.shape != x.shape
                        or not np.isfinite(x).all() or not np.isfinite(y).all()
                        or x[0] < 0 or np.any(np.diff(x) <= 0) or np.any(y < 0)):
                    raise ValueError(f"Invalid physical spectrum at index {index}.")
                if grid is None:
                    grid = x.copy()
                else:
                    common = min(len(grid), len(x))
                    if not np.array_equal(grid[:common], x[:common]):
                        raise ValueError("VDOS matrix requires an identical shared energy grid; no interpolation is performed.")
                    if len(x) > len(grid):
                        grid = x.copy()
                lengths.append(len(x))
                rows.write(np.asarray(y, dtype=np.float64).tobytes())
            if len(lengths) != n:
                raise ValueError("Missing portable spectra.")
            rows.seek(0)
            matrix = np.memmap(backing, dtype=np.float64, mode="w+", shape=(len(grid), n), order="F")
            try:
                for index, length in enumerate(lengths):
                    matrix[:length, index] = np.frombuffer(rows.read(length * 8), dtype=np.float64)
                    matrix[length:, index] = np.nan
                with target.open("x", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream, lineterminator="\n")
                    writer.writerow(["energy_ev", *(f"sample_{i}" for i in range(n))])
                    for energy, row in zip(grid, matrix, strict=True):
                        writer.writerow([format(energy, ".17g"), *("" if np.isnan(v) else format(v, ".17g") for v in row)])
            finally:
                del matrix

    def _write_thermodynamics(self, target):
        t = self._thermo
        values = t["physical_values"] if t["physical_values"] is not None else t["native_values"]
        units = t["units"] if t["units"] is not None else ["native TARA"] * len(t["properties"])
        with target.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["export_index", "source_sample_id", "temperature_k",
                             *(f"{name} [{unit}]" for name, unit in zip(t["properties"], units, strict=True))])
            for i, original, row in zip(t["export_index"], t["source_sample_id"], values, strict=True):
                writer.writerow([i, original, format(t["temperature_k"], ".17g"), *(format(v, ".17g") for v in row)])

    def _write_leapr(self, data, target):
        from .export.pipeline import _leapr_calls

        target.mkdir()
        indices = list(range(1, self._info["stochastic_count"] + 1)) + [0]
        for index, deck, _ in _leapr_calls(data, self._metadata, indices, self._info["temperature_k"], target):
            (target / f"sample_{index}.leapr").write_text(deck, encoding="utf-8", newline="\n")
        if {p.name for p in target.iterdir()} != {f"sample_{i}.leapr" for i in indices}:
            raise ValueError("Incomplete LEAPR export.")

    def _write_ncmat(self, data, target):
        from .export.ncrystal_mf7 import _template, _prepare_ncmat

        parameters = published._read_json(data.root.reconstruction.ncrystal.parameters_json)
        if self._selected_component is not None:
            from .export.ncrystal_mf7 import selected_component

            if selected_component(parameters) != self._selected_component:
                raise ValueError("Portable NCMAT component differs from source provenance.")
            section = _template(parameters, allow_polyatomic=True)
        else:
            section = _template(parameters)
        target.mkdir()
        for index, spectrum in self._spectra(data, list(range(self._info["stochastic_count"] + 1))):
            _prepare_ncmat(spectrum, parameters, section, target / f"sample_{index}.ncmat")
        if {p.name for p in target.iterdir()} != {f"sample_{i}.ncmat" for i in range(self._info["stochastic_count"] + 1)}:
            raise ValueError("Incomplete NCMAT export.")

    def _export(self, targets):
        if not targets or any(name not in self._info["available_formats"] for name in targets):
            missing = [name for name in targets if name not in self._info["available_formats"]]
            raise ValueError(f"Unavailable reconstruction format(s): {', '.join(missing)}.")
        targets = {name: Path(path).absolute() for name, path in targets.items()}
        parents = {path.parent.resolve(strict=True) for path in targets.values()}
        if len(parents) != 1 or len(set(targets.values())) != len(targets):
            raise ValueError("Export targets must be distinct and share one existing parent directory.")
        for path in targets.values():
            _absent(path)
        if any(name != "thermodynamics" for name in targets):
            _require_runtime(self._info["runtime"])
        with TemporaryDirectory(dir=next(iter(parents)), prefix=".tara-export-") as temporary:
            staged = {name: Path(temporary) / _FORMATS[name] for name in targets}
            with self._open() as data:
                for name, path in staged.items():
                    if name == "thermodynamics":
                        self._write_thermodynamics(path)
                    else:
                        getattr(self, "_write_" + name)(data, path)
            _publish_outputs(staged, targets)
        return targets

    def export_vdos(self, path):
        """Write the full-precision CSV matrix, with blank cells outside support."""
        return self._export({"vdos": path})["vdos"]

    def export_thermodynamics(self, path):
        """Write physical values where available; otherwise explicitly native values."""
        return self._export({"thermodynamics": path})["thermodynamics"]

    def export_leapr(self, directory):
        """Write standalone NJOY LEAPR input decks (no processing)."""
        return self._export({"leapr": directory})["leapr"]

    def export_ncmat(self, directory):
        """Write native NCMAT inputs (no ENDF processing)."""
        return self._export({"ncmat": directory})["ncmat"]

    def _xs_manifest(self):
        """Require the same adjacent manifest verified when opening the ensemble."""
        self._unchanged()
        if self._manifest_sha256 is None:
            raise ValueError("XS export requires the original adjacent manifest.json.")
        payload = self.path.with_name("manifest.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != self._manifest_sha256:
            raise ValueError("Manifest changed after opening the ensemble.")
        return json.loads(payload.decode("utf-8"))

    def cross_sections(self, energy_ev=None, *, backend="njoy", base_endf=None, njoy_exec=None, n_jobs=-1):
        """Return CrossSections in ENDF export-index row order, energy in eV, XS in barns.

        NJOY uses checksum-bound ENDF files and the exact local base neutron
        evaluation (5 eV THERMR). NCrystal uses compatible reconstructed NCMAT
        models, without neutron or ENDF inputs. The two engines need not agree.
        Default: 1000 log-spaced points from 1e-5 to 1 eV. Custom coordinates
        retain order and repeats. No original dataset or XS storage is needed.
        """
        from .export import ensemble_xs

        manifest = self._xs_manifest()
        source_ids = self._thermo["source_sample_id"].tolist()
        if backend == "njoy":
            result = ensemble_xs.calculate(manifest, self.path.parent, source_ids, energy_ev,
                                           base_endf=base_endf, njoy_exec=njoy_exec, n_jobs=n_jobs)
        elif backend == "ncrystal":
            if base_endf is not None or njoy_exec is not None:
                raise ValueError("Base ENDF and NJOY options apply only to the NJOY XS backend.")
            _require_runtime(self._info["runtime"])
            with self._open() as data:
                result = ensemble_xs.calculate_model(data, self._metadata, manifest, source_ids,
                                                     energy_ev, n_jobs=n_jobs)
        else:
            raise ValueError("Choose njoy or ncrystal for XS calculation.")
        self._xs_manifest()
        return result

    def export_xs(self, directory, energy_ev=None, *, backend="njoy", base_endf=None, njoy_exec=None, n_jobs=-1):
        """Export both full-precision XS CSVs together, without overwriting."""
        from .export import ensemble_xs

        directory = Path(directory).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("XS output directory must already exist.")
        targets = {name: directory / f"{name}.csv" for name in ("xs_total", "xs_inelastic")}
        for path in targets.values():
            _absent(path)
        with TemporaryDirectory(dir=directory, prefix=".tara-export-") as temporary:
            result = self.cross_sections(energy_ev, backend=backend, base_endf=base_endf,
                                         njoy_exec=njoy_exec, n_jobs=n_jobs)
            staged = {name: Path(temporary) / path.name for name, path in targets.items()}
            ensemble_xs.write_csv(staged["xs_total"], result.energy_ev, result.total_barn)
            ensemble_xs.write_csv(staged["xs_inelastic"], result.energy_ev, result.inelastic_barn)
            self._xs_manifest()
            _publish_outputs(staged, targets)
        return targets

    def export_all(self, directory):
        """Write all available reconstruction/stored formats; XS is explicitly on demand."""
        return self._export({name: Path(directory) / _FORMATS[name] for name in self._info["available_formats"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ensemble", type=Path, help="Path to extracted ensemble.h5")
    parser.add_argument("command", choices=("info", *_FORMATS, "all", "xs"))
    parser.add_argument("--output-dir", type=Path, help="Existing output directory; defaults to the HDF5 directory")
    parser.add_argument("--backend", choices=("njoy", "ncrystal"), help="XS only: choose calculation engine (default: njoy)")
    parser.add_argument("--base-endf", type=Path, help="NJOY XS only: exact local neutron ENDF used for ACE")
    parser.add_argument("--energy-file", type=Path, help="XS only: one incident energy in eV per line, no header")
    parser.add_argument("--njoy-exec", help="XS only: recorded NJOY executable (default: TARA_NJOY_EXEC or njoy)")
    parser.add_argument("--n-jobs", type=int, help="XS only: -1 or a positive worker count (default: -1)")
    args = parser.parse_args(argv)
    if args.command != "xs" and any(value is not None for value in (
            args.backend, args.base_endf, args.energy_file, args.njoy_exec, args.n_jobs)):
        parser.error("XS processing options require the xs command.")
    backend = args.backend or "njoy"
    if args.command == "xs" and backend == "ncrystal" and (args.base_endf is not None or args.njoy_exec is not None):
        parser.error("--base-endf and --njoy-exec apply only to the NJOY XS backend.")
    if args.command == "xs" and backend == "njoy" and args.base_endf is None:
        base = os.environ.get("TARA_SAMPLES_BASE_ENDF")
        if not base:
            parser.error("xs requires --base-endf or TARA_SAMPLES_BASE_ENDF (exact archived neutron evaluation).")
        args.base_endf = Path(base)
    if sys.version_info < (3, 13):
        parser.exit(1, "ERROR: Python 3.13 or newer is required. Activate a compatible Python environment.\n")
    try:
        ensemble = Ensemble(args.ensemble)
        if args.command == "info":
            print(json.dumps(ensemble.info(), indent=2))
            return 0
        directory = args.output_dir or ensemble.path.parent
        if args.command == "all":
            available = ensemble.info()["available_formats"]
            missing = [name for name in _BACKENDS if name not in available]
            print("Unavailable formats (skipped): " + ", ".join(missing) if missing
                  else "All reconstruction formats available.")
            outputs = ensemble.export_all(directory)
        elif args.command == "xs":
            from .export.ensemble_xs import read_energy_file

            energy = None if args.energy_file is None else read_energy_file(args.energy_file)
            outputs = ensemble.export_xs(directory, energy, backend=backend, base_endf=args.base_endf,
                                         njoy_exec=args.njoy_exec, n_jobs=-1 if args.n_jobs is None else args.n_jobs)
            print(f"XS backend: {backend} ({'reconstructed NCMAT model' if backend == 'ncrystal' else 'delivered ENDF'})")
        else:
            outputs = {args.command: getattr(ensemble, "export_" + args.command)(directory / _FORMATS[args.command])}
        for name, path in outputs.items():
            print(f"{name}: {path}")
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        parser.exit(1, f"ERROR: {error}\nUse the recorded TARA runtime and the extracted portable ensemble.\n")


if __name__ == "__main__":
    raise SystemExit(main())
