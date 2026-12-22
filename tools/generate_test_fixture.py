"""Generate and run against a private, current production graphite fixture.

This development utility never installs dependencies, modifies public materials,
or substitutes a cached HDF5 for a fresh CI generation.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKSPACE = ROOT / '.tara-local/monoatomic-solid-fixture'
FIXTURE_ENV = 'TARA_SAMPLES_TEST_MATERIALS'
SEED = 42
CANDIDATES = 5000
XS_SAMPLES = 50
RECEIPT = 'fixture.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def workspace_path(path):
    """Permit an ignored local workspace or a directory outside the checkout."""
    path = Path(path).absolute()
    resolved = path.resolve()
    if path != resolved:
        raise ValueError('Fixture workspace must not traverse symlinks or aliases.')
    if resolved == ROOT or ROOT.is_relative_to(resolved):
        raise ValueError('Fixture workspace must not contain the checkout.')
    if resolved.is_relative_to(ROOT) and not resolved.is_relative_to(ROOT / '.tara-local'):
        raise ValueError('Use an ignored .tara-local subdirectory or an external workspace.')
    if resolved == ROOT / '.tara-local':
        raise ValueError('Fixture workspace must be separate from the installed runtime.')
    for reserved in ('venv', 'venv-cat00c', 'njoy-build', 'njoy-source'):
        if resolved.is_relative_to(ROOT / '.tara-local' / reserved):
            raise ValueError('Fixture workspace must be separate from the installed runtime.')
    return resolved


def _njoy_path(name=None):
    from processing.backends.njoy_executable import resolve_njoy_executable

    managed = ROOT / '.tara-local/njoy-build/njoy'
    chosen = name or os.environ.get('TARA_NJOY_EXEC') or (str(managed) if managed.is_file() else 'njoy')
    return resolve_njoy_executable(chosen)


def identity(njoy):
    """Fingerprint generation inputs, not unrelated utilization/test changes."""
    from dataset_generation.reporting.provenance import software_metadata

    software = software_metadata()
    commit = software['tara_commit']
    if not isinstance(commit, str) or len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('Use an installed TARA distribution with exact Git revision provenance.')
    return {
        **{key: software[key] for key in ('generator_sha256', 'tara_commit', 'tara_version',
                                           'tara_python_source_sha256', 'dependencies', 'python_version')},
        'ncrystal_version': version('NCrystal'),
        'endf_parserpy_version': version('endf-parserpy'),
        'njoy_sha256': digest(njoy),
        'graphite_definition_sha256': digest(ROOT / 'source_materials/graphite.toml'),
        'library_registry_sha256': digest(ROOT / 'tara_samples/_shared/nuclear_data_libraries.toml'),
        'random_seed': SEED,
        'candidate_samples': CANDIDATES,
        'xs_requested_samples': XS_SAMPLES,
    }


def _inspect(materials, expected):
    """Check production storage, count, source declaration, and provenance."""
    import tables
    from dataset_generation.persistence.publication_validation import validate_publication_dataset
    from tara_samples.export.neutron_input import expected_source

    path = materials / 'graphite.h5'
    for child in (materials, path, materials / 'manifest.json'):
        if child.is_symlink():
            raise ValueError('Fixture paths must not be symlinks.')
    entry = validate_publication_dataset(path)
    catalogue = json.loads((materials / 'manifest.json').read_text(encoding='utf-8'))
    if catalogue != {'materials': [entry]}:
        raise ValueError('Fixture catalogue does not match the freshly validated dataset.')
    with tables.open_file(path, mode='r') as data:
        attrs = data.root._v_attrs
        metadata = json.loads(attrs.metadata_json)
        dataset_id = str(attrs.dataset_id)
        from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs
        xs = read_optional_ensemble_xs(data, metadata, accepted_samples=entry["n_samples"], required=True)
        if xs["requested_samples"] != XS_SAMPLES:
            raise ValueError("Fixture must use exactly 50 XS samples per temperature.")
    validation = entry['thermodynamic_validation']
    if validation['candidate_samples'] != CANDIDATES or metadata['random_seed'] != SEED:
        raise ValueError('Fixture must use exactly 5000 candidates and the fixed seed.')
    if not 1000 <= entry['n_samples'] <= CANDIDATES:
        raise ValueError('Fixture must retain enough accepted samples for the 1000-sample regression.')
    for key in ('generator_sha256', 'tara_commit', 'tara_version', 'tara_python_source_sha256',
                'dependencies', 'python_version'):
        if metadata[key] != expected[key]:
            raise ValueError(f'Fixture provenance differs from current runtime: {key}')
    source = expected_source(metadata)
    if source is None or 'url' not in source:
        raise ValueError('Fixture lacks a downloadable, verified neutron-source declaration.')
    return {'dataset_id': dataset_id, 'dataset_sha256': digest(path),
            'catalogue_sha256': digest(materials / 'manifest.json'),
            'accepted_samples': entry['n_samples'], 'rejected_duplicates': validation['rejected_duplicates']}


def _fixture_definition(definition, validate_overrides):
    """Use exactly 5000 candidates even if the public generation budget changes."""
    if definition.material_id != 'graphite':
        raise ValueError('The fixture must use the graphite definition.')
    parameters = deepcopy(definition.parameters)
    overrides = parameters['sampling_overrides']
    if overrides.get('n_samples') == CANDIDATES:
        return definition
    # Reuse the production override validator. Source specs and all other
    # scientific settings remain unchanged. The derived definition is private;
    # no staged-input receipt or public configuration is ever rewritten.
    parameters['sampling_overrides'] = validate_overrides({**overrides, 'n_samples': CANDIDATES})
    binding = hashlib.sha256(f'{definition.configuration_sha256}:fixture-n_samples={CANDIDATES}'.encode()).hexdigest()
    return replace(definition, parameters=parameters, configuration_sha256=binding)


def _generate(materials, workspace, njoy):
    from dataset_generation import dataset_parameters, sampling_parameters
    from dataset_generation.workflow import production

    load_definition = production.load_definition

    def load_fixture(path):
        return _fixture_definition(load_definition(path), dataset_parameters._sampling_overrides)

    # Use the real CLI entry point and every production acceptance gate. Only
    # operational paths, material selection, fixture count and fixed seed differ.
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(dataset_parameters,
            DATASET_ROOT=workspace, MATERIALS_ROOT=materials,
            PUBLIC_MATERIALS_ROOT=ROOT / 'materials',
            SOURCE_MATERIALS_ROOT=ROOT / 'source_materials', SELECTED_MATERIALS='graphite',
            XS_CHARACTERIZATION_SAMPLES=XS_SAMPLES))
        stack.enter_context(patch.object(production, 'load_definition', load_fixture))
        stack.enter_context(patch.object(sampling_parameters, 'RANDOM_SEED', SEED))
        stack.enter_context(patch.object(sys, 'argv', ['generate_test_fixture']))
        stack.enter_context(patch.dict(os.environ, {'TARA_NJOY_EXEC': str(njoy)}))
        production.main()


def generate(workspace, njoy):
    """Regenerate in a new private run directory, then atomically select it."""
    import tempfile

    workspace = workspace_path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    receipt_path = workspace / RECEIPT
    if receipt_path.is_symlink():
        raise ValueError('Fixture receipt must not be a symlink.')
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text(encoding='utf-8'))
        if old.get('schema_version') != 1 or not str(old.get('run', '')).startswith('run-'):
            raise ValueError('Refusing to overwrite an unrelated fixture receipt.')
    # Invalidate the previous receipt immediately. A failed generation must
    # never leave an apparently current fixture selected for subsequent tests.
    receipt_path.unlink(missing_ok=True)
    before = identity(njoy)
    run = Path(tempfile.mkdtemp(prefix='run-', dir=workspace))
    materials = run / 'materials'
    print(f'Generating fresh graphite fixture in {run}', flush=True)
    _generate(materials, run, njoy)
    if identity(njoy) != before:
        raise ValueError('Generator inputs or scientific runtime changed during generation.')
    observed = _inspect(materials, before)
    receipt = {'schema_version': 1, 'run': run.name, 'identity': before, **observed}
    # Exclusive temporary receipt in the same workspace; do not overwrite any
    # other file and leave generated outputs private, even after a failure.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=workspace,
                                     prefix='.fixture-', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write('\n')
    try:
        temporary.replace(receipt_path)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(receipt, indent=2), flush=True)
    return materials


def verify(workspace, njoy):
    """Refuse stale, changed, or missing fixtures before launching a test."""
    workspace = workspace_path(workspace)
    receipt_path = workspace / RECEIPT
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError('No valid fixture receipt. Generate the fixture first.')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    name = receipt.get('run')
    if (receipt.get('schema_version') != 1 or not isinstance(name, str)
            or not name.startswith('run-') or Path(name).name != name):
        raise ValueError('Invalid fixture receipt.')
    materials = workspace / name / 'materials'
    if materials.resolve() != materials:
        raise ValueError('Fixture path must not traverse symlinks.')
    current = identity(njoy)
    if receipt.get('identity') != current:
        raise ValueError('Stale fixture: generator inputs or runtime changed. Regenerate it.')
    observed = _inspect(materials, current)
    if any(receipt.get(key) != value for key, value in observed.items()):
        raise ValueError('Fixture files changed after generation. Regenerate it.')
    print(f'FIXTURE_VERIFICATION=PASS: {materials / "graphite.h5"}', flush=True)
    return materials


def main(argv=None):
    from tests.native_fixture_suite import SHARD_NAMES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', choices=('graphite', 'polyatomic-solid'), default='graphite')
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--tara-checkout', type=Path, help='Exact TARA candidate checkout for the private polyatomic inputs')
    parser.add_argument('--njoy', help='Use an already installed NJOY executable')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='Verify an existing fixture')
    action.add_argument('--test', nargs='?', const='all', choices=('all', *SHARD_NAMES),
                        help='Run all mandatory native tests (default with --test), or one shard')
    action.add_argument('--run', nargs=argparse.REMAINDER, help='Run a Python script or -m module against the verified fixture')
    args = parser.parse_args(argv)
    try:
        njoy = _njoy_path(args.njoy)
        if args.fixture == 'polyatomic-solid':
            from tools import polyatomic_fixture as polyatomic
            workspace = args.workspace or polyatomic.DEFAULT_WORKSPACE
            if args.test and args.test != 'all':
                raise ValueError('Polyatomic qualification supports the complete --test only.')
            if args.check or args.test or args.run is not None:
                run = polyatomic.verify(workspace, njoy)
                if args.test:
                    from tools import polyatomic_utilization

                    polyatomic.qualify(run, njoy)
                    polyatomic_utilization.qualify(run, njoy)
                elif args.run is not None:
                    if not args.run:
                        raise ValueError('--run requires a Python script or module.')
                    env = {**os.environ, FIXTURE_ENV: str(run / "materials"), 'TARA_NJOY_EXEC': str(njoy)}
                    subprocess.run([sys.executable, *args.run], cwd=ROOT, env=env, check=True)
                polyatomic.verify(workspace, njoy)
            else:
                if args.tara_checkout is None:
                    raise ValueError('--tara-checkout is required for fresh polyatomic generation.')
                polyatomic.generate(workspace, njoy, args.tara_checkout)
            return
        if args.tara_checkout is not None:
            raise ValueError('--tara-checkout is only for the polyatomic fixture.')
        args.workspace = args.workspace or DEFAULT_WORKSPACE
        if args.check or args.test or args.run is not None:
            materials = verify(args.workspace, njoy)
        else:
            generate(args.workspace, njoy)
            return
        if args.check:
            return
        command = ['-m', 'tests.native_fixture_suite', '--shard', args.test] if args.test else args.run
        if not command:
            raise ValueError('--run requires a Python script or module.')
        env = {**os.environ, FIXTURE_ENV: str(materials), 'TARA_NJOY_EXEC': str(njoy)}
        if args.test:
            # Native parallel-kernel regression requires two available numerical threads.
            env.update(NUMBA_NUM_THREADS='2', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)
        verify(args.workspace, njoy)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
