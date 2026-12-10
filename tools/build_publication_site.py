"""Assemble the single Pages artifact, preserving both public entry points.

The existing material and interface builders own their respective allowlists.
No scientific calculations or HDF5 copies are performed here.
"""
import argparse
from pathlib import Path
import shutil
import tempfile

from tools.build_material_site import build as build_materials
from tools.build_public_site import build_site as build_interface


def build(root, destination, revision):
    root, destination = Path(root), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError('Pages output must be a new directory.')
    # Stage and validate both components before creating the final output.
    with tempfile.TemporaryDirectory() as temporary:
        staging = Path(temporary)
        materials = staging / 'materials-site'
        interface = staging / 'interface-site'
        build_materials(root, materials, revision)
        build_interface(interface, root=root)
        # Preserve the existing public preview URL and material-page URLs.
        (materials / 'index.html').rename(interface / 'catalogue.html')
        shutil.copytree(materials / 'materials', interface / 'materials')
        destination.mkdir(parents=True, exist_ok=False)
        try:
            shutil.copytree(interface, destination, dirs_exist_ok=True)
        except BaseException:
            shutil.rmtree(destination)
            raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    try:
        build(Path(__file__).resolve().parents[1], args.output, args.revision)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
