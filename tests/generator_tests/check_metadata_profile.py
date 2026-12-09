"""Exercise the actual generator catalogue path in a TARA-free Python 3.11."""

from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def main():
    """Refresh a disposable catalogue from the published schema-6 fixture."""
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Run the metadata check with Python 3.11.")
    try:
        distribution("tara")
    except PackageNotFoundError:
        pass
    else:
        raise RuntimeError("Run the metadata check in an environment without TARA.")
    if any(find_spec(name) is not None for name in ("core", "analyzer", "input_output", "processing")):
        raise RuntimeError("An engine namespace is visible in the metadata profile.")

    sys.path.insert(0, str(ROOT))
    from dataset_generation import dataset_parameters

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "generated_materials"
        entry = "dataset_generation.create_dataset"
        with (patch.object(dataset_parameters, "MATERIALS_ROOT", output),
              patch.object(sys, "argv", [entry, "--manifest-only"])):
            runpy.run_module(entry, run_name="__main__", alter_sys=True)
            manifest = output / "manifest.json"
            if json.loads(manifest.read_text()) != {"materials": []}:
                raise RuntimeError("Expected an empty catalogue for a fresh output directory.")
            shutil.copyfile(ROOT / "materials/graphite.h5", output / "graphite.h5")
            runpy.run_module(entry, run_name="__main__", alter_sys=True)
        materials = json.loads(manifest.read_text())["materials"]
        if [item["material_id"] for item in materials] != ["graphite"]:
            raise RuntimeError("The catalogue did not inspect the historical graphite dataset.")
    print("Python 3.11: empty and historical schema-6 catalogues passed without TARA.")


if __name__ == "__main__":
    main()
