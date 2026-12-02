"""Read the metadata and reference dimensions of a compact material dataset."""

import argparse
import json
from pathlib import Path

import tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material_file", type=Path)
    args = parser.parse_args()
    with tables.open_file(args.material_file, mode="r") as data:
        if data.root._v_attrs.schema_version != 6:
            raise ValueError("Expected HDF5 schema 6.")
        print(json.dumps(json.loads(data.root._v_attrs.metadata_json), indent=2))
        print("Reference points:", len(data.root.reference.energy_ev))
        print("Sampling cases:", len(data.root.case_index))


if __name__ == "__main__":
    main()
