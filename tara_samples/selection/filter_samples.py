"""Copy a random subset of existing sample files into a ZIP archive."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def filter_samples(source: Path, count: int, output: Path, seed: int | None = None) -> None:
    if count < 1:
        raise ValueError("The sample count must be at least one.")
    if not source.is_dir():
        raise ValueError(f"Dataset directory does not exist: {source}")
    if output.suffix.lower() != ".zip":
        raise ValueError("The output filename must end in .zip.")
    if output.parent.resolve() == source.resolve():
        raise ValueError("Put the output ZIP outside the dataset directory.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    candidates = sorted(
        path for path in source.iterdir()
        if path.is_file() and not path.is_symlink() and not path.name.startswith(".")
    )
    if count > len(candidates):
        raise ValueError(f"Requested {count} samples, but only {len(candidates)} files are available.")

    selected = random.Random(seed).sample(candidates, count)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        archive_path = Path(temp_dir) / "samples.zip"
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for sample in sorted(selected):
                archive.write(sample, arcname=sample.name)
        output.hardlink_to(archive_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing only eligible sample files")
    parser.add_argument("count", type=int, help="Number of distinct files to select")
    parser.add_argument("output", type=Path, help="Path to a new ZIP archive")
    parser.add_argument("--seed", type=int, help="Seed for reproducible selection")
    args = parser.parse_args()
    try:
        filter_samples(args.source, args.count, args.output, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
