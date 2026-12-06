"""External per-material scientific acceptance report lifecycle."""
from contextlib import contextmanager
from dataset_generation.common.identifiers import MATERIAL_COMPONENT

from dataset_generation import __version__


@contextmanager
def _material_report(report_dir, material, timestamp):
    """Open an optional report for one material, recording unexpected failures."""
    if report_dir is None:
        yield None
        return
    if not isinstance(material, str) or MATERIAL_COMPONENT.fullmatch(material) is None:
        raise ValueError(f"Invalid material report name: {material!r}.")
    path = report_dir / f"{material}.txt"
    if path.is_symlink():
        raise ValueError("Validation report must not be a symbolic link.")
    with path.open("w", encoding="utf-8") as report:
        print(f"Scientific acceptance report | {timestamp}", file=report)
        print(f"Material: {material}", file=report)
        print(f"Generator version: {__version__}", file=report)
        print("Material acceptance only; publication requires all selected materials to pass.",
              file=report, flush=True)
        try:
            yield report
        except Exception as error:
            print(f"Overall acceptance: FAILED — {error}", file=report, flush=True)
            raise
