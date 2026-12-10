"""Build the static public-interface preview without scientific dependencies."""

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOGOS = ("logo_mod.png", "logo_2.jpg", "aprende_logo.png")


def build_site(destination, *, root=ROOT):
    """Publish the preview, request adapter and original logos."""
    html = (root / "docs/public-interface-preview.html").read_text(encoding="utf-8")
    for name in LOGOS:
        if f"../logo/{name}" not in html:
            raise ValueError(f"Missing preview logo reference: {name}")
        html = html.replace(f"../logo/{name}", f"./logo/{name}")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "logo").mkdir()
    for name in LOGOS:
        shutil.copyfile(root / "logo" / name, destination / "logo" / name)
    shutil.copyfile(root / "docs/request-backend.mjs", destination / "request-backend.mjs")
    (destination / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New static site directory")
    build_site(parser.parse_args().destination)


if __name__ == "__main__":
    main()
