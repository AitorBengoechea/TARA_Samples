"""Package only verified public material documentation for GitHub Pages.

The site contains HTML, not copies of HDF5 files or repository inputs. Dataset
links identify the exact public commit used to construct the site.
"""
import argparse
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import quote

from tools.update_material_documentation import generate
from tools.update_materials_readme import material_ids

REPOSITORY = 'https://github.com/AitorBengoechea/TARA_Samples'


def build(root, destination, revision):
    if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', revision) or not revision.strip('0'):
        raise ValueError('An exact nonzero public commit revision is required.')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Pages output must be a new directory.')
    outputs = generate(root, check=True)
    entries = json.loads((root / 'materials/manifest.json').read_text(encoding='utf-8'))['materials']
    ids = material_ids(entries)
    pages = {}
    links = []
    for identifier in ids:
        encoded = quote(identifier, safe='')
        file = root / 'docs/materials' / f'{identifier}.html'
        if file in outputs:
            html = outputs[file]
            # Standalone local HTML uses repository-relative links. On Pages,
            # resolve them against this exact public scientific snapshot.
            html = html.replace(f'href="../../materials/{identifier}.h5"',
                                f'href="{REPOSITORY}/raw/{revision}/materials/{encoded}.h5"')
            html = html.replace('href="../../README.md#', f'href="{REPOSITORY}/blob/{revision}/README.md#')
            html = html.replace('href="../generator.md"', f'href="{REPOSITORY}/blob/{revision}/docs/generator.md"')
            html = html.replace('href="../tara_samples/command_line.md"',
                                f'href="{REPOSITORY}/blob/{revision}/docs/tara_samples/command_line.md"')
            pages[identifier] = html
            link = f'materials/{encoded}.html'
        else:
            # Do not impose the fixed-VDOS solid view on other models.
            link = f'{REPOSITORY}/blob/{revision}/docs/materials/{encoded}.md'
        links.append(f'<li><a href="{escape(link, quote=True)}">{escape(identifier.replace("_", " "))}</a></li>')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'materials').mkdir()
    for identifier, html in pages.items():
        (destination / 'materials' / f'{identifier}.html').write_text(html, encoding='utf-8')
    index = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
             '<meta name="viewport" content="width=device-width, initial-scale=1">'
             '<title>TARA_Samples material datasets</title></head><body>'
             '<h1>TARA_Samples material datasets</h1><p>Exploratory scientific ensembles.</p>'
             f'<ul>{"".join(links)}</ul><p><a href="{REPOSITORY}/blob/{revision}/docs/materials.md">'
             'Repository catalogue and scientific conventions</a></p></body></html>\n')
    (destination / 'index.html').write_text(index, encoding='utf-8')
    return pages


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
