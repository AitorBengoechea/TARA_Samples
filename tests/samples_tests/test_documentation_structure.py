"""Protect the documentation entry points and internal Markdown links."""
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

from tools.update_materials_readme import CATALOGUE_TEMPLATE

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
LEGACY = ('project.md', 'generator-architecture.md', 'mf7-export.md',
          'statistical-selection.md', 'thermodynamic-scan.md', 'thermodynamic-benchmark.md')
GUIDES = {
    'generator.md': ('dataset_generation', ('configuration', 'sampling', 'thermodynamics',
                                            'dataset_format', 'execution', 'validation')),
    'utilization.md': ('tara_samples', ('installation', 'interface', 'command_line', 'selection',
                                        'endf_export', 'performance', 'validation')),
}


def anchors(text):
    """GitHub-style slugs for the ordinary headings used by these guides."""
    return {re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')
            for title in re.findall(r'^#{1,6} +(.+?)\s*$', text, flags=re.M)}


class DocumentationStructureTests(unittest.TestCase):
    def test_package_guides_are_linked_from_entry_points(self):
        for entry, (directory, topics) in GUIDES.items():
            content = (DOCS / entry).read_text(encoding='utf-8')
            for topic in topics:
                relative = f'{directory}/{topic}.md'
                self.assertIn(f']({relative})', content)
                self.assertTrue((DOCS / relative).is_file())
        for name in LEGACY:
            self.assertFalse((DOCS / name).exists(), name)

    def test_internal_markdown_links(self):
        files = [ROOT / 'README.md', ROOT / '.github/runtime/README.md',
                 *(DOCS / name for name in (*GUIDES, 'architecture.md', 'validation.md')),
                 *sorted((DOCS / 'dataset_generation').glob('*.md')),
                 *sorted((DOCS / 'tara_samples').glob('*.md'))]
        # The catalogue is regenerated after the fast tests. Check its current
        # source template, not a possibly stale generated checkout.
        sources = {path: path.read_text(encoding='utf-8') for path in files}
        sources[DOCS / 'materials.md'] = CATALOGUE_TEMPLATE
        for path, content in sources.items():
            for link in re.findall(r'\]\(([^\s)]+)\)', content):
                url = urlsplit(link)
                if url.scheme or url.netloc or not (url.path.endswith('.md') or not url.path):
                    continue
                target = (path.parent / unquote(url.path)).resolve() if url.path else path
                with self.subTest(source=str(path.relative_to(ROOT)), link=link):
                    self.assertTrue(target in sources or target.is_file(), f'Missing {target}')
                    if url.fragment:
                        target_text = sources[target] if target in sources else target.read_text(encoding='utf-8')
                        self.assertIn(unquote(url.fragment), anchors(target_text))
