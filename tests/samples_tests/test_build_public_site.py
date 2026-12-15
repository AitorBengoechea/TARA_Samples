"""Regression checks for the public interface's static publication bundle."""

import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
from tools.build_public_site import build_site


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            self.paths.append(attrs["src"])
        if tag == "link" and attrs.get("rel") == "icon":
            self.paths.append(attrs["href"])


class BuildPublicSiteTests(unittest.TestCase):
    def test_only_preview_example_report_adapter_and_original_logos_are_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            build_site(site)
            self.assertEqual(
                {p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()},
                {"index.html", "example-report.html", "request-backend.mjs", "logo/logo_mod.png", "logo/logo_2.jpg", "logo/aprende_logo.png"},
            )
            for name in ("logo_mod.png", "logo_2.jpg", "aprende_logo.png"):
                self.assertEqual((site / "logo" / name).read_bytes(), (ROOT / "logo" / name).read_bytes())
            html = (site / "index.html").read_text(encoding="utf-8")
            assets = Assets()
            assets.feed(html)
            self.assertCountEqual(assets.paths, ["./logo/logo_mod.png", "./logo/logo_mod.png", "./logo/logo_mod.png", "./logo/logo_2.jpg", "./logo/aprende_logo.png"])
            for path in assets.paths:
                self.assertTrue((site / path).is_file())
            self.assertEqual((site / "request-backend.mjs").read_bytes(),
                             (ROOT / "docs/preview/request-backend.mjs").read_bytes())
            self.assertIn("from './request-backend.mjs'", html)
            self.assertIn("STAGE_DETAILS.map", html)
            self.assertIn("renderArchiveTree($('archive-tree'), request.count)", html)
            self.assertIn("Demo timing is not a performance estimate.", html)
            local = (ROOT / "docs/preview/public-interface-preview.html").read_text(encoding="utf-8")
            self.assertIn("STAGE_DETAILS.forEach", local)
            self.assertIn("renderArchiveTree($('archive-tree'), count)", local)
            self.assertNotIn('id="last-file-name"', local)
            self.assertIn("simulation only", html)
            self.assertNotIn("github.com/AitorBengoechea/TARA_Samples/actions", html)
            self.assertIn("Configure your request", html)
            self.assertIn("Open example scientific report", html)
            self.assertIn('href="example-report.html" target="_blank" rel="noopener"', html)
            self.assertIn('id="execution" class="view" aria-labelledby="execution-heading" hidden', html)
            self.assertIn('id="results" class="view" aria-labelledby="results-heading" hidden', html)
            self.assertIn('class="primary" disabled>Download evaluation ZIP', html)
            self.assertNotIn("createLocalBackend", html)
            self.assertNotIn("/api/requests", html)
            self.assertNotIn("data-state=", html)
            self.assertNotIn("tara-local-token", html)
            self.assertNotIn("../logo/", html)
            example = (site / "example-report.html").read_text(encoding="utf-8")
            self.assertIn("Illustrative report — synthetic data only", example)
            for heading in ('<h2 id="evaluation">Evaluation</h2>',
                            '<h2 id="selection">Ensemble selection</h2>',
                            '<h2 id="spectra">Vibrational spectra</h2>',
                            '<h2 id="thermo">Thermodynamic properties at 293.6 K</h2>',
                            '<h2 id="xs-heading">Thermal neutron scattering cross sections at 293.6 K</h2>',
                            '<h2 id="validation">Verification</h2>',
                            '<h2 id="provenance">Scientific and software provenance</h2>'):
                self.assertIn(heading, example)
            self.assertIn("Median [%]", example)
            self.assertIn("Std. dev. [%]", example)
            self.assertIn("P5–P95 [%]", example)
            self.assertIn("Reference values and histogram axes are absolute", example)
            self.assertEqual(example.count("Not performed (example)"), 3)
            self.assertIn("5,000", example)
            self.assertIn("4,000", example)
            self.assertIn("no selection was executed", example)
            self.assertIn("Base neutron evaluation: illustrative library", example)
            self.assertIn("No source was acquired here", example)
            self.assertIn("executed binary SHA-256", example)
            self.assertIn("No runtime identity exists for this example", example)
            self.assertNotIn('class="passed">Passed', example)
            self.assertNotIn('href="manifest.json"', example)
            self.assertIn('id="report-disclosures"', example)
            self.assertIn('main > section.section:not([aria-labelledby="evaluation"])', example)
            self.assertIn('@media screen{.section-content.is-collapsed{display:none}}', example)
            self.assertNotIn('data-mode=', example)
            self.assertNotIn('curves-layer', example)
            self.assertIn('id="xs-total-range-band"', example)
            self.assertIn('id="xs-inelastic-sd-band"', example)
            self.assertIn('Synthetic example only; no ENDF or NJOY calculation was performed.', example)
            self.assertNotIn('sample-select', example)
            self.assertNotIn('sample-picker', example)
            self.assertIn('bash export_ensemble vdos', example)
            assets = Assets()
            assets.feed(example)
            self.assertCountEqual(assets.paths, ["./logo/logo_mod.png", "./logo/logo_2.jpg", "./logo/aprende_logo.png"])
            for path in assets.paths:
                self.assertTrue((site / path).is_file())

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                build_site(Path(tmp))


if __name__ == "__main__":
    unittest.main()
