"""Documentation tests exercise read-only rendering, not scientific calculations."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import tables

from tools import update_material_documentation as doc
from tools import update_materials_readme as catalogue


class MaterialDocumentationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'docs').mkdir()
        (self.root / 'materials').mkdir()
        self.path = self.root / 'materials' / 'testium.h5'
        self.metadata = dict(material='testium', state='solid', atom_label='X', nuclear_data_library='Test-library', reference_format='ncmat', temperature_model='fixed_vdos', n_samples=3, auto_normalize_reference=True, sources={'.ncmat': {'nuclear_data_library': 'Test-library'}}, sampling_configuration={'type':'material_specific','basis':'experiment','scientific_justification':'Evidence for 2 meV shifts','overrides':{'max_energy_shift_mev':2.0}})
        # Legacy engine fields must not appear as dataset-generation software.
        self.metadata.update(ncrystal_version='legacy-ncrystal', njoy_version='legacy-njoy')
        self.entry = dict(material_id='testium', material_state='solid', atom_label='X', nuclear_data_library='Test-library', reference_format='ncmat', temperature_model='fixed_vdos', n_samples=3, has_reference=True, available_engines=['ncrystal'], sampling_configuration=self.metadata['sampling_configuration'])
        with tables.open_file(self.path,'w') as f:
            f.root._v_attrs.schema_version=6
            f.root._v_attrs.dataset_id='synthetic-id'
            f.root._v_attrs.metadata_json=json.dumps(self.metadata)
            r=f.create_group('/','reference'); r._v_attrs.sample_id=0
            f.create_array(r,'energy_ev',np.array([0.,.01,.02]))
            f.create_array(r,'density_per_ev',np.array([0.,100.,0.]))
            dtype=[('case_id','i8'),('first_sample_id','i8'),('stop_sample_id','i8'),('n_samples','i8'),('n_domains','i8'),('freeze_origin','?')]
            f.create_table('/','case_index',obj=np.array([(1,1,4,3,2,True)],dtype=dtype))
            g=f.create_group('/','samples'); case=f.create_group(g,'case_000001')
            cfg=dict(n_samples=3,max_energy_shift_mev=2.0,max_amplitude_shift_pct=4.0,freeze_origin=True)
            f.create_array(case,'generation_json',np.frombuffer(json.dumps(cfg).encode(),dtype=np.uint8))
            recon=f.create_group('/','reconstruction'); f.create_group(recon,'ncrystal')
        self.manifest=self.root/'materials/manifest.json'
        self.manifest.write_text(json.dumps({'materials':[self.entry]}))

    def test_generic_page_and_reference_figure_are_deterministic_and_read_only(self):
        digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
        outputs=doc.generate(self.root)
        page=(self.root/'docs/materials/testium.html').read_text()
        self.assertFalse((self.root/'docs/materials/testium.md').exists())
        self.assertIn('<h1>Testium</h1>',page)
        self.assertIn('Assigned energy displacement [meV]',page)
        self.assertIn('±2',page)
        self.assertIn('Evidence for 2 meV shifts',page)
        self.assertIn('Characterization pending',page)
        self.assertIn('href="../../materials/testium.h5"',page)
        self.assertIn('href="../../README.md#',page)
        self.assertIn('data:image/svg+xml;base64,',page)
        self.assertIn('Not reported',page)
        self.assertIn('<td>Dataset generator</td>',page)
        self.assertIn('<td>TARA</td>',page)
        self.assertNotIn('<td>NCrystal</td>',page)
        self.assertNotIn('<td>NJOY</td>',page)
        self.assertIn('Stored reconstruction metadata: NCrystal',page)
        self.assertNotIn(digest,page)  # Detailed identifiers remain in HDF5, not the visible page.
        self.assertFalse((self.root/'docs/testium.md').exists())
        figure=self.root/'docs/materials/figures/testium/reference_vdos.svg'
        ElementTree.parse(figure)
        self.assertEqual(outputs,doc.generate(self.root,check=True))
        self.assertEqual(digest,hashlib.sha256(self.path.read_bytes()).hexdigest())

    def _compound(self, atom):
        """Use a minimal stored compound identity with the existing synthetic arrays.

        Parameters
        ----------
        atom : str
            Selected H or C dynamical species.
        """
        import shutil
        identifier = 'polyethylene_' + atom.lower()
        original = self.root / 'materials/testium.h5'
        self.path = self.root / 'materials' / (identifier + '.h5')
        shutil.copyfile(original, self.path)
        self.metadata.update(material=identifier, atom_label=atom, has_ensemble_vdos=False)
        self.metadata.pop('has_ensemble_cross_sections', None)
        self.entry.update(material_id=identifier, atom_label=atom)
        params = dict(atom_label=atom, liquid=False, fractions={'H': 2/3, 'C': 1/3},
                      sections=[dict(tag='DYNINFO', records=[['element', species]],
                                     sampled_vdos=species == atom) for species in ('H', 'C')])
        with tables.open_file(self.path, 'a') as f:
            f.create_array(f.root.reconstruction.ncrystal, 'parameters_json',
                           np.frombuffer(json.dumps(params).encode(), dtype=np.uint8))
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)
        self.manifest.write_text(json.dumps({'materials': [self.entry]}))

    def _write_component_thermo(self):
        """Store synthetic selected-species thermodynamic data using existing writers."""
        from dataset_generation.analysis.thermodynamic_definitions import (
            INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES, TEMPERATURES_K)
        from dataset_generation.analysis.ensemble_statistics import summarize_ensemble, histogram_ensemble
        from dataset_generation.persistence.reference_thermodynamics import write_reference_thermodynamics
        from dataset_generation.persistence.ensemble_thermodynamics import write_ensemble_thermodynamics
        atom = self.metadata['atom_label']
        result = dict(sample_id=0, atom_label=atom, mass_amu=1.125 if atom == 'H' else 12.125,
                      tara_version='1.1.20', model='harmonic_fixed_vdos',
                      vdos_basis='unit_normalized_direction_averaged_sampled_atomic_species',
                      molar_basis='mole_of_sampled_atoms', msd_convention='one_dimensional',
                      debye_continuation_applied=False, integration_area_before_normalization=1.,
                      mass_source='ncmat_resolved_atomdata', reference_format='ncmat',
                      temperatures_k=list(TEMPERATURES_K))
        for name, properties, values in (
                ('temperature_independent', INDEPENDENT_PROPERTIES, np.arange(1., 7.)),
                ('temperature_dependent', DEPENDENT_PROPERTIES, np.arange(7., 31.).reshape(4, 6))):
            result[name] = dict(properties=[p[0] for p in properties], units=[p[1] for p in properties],
                                values=values.tolist())
        reference = np.arange(1., 31.)
        samples = np.stack([reference * .8, reference, reference * 1.2])
        with tables.open_file(self.path, 'a') as f:
            write_reference_thermodynamics(f, result)
            write_ensemble_thermodynamics(f, summarize_ensemble(samples, reference),
                                          histogram_ensemble(samples, reference), accepted_samples=3)
            self.metadata.update(has_reference_thermodynamics=True, has_ensemble_thermodynamics=True)
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)

    def _write_component_xs(self):
        """Store synthetic native MF7/THERMR coverage with selected-atom provenance."""
        from dataset_generation.persistence.ensemble_cross_sections import write_ensemble_xs
        from tests.generator_tests.fixtures.cross_sections import xs_summary
        atom = self.metadata['atom_label']
        self.metadata.update(tara_version='1.1.20', tara_commit='a'*40, has_ensemble_cross_sections=True,
                             external_sources={'sources': {'neutron_endf': {'sha256': 'b'*64,
                                               'filename': atom + '.endf', 'nuclear_data_library': 'Test-neutron'}}})
        summary = xs_summary(self.metadata, accepted=3, requested=2)
        for record in summary['provenance']:
            record.update(engine='njoy', input_kind='generated_mf7_endf', base_endf_sha256='b'*64,
                          processing_emax_ev=5., nbin=16, tolerance=.001, mf7_generation_engine='ncrystal',
                          mf7_generation_runtime={'ncrystal_version': '4.4.6'}, selected_component=atom,
                          xs_basis='selected_principal_atom', runtime={'engine': 'njoy',
                          'tara_version': '1.1.20', 'tara_commit': 'a'*40, 'njoy_sha256': 'c'*64,
                          'endf_parserpy_version': '0.19.0', 'njoy_release': '2016.78'})
        with tables.open_file(self.path, 'a') as f:
            write_ensemble_xs(f, summary, accepted_samples=3, metadata=self.metadata)
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)

    def test_polyatomic_pages_use_stored_component_and_native_xs(self):
        """Both selections use real HDF5 readers but synthetic test arrays."""
        for atom, companion in [('H', 'C'), ('C', 'H')]:
            with self.subTest(atom=atom):
                self._compound(atom)
                self._write_vdos()
                self._write_component_thermo()
                self._write_component_xs()
                before = self.path.read_bytes(), self.manifest.read_bytes()
                outputs = doc.generate(self.root)
                page = (self.root / 'docs/materials' / (self.path.stem + '.html')).read_text()
                self.assertIn(f'<h1>Polyethylene — {atom}</h1>', page)
                self.assertIn(f'Dataset: <strong>polyethylene_{atom}</strong>', page)
                self.assertIn(f'Fixed companion species: {companion}.', page)
                self.assertIn(f'Cross sections in barns per selected principal {atom} atom', page)
                self.assertIn('NCrystal 4.4.6: native MF7 generation from the intact compound', page)
                self.assertIn('NJOY 2016.78: THERMR', page)
                self.assertIn('Not whole-compound cross sections.', page)
                self.assertNotIn('direct model XS from reconstructed NCMAT', page)
                self.assertIn(hashlib.sha256(before[0]).hexdigest(), page)
                self.assertIn(f'href="../../materials/polyethylene_{atom.lower()}.h5"', page)
                self.assertEqual(page.count('data:image/svg+xml;base64,'), 10)
                self.assertEqual(page.count('<h2>'), 5)
                self.assertEqual(page.count('class="temperature-panel"'), 8)
                self.assertIn(f'Selected {atom} atom basis', page)
                self.assertIn('1.125' if atom == 'H' else '12.125', page)
                self.assertIn('id="temperature-tables"', page)
                self.assertIn('SD [%]', page)
                self.assertEqual(outputs, doc.generate(self.root, check=True))
                self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)

    def test_polyatomic_pending_and_ambiguous_xs(self):
        """Missing coverage stays pending; unattributed coverage cannot be relabeled."""
        self._compound('H')
        doc.generate(self.root)
        page = self.root / 'docs/materials/polyethylene_h.html'
        before = page.read_bytes()
        self.assertIn(b'Characterization pending', before)
        self.assertNotIn(b'xs-temperature-panels', before)
        self._write_component_xs()
        with tables.open_file(self.path, 'a') as f:
            node = f.root.ensemble.cross_sections
            records = json.loads(node._v_attrs.provenance_json)
            for record in records:
                for key in ('mf7_generation_engine', 'mf7_generation_runtime', 'selected_component', 'xs_basis'):
                    del record[key]
            # Keep valid NJOY storage provenance, but without a selected basis.
            f.create_group(f.root.reconstruction, 'njoy')
            f.create_array(f.root.reconstruction.njoy, 'parameters_json', np.frombuffer(b'{}', dtype=np.uint8))
            node._v_attrs.provenance_json = json.dumps(records)
        self.entry['available_engines'] = ['ncrystal', 'njoy']
        self.manifest.write_text(json.dumps({'materials': [self.entry]}))
        with self.assertRaisesRegex(ValueError, 'selected principal atom'):
            doc.generate(self.root)
        self.assertEqual(page.read_bytes(), before)

    def test_compound_identity_mismatch_is_rejected(self):
        """Reject incorrect selected records without guessing from the filename."""
        self._compound('C')
        with tables.open_file(self.path, 'a') as f:
            node = f.root.reconstruction.ncrystal.parameters_json
            record = json.loads(node.read().tobytes())
            record['atom_label'] = 'H'
            node.remove()
            f.create_array(f.root.reconstruction.ncrystal, 'parameters_json',
                           np.frombuffer(json.dumps(record).encode(), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, 'component identity'):
            doc.generate(self.root)

    def test_pdos_style_and_display_units(self):
        energy = np.array([0., .01, .02])
        density = np.array([0., 100., 0.])
        figure = doc.reference_figure('Testium', energy, density)
        self.assertIn('Energy [meV]', figure)
        self.assertIn('Phonon spectrum [1/meV]', figure)
        self.assertIn('>Reference</text>', figure)
        self.assertIn('>20</text>', figure)
        self.assertIn('>0.1</text>', figure)
        root = ElementTree.fromstring(figure)
        ns = {'svg': 'http://www.w3.org/2000/svg'}
        curve = root.find('.//svg:polyline', ns)
        self.assertEqual(curve.attrib['stroke'], 'black')
        self.assertEqual(curve.attrib['stroke-width'], '2')
        self.assertEqual(len(curve.attrib['points'].split()), len(energy))
        np.testing.assert_array_equal(energy, [0., .01, .02])
        np.testing.assert_array_equal(density, [0., 100., 0.])

    def _write_vdos(self):
        from dataset_generation.persistence.ensemble_vdos import write_ensemble_vdos
        energy = np.array([0., .01, .02, .03, .04])
        values = np.array([[0., 95., 5., 0., 0.], [0., 90., 10., 0., 0.],
                           [0., 0., 0., 100., 0.]])
        with tables.open_file(self.path, 'a') as f:
            write_ensemble_vdos(f, dict(energy_ev=energy, mean_per_ev=values.mean(axis=0),
                std_per_ev=values.std(axis=0), min_per_ev=values.min(axis=0),
                max_per_ev=values.max(axis=0)), accepted_samples=3)
            self.metadata['has_ensemble_vdos'] = True
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)

    def test_stored_vdos_page_and_pages_artifact(self):
        from base64 import b64encode
        from tools.build_material_site import build
        doc.generate(self.root)
        page = self.root/'docs/materials/testium.html'
        figures = self.root/'docs/materials/figures/testium'
        reference = (figures/'reference_vdos.svg').read_bytes()
        self.assertIn('Energy-resolved VDOS characterization — pending', page.read_text())
        self.assertNotIn('central 90%', page.read_text())
        self._write_vdos()
        before = self.path.read_bytes(), self.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'stale'):
            doc.generate(self.root, check=True)
        outputs = doc.generate(self.root)
        self.assertEqual(outputs, doc.generate(self.root, check=True))
        svg = (figures/'ensemble_vdos.svg').read_bytes()
        ElementTree.fromstring(svg)
        encoded = 'data:image/svg+xml;base64,' + b64encode(svg).decode('ascii')
        html = page.read_text()
        self.assertIn(encoded, html)
        self.assertEqual(html.count('data:image/svg+xml;base64,'), 2)
        self.assertIn('Energy-resolved VDOS characterization</summary>', html)
        self.assertIn('All 3 accepted stochastic spectra, equally weighted', html)
        self.assertIn('not percentile intervals', html)
        self.assertNotIn('Energy-resolved VDOS characterization — pending', html)
        self.assertEqual((figures/'reference_vdos.svg').read_bytes(), reference)
        dest = self.root/'site'
        build(self.root, dest, 'a'*64)
        self.assertIn(encoded, (dest/'materials/testium.html').read_text())
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)
        # Replacing a dataset by a historical one removes only owned stale figures.
        with tables.open_file(self.path, 'a') as f:
            f.remove_node('/ensemble/vdos', recursive=True)
            self.metadata.pop('has_ensemble_vdos')
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)
        with self.assertRaisesRegex(ValueError, 'stale'):
            doc.generate(self.root, check=True)
        doc.generate(self.root)
        self.assertFalse((figures/'ensemble_vdos.svg').exists())
        self.assertEqual((figures/'reference_vdos.svg').read_bytes(), reference)
        self.assertIn('Energy-resolved VDOS characterization — pending', page.read_text())
        doc.generate(self.root, check=True)

    def _write_xs(self, *, engine='ncrystal'):
        """Write a realistic-shape synthetic coverage summary through the production writer."""
        from dataset_generation.persistence.ensemble_cross_sections import write_ensemble_xs
        from tests.generator_tests.fixtures.cross_sections import xs_summary
        self.metadata.update(tara_version='1.1.17', tara_commit='a'*40,
                             has_ensemble_cross_sections=True)
        summary = xs_summary(self.metadata, accepted=3, requested=2)
        profile = .3 + np.sqrt(.01 / summary['energy_ev'])
        for channel in ('total', 'inelastic'):
            mean = summary[channel]['mean'] * profile
            summary[channel].update(reference=1.15*mean, mean=mean,
                                     std=.09*mean, min=.8*mean, max=1.2*mean)
        if engine == 'njoy':
            self.metadata['external_sources'] = {'sources': {'neutron_endf': {'sha256':'b'*64}}}
            self.entry['available_engines'] = ['ncrystal', 'njoy']
            self.manifest.write_text(json.dumps({'materials':[self.entry]}))
            for record in summary['provenance']:
                record.update(engine='njoy', input_kind='generated_mf7_endf', principal_atom_count=1,
                              base_endf_sha256='b'*64, processing_emax_ev=5., nbin=16, tolerance=.001,
                              runtime={'engine':'njoy', 'tara_version':'1.1.17', 'tara_commit':'a'*40,
                                       'njoy_sha256':'c'*64, 'endf_parserpy_version':'0.19.0',
                                       'njoy_release':'2016.78'})
        with tables.open_file(self.path, 'a') as f:
            if engine == 'njoy':
                f.create_group(f.root.reconstruction, 'njoy')
            f.create_array(f.root.reconstruction._f_get_child(engine), 'parameters_json',
                           np.frombuffer(b'{}', dtype=np.uint8))
            write_ensemble_xs(f, summary, accepted_samples=3, metadata=self.metadata)
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)
        return summary

    def test_stored_xs_all_temperatures_and_standalone_page(self):
        from base64 import b64encode
        from tools.build_material_site import build
        from tools import ensemble_xs_documentation as xs_doc

        doc.generate(self.root)
        page = self.root/'docs/materials/testium.html'
        figures = self.root/'docs/materials/figures/testium'
        reference = (figures/'reference_vdos.svg').read_bytes()
        self.assertIn('Characterization pending', page.read_text())
        self.assertNotIn('xs-temperature-panels', page.read_text())
        summary = self._write_xs()
        before = self.path.read_bytes(), self.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'stale'):
            doc.generate(self.root, check=True)
        outputs = doc.generate(self.root)
        self.assertEqual(outputs, doc.generate(self.root, check=True))
        html = page.read_text()
        self.assertIn('Approximate cross-section variability', html)
        self.assertIn('2 of 3 accepted stochastic samples', html)
        self.assertIn('Kennard–Stone coverage', html)
        self.assertIn('not the complete ensemble XS distribution', html)
        self.assertIn('not guaranteed to contain all accepted samples', html)
        self.assertIn('NCrystal 4.4.6', html)
        self.assertIn('not calculated from delivered ENDF files', html)
        self.assertIn('barns per atom', html)
        self.assertIn('Cross-section calculation temperature', html)
        self.assertIn('temperature-tables', html)  # existing independent selector
        self.assertEqual(html.count('data:image/svg+xml;base64,'), 9)
        for index, temperature in enumerate(summary['temperatures_k']):
            self.assertIn(f'id="xs-temperature-{index}"', html)
            self.assertIn(f'<summary>{temperature:g} K</summary>', html)
            for channel, label in xs_doc.CHANNEL_LABELS.items():
                name = f'ensemble_xs_{channel}_t_{index:04d}.svg'
                raw = (figures/name).read_bytes()
                self.assertTrue(raw.startswith(doc.MARKER.encode()))
                svg = ElementTree.fromstring(raw)
                self.assertEqual(svg.attrib['width'], '780')
                self.assertIn(f'{label} — {temperature:g} K', svg.attrib['aria-label'])
                for field, length in (('reference',1000), ('mean',1000),
                                      ('range-band',2000), ('sd-band',2000)):
                    line = svg.find(f'.//*[@id="xs-{channel}-t{index:04d}-{field}"]')
                    points = line.attrib['points'].split()
                    self.assertEqual(len(points), length)
                    self.assertEqual(points[0].split(',')[0], '104.00')
                    self.assertEqual(points[999].split(',')[0], '750.00')
                self.assertIn(b64encode(raw).decode('ascii'), html)
        self.assertEqual((figures/'reference_vdos.svg').read_bytes(), reference)
        dest = self.root/'site'
        build(self.root, dest, 'a'*64)
        self.assertIn('xs-temperature-panels', (dest/'materials/testium.html').read_text())
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)
        # Historical replacement removes only generated XS assets.
        with tables.open_file(self.path, 'a') as f:
            f.remove_node('/ensemble/cross_sections', recursive=True)
            self.metadata.pop('has_ensemble_cross_sections')
            f.root._v_attrs.metadata_json = json.dumps(self.metadata)
        authored = figures/'authored.svg'
        authored.write_text('keep')
        with self.assertRaisesRegex(ValueError,'stale'):
            doc.generate(self.root, check=True)
        doc.generate(self.root)
        self.assertFalse(list(figures.glob('ensemble_xs_*.svg')))
        self.assertEqual(authored.read_text(), 'keep')
        self.assertNotIn('xs-temperature-panels', page.read_text())
        self.assertIn('Characterization pending', page.read_text())

    def test_xs_njoy_provenance_is_displayed_without_ncrystal_claim(self):
        self._write_xs(engine='njoy')
        doc.generate(self.root)
        page=(self.root/'docs/materials/testium.html').read_text()
        self.assertIn('NJOY 2016.78: generated MF7 and THERMR', page)
        self.assertIn('native principal-scatterer convention', page)
        self.assertIn('NATOM = 1', page)
        self.assertNotIn('direct model XS from reconstructed NCMAT', page)

    def test_invalid_xs_fails_without_rewriting_documentation(self):
        self._write_xs()
        doc.generate(self.root)
        page=self.root/'docs/materials/testium.html'
        before=page.read_bytes()
        with tables.open_file(self.path, 'a') as f:
            f.root.ensemble.cross_sections.selected_sample_ids[0,1] = 1
        dataset=self.path.read_bytes()
        with self.assertRaisesRegex(ValueError,'selected original sample IDs'):
            doc.generate(self.root)
        self.assertEqual(page.read_bytes(), before)
        self.assertEqual(self.path.read_bytes(), dataset)

    def test_invalid_vdos_fails_without_rewriting_documentation(self):
        self._write_vdos()
        doc.generate(self.root)
        page = self.root/'docs/materials/testium.html'
        before = page.read_bytes()
        with tables.open_file(self.path, 'a') as f:
            f.root.ensemble.vdos._v_attrs.accepted_samples = 2
        dataset = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'population mismatch'):
            doc.generate(self.root)
        self.assertEqual(page.read_bytes(), before)
        self.assertEqual(self.path.read_bytes(), dataset)
        with tables.open_file(self.path, 'a') as f:
            f.root.ensemble.vdos._v_attrs.accepted_samples = 3
            f.remove_node('/ensemble/vdos', recursive=True)
        with self.assertRaisesRegex(ValueError, 'flag or group'):
            doc.generate(self.root)
        self.assertEqual(page.read_bytes(), before)

    def test_vdos_summary_in_legacy_markdown(self):
        self.metadata.pop('temperature_model')
        self.entry.pop('temperature_model')
        self.manifest.write_text(json.dumps({'materials':[self.entry]}))
        self._write_vdos()
        doc.generate(self.root)
        page = (self.root/'docs/materials/testium.md').read_text()
        self.assertIn('figures/testium/ensemble_vdos.svg', page)
        self.assertIn('All 3 accepted stochastic spectra, equally weighted', page)
        self.assertIn('not percentile intervals', page)
        doc.generate(self.root, check=True)

    def test_check_is_read_only_and_detects_stale_output(self):
        with self.assertRaisesRegex(ValueError,'stale'):
            doc.generate(self.root,check=True)
        self.assertFalse((self.root/'docs/materials/testium.md').exists())
        doc.generate(self.root)
        p=self.root/'docs/materials/testium.html'; p.write_text(p.read_text()+'stale')
        with self.assertRaisesRegex(ValueError,'stale'):
            doc.generate(self.root,check=True)
        self.assertTrue(p.read_text().endswith('stale'))
        doc.generate(self.root,selected='testium')
        doc.generate(self.root,check=True)

    def test_manifest_mismatch_and_duplicate_ids_rejected(self):
        self.entry['nuclear_data_library']='Wrong'
        self.manifest.write_text(json.dumps({'materials':[self.entry]}))
        with self.assertRaisesRegex(ValueError,'catalogue differs'):
            doc.generate(self.root)
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            catalogue.material_ids([self.entry,self.entry])
        with self.assertRaisesRegex(ValueError,'Invalid'):
            catalogue.material_ids([{'material_id':'../private'}])

    def test_authored_page_and_symlink_are_not_overwritten(self):
        p=self.root/'docs/materials/testium.html'; p.parent.mkdir(); p.write_text('authored page')
        with self.assertRaisesRegex(ValueError,'non-generated'):
            doc.generate(self.root)
        self.assertEqual(p.read_text(),'authored page')
        p.unlink(); p.symlink_to(self.manifest)
        with self.assertRaisesRegex(ValueError,'Symbolic link'):
            doc.generate(self.root)

    def test_obsolete_generated_outputs_only_are_removed(self):
        doc.generate(self.root)
        authored=self.root/'docs/materials/authored.md'; authored.write_text('keep')
        unrelated=self.root/'docs/unrelated.md'; unrelated.write_text(doc.MARKER+'\nOutside material documentation')
        other_figures=self.root/'docs/figures/testium'; other_figures.mkdir(parents=True)
        other_figure=other_figures/'keep.svg'; other_figure.write_text(doc.MARKER+'\nOutside material figures')
        self.manifest.write_text('{"materials": []}')
        with self.assertRaisesRegex(ValueError,'stale'):
            doc.generate(self.root,check=True)
        doc.generate(self.root)
        self.assertFalse((self.root/'docs/materials/testium.md').exists())
        self.assertFalse((self.root/'docs/materials/testium.html').exists())
        self.assertEqual(authored.read_text(),'keep')
        self.assertTrue(unrelated.is_file())
        self.assertTrue(other_figure.is_file())
        self.assertFalse((self.root/'docs/materials/figures/testium/reference_vdos.svg').exists())
        doc.generate(self.root,check=True)

    def test_fixed_vdos_migration_removes_only_owned_outputs(self):
        doc.generate(self.root)
        pages = self.root / 'docs/materials'
        obsolete = pages / 'testium.md'
        obsolete.write_text(doc.MARKER + '\nPrevious generated fallback')
        unrelated = pages / 'another.md'
        unrelated.write_text(doc.MARKER + '\nAnother material')
        html = (pages / 'testium.html').read_bytes()
        figures = pages / 'figures/testium'
        reference = (figures / 'reference_vdos.svg').read_bytes()
        obsolete_figures = [figures / name for name in (
            'cv_distribution.svg', 'entropy_distribution.svg',
            'internal_energy_distribution.svg', 'msd_distribution.svg',
            'cv_temperature.svg', 'msd_temperature.svg')]
        for path in obsolete_figures:
            path.write_text(doc.MARKER + '\nPrevious generated figure')
        authored_figure = figures / 'authored.svg'
        authored_figure.write_text('<svg/>')
        other_figures = pages / 'figures/another'
        other_figures.mkdir()
        other = other_figures / 'cv_distribution.svg'
        other.write_text(doc.MARKER + '\nOther material')
        before = self.path.read_bytes(), self.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'stale'):
            doc.generate(self.root, selected='testium', check=True)
        self.assertTrue(obsolete.exists())
        self.assertTrue(all(path.exists() for path in obsolete_figures))
        doc.generate(self.root, selected='testium')
        self.assertFalse(obsolete.exists())
        self.assertTrue(unrelated.exists())
        self.assertEqual((pages / 'testium.html').read_bytes(), html)
        self.assertTrue(all(not path.exists() for path in obsolete_figures))
        self.assertEqual((figures / 'reference_vdos.svg').read_bytes(), reference)
        self.assertEqual(authored_figure.read_text(), '<svg/>')
        self.assertTrue(other.exists())
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)
        obsolete.write_text('Authored notes')
        doc.generate(self.root)
        self.assertEqual(obsolete.read_text(), 'Authored notes')
        self.assertFalse(unrelated.exists())
        doc.generate(self.root, check=True)

    def test_symbolic_link_in_material_documentation_root_is_rejected(self):
        pages=self.root/'docs/materials'
        pages.symlink_to(self.root/'materials',target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'symbolic link'):
            doc.generate(self.root)
        pages.unlink(); pages.mkdir()
        (pages/'figures').symlink_to(self.root/'materials',target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'symbolic link'):
            doc.generate(self.root)
        self.assertFalse((self.root/'materials/testium.md').exists())

    def test_stored_summary_renderer_uses_reader_results(self):
        # Exercise the presentation contract with supplied reader results; the
        # existing generator reader tests qualify the HDF5 statistics themselves.
        cols=[('zero_point_energy',None,'meV/atom')]+[(name,t,unit) for t in (293.6,600.) for name,unit in [('cv','J/(mol*K)'),('msd','angstrom^2')]]
        ref={'atom_label':'X','reference_format':'ncmat','mass_amu':12.,'mass_source':'ncmat_resolved_atomdata','msd_convention':'one_dimensional','tara_version':'test','temperatures_k':[293.6,600.],'temperature_independent':{'values':[2.]},'temperature_dependent':{'values':[[2.,2.],[2.,2.]]}}
        stats=[{'physical':{'percentile_levels':[5.,50.,95.],'percentiles':[1.,2.,3.],'median':2.,'standard_deviation':.5}} for _ in cols]
        hist=[{'physical_bin_edges':[1.,2.,3.],'counts':[1,2],'reference_value':2.,'degenerate':False} for _ in cols]
        with tables.open_file(self.path,'a') as f:
            f.create_group(f.root.reference,'thermodynamics'); e=f.create_group('/','ensemble');f.create_group(e,'thermodynamics')
        modules={'dataset_generation.persistence.reference_thermodynamics':SimpleNamespace(read_reference_thermodynamics=lambda f:ref),'dataset_generation.persistence.ensemble_thermodynamics':SimpleNamespace(read_ensemble_thermodynamics=lambda f,accepted_samples:(stats,hist)),'dataset_generation.analysis.thermodynamic_definitions':SimpleNamespace(PROPERTY_COLUMNS=cols)}
        with patch.dict(sys.modules,modules):
            page,figures=doc.render_material(self.path,self.entry)
        self.assertIn('All 3 accepted stochastic spectra',page)
        self.assertIn('Zero-point energy [meV/atom]',page)
        self.assertIn('SD [%]',page)
        self.assertIn('−50.00',page)
        self.assertIn('+50.00',page)
        self.assertIn('25.00',page)
        self.assertIn('<h3>Temperature-independent properties</h3>',page)
        self.assertIn('293.6 K',page)
        self.assertIn('600 K',page)
        self.assertIn('<script>',page)
        self.assertIn('aria-pressed',page)
        self.assertIn('active-temperature-table',page)
        self.assertIn('.temperature-controls{display:flex;flex-flow:row nowrap;',page)
        self.assertIn("controls.className = 'temperature-controls'",page)
        self.assertIn("table.tBodies[0].replaceWith(panel.querySelector('tbody').cloneNode(true))",page)
        self.assertNotIn('active.replaceChildren',page)
        self.assertEqual(set(figures), {'reference_vdos.svg'})
        self.assertEqual(page.count('data:image/svg+xml;base64,'), 1)
        self.assertNotIn('Distributions at', page)
        for svg in figures.values():
            ElementTree.fromstring(svg)

    def test_fixed_vdos_policy_and_relative_statistics(self):
        from tools import fixed_vdos_documentation as fixed
        self.assertTrue(fixed.applies(self.metadata))
        self.assertFalse(fixed.applies({**self.metadata, 'state':'liquid'}))
        self.assertFalse(fixed.applies({**self.metadata, 'temperature_model':'temperature_dependent'}))
        s = {'percentile_levels':[5.,50.,95.], 'percentiles':[-3.,-2.,-1.], 'median':-2., 'standard_deviation':.5}
        self.assertEqual(fixed.relative_statistics(-2.,s), ('−50.00','0.00','+50.00','25.00'))
        self.assertEqual(fixed.relative_statistics(0.,s), ('N/A',)*4)
        self.assertIn('&lt;script&gt;', fixed.table(['Property'], [['<script>']]))

    def test_pages_artifact_contains_only_current_public_documentation(self):
        from tools.build_material_site import build
        doc.generate(self.root)
        authored = self.root/'docs/materials/private.html'
        authored.write_text('must not be published')
        before = self.path.read_bytes(), self.manifest.read_bytes()
        dest = self.root/'site'
        revision = 'a' * 64
        build(self.root, dest, revision)
        self.assertEqual({str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()},
                         {'index.html', 'materials/testium.html'})
        html = (dest/'materials/testium.html').read_text()
        self.assertIn(f'/raw/{revision}/materials/testium.h5', html)
        self.assertIn(f'/blob/{revision}/README.md#', html)
        self.assertNotIn('../../materials/testium.h5', html)
        self.assertIn('materials/testium.html', (dest/'index.html').read_text())
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)
        with self.assertRaisesRegex(ValueError, 'new directory'):
            build(self.root, dest, revision)
        with self.assertRaisesRegex(ValueError, 'exact nonzero'):
            build(self.root, self.root/'bad-site', 'main')

    def test_legacy_model_keeps_static_page_and_removes_owned_html(self):
        doc.generate(self.root)
        self.metadata.pop('temperature_model')
        self.entry.pop('temperature_model')
        with tables.open_file(self.path,'a') as f:
            f.root._v_attrs.metadata_json=json.dumps(self.metadata)
        self.manifest.write_text(json.dumps({'materials':[self.entry]}))
        doc.generate(self.root)
        self.assertFalse((self.root/'docs/materials/testium.html').exists())
        self.assertIn('Consult the recorded sampling temperature', (self.root/'docs/materials/testium.md').read_text())
        doc.generate(self.root,check=True)
        from tools.build_material_site import build
        dest = self.root/'legacy-site'
        build(self.root, dest, 'a'*64)
        self.assertIn('/docs/materials/testium.md', (dest/'index.html').read_text())
        self.assertFalse((dest/'materials/testium.html').exists())

    def test_combined_site_preserves_preview_and_material_urls(self):
        from tools.build_publication_site import build
        doc.generate(self.root)
        (self.root/'logo').mkdir()
        for name in ('logo_mod.png', 'logo_2.jpg', 'aprende_logo.png'):
            (self.root/'logo'/name).write_bytes(name.encode())
        preview = '<html>' + ''.join(f'<img src="../../logo/{name}">' for name in
                                     ('logo_mod.png', 'logo_2.jpg', 'aprende_logo.png')) + '</html>'
        (self.root/'docs/preview').mkdir()
        (self.root/'docs/preview/public-interface.html').write_text(preview)
        (self.root/'docs/preview/request-backend.mjs').write_text('export const simulated = true;')
        (self.root/'docs/materials/private.html').write_text('not published')
        before = self.path.read_bytes(), self.manifest.read_bytes()
        destination = self.root/'combined-site'
        revision = 'a' * 64
        build(self.root, destination, revision)
        self.assertEqual({p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()},
                         {'index.html', 'catalogue.html', 'example-report.html', 'request-backend.mjs', 'materials/testium.html',
                          'logo/logo_mod.png', 'logo/logo_2.jpg', 'logo/aprende_logo.png'})
        self.assertEqual((destination/'index.html').read_text(), preview.replace('../../logo/', './logo/'))
        self.assertIn('materials/testium.html', (destination/'catalogue.html').read_text())
        self.assertIn('Illustrative report — synthetic data only', (destination/'example-report.html').read_text())
        self.assertIn(f'/raw/{revision}/materials/testium.h5', (destination/'materials/testium.html').read_text())
        self.assertEqual((self.path.read_bytes(), self.manifest.read_bytes()), before)
        with self.assertRaisesRegex(ValueError, 'new directory'):
            build(self.root, destination, revision)
        with self.assertRaisesRegex(ValueError, 'exact nonzero'):
            build(self.root, self.root/'bad-site', 'main')
        self.assertFalse((self.root/'bad-site').exists())
