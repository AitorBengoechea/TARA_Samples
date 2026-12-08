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
        page=(self.root/'docs/testium.md').read_text()
        self.assertIn('# Testium',page)
        self.assertIn('±2 meV',page)
        self.assertIn('Evidence for 2 meV shifts',page)
        self.assertIn('Characterization pending',page)
        self.assertIn(digest,page)
        self.assertIn('1–3',page)
        figure=self.root/'docs/figures/testium/reference_vdos.svg'
        ElementTree.parse(figure)
        self.assertEqual(outputs,doc.generate(self.root,check=True))
        self.assertEqual(digest,hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_check_is_read_only_and_detects_stale_output(self):
        with self.assertRaisesRegex(ValueError,'stale'):
            doc.generate(self.root,check=True)
        self.assertFalse((self.root/'docs/testium.md').exists())
        doc.generate(self.root)
        p=self.root/'docs/testium.md'; p.write_text(p.read_text()+'stale')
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
        p=self.root/'docs/testium.md'; p.write_text('authored page')
        with self.assertRaisesRegex(ValueError,'non-generated'):
            doc.generate(self.root)
        self.assertEqual(p.read_text(),'authored page')
        p.unlink(); p.symlink_to(self.manifest)
        with self.assertRaisesRegex(ValueError,'Symbolic link'):
            doc.generate(self.root)

    def test_obsolete_generated_outputs_only_are_removed(self):
        doc.generate(self.root)
        authored=self.root/'docs/authored.md'; authored.write_text('keep')
        self.manifest.write_text('{"materials": []}')
        with self.assertRaisesRegex(ValueError,'stale'):
            doc.generate(self.root,check=True)
        doc.generate(self.root)
        self.assertFalse((self.root/'docs/testium.md').exists())
        self.assertEqual(authored.read_text(),'keep')
        doc.generate(self.root,check=True)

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
        self.assertIn('Population: all 3 accepted',page)
        self.assertIn('meV/atom',page)
        self.assertIn('Population SD',page)
        for name in ('cv_distribution.svg','msd_distribution.svg','cv_temperature.svg','msd_temperature.svg'):
            ElementTree.fromstring(figures[name])
