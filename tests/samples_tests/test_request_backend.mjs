import {test} from 'node:test';
import assert from 'node:assert/strict';
import {STAGES, STAGE_DETAILS, createSimulationBackend, validateRequest, thermalScatteringRows,
  formatArchiveSize, archiveFilename, archiveTreeEntries, renderArchiveTree, stageState,
  formatElapsed, reportViewHTML} from '../../docs/preview/request-backend.mjs';

const input = {material: 'graphite', temperature_k: 293.6, count: 10};

test('input validation preserves the three scientific inputs', () => {
  assert.deepEqual(validateRequest(input), input);
  assert.deepEqual(validateRequest({...input, count:1000}), {...input, count:1000});
  for (const change of [{material:'liquid'}, {temperature_k:0}, {temperature_k:Infinity},
    {temperature_k:'293.6'}, {count:0}, {count:1001}, {count:Number.MAX_SAFE_INTEGER + 1}, {count:2.5}]) {
    assert.throws(() => validateRequest({...input, ...change}));
  }
});

test('simulation exposes ordered stages, separate progress and ACE phase', async () => {
  let clock = 0;
  const backend = createSimulationBackend({now: () => clock});
  const {id} = await backend.submit(input);
  const checkpoints = [
    [0, STAGES[0], null, null], [900, STAGES[1], null, null],
    [1800, STAGES[2], 0, null], [2900, STAGES[2], 50, null],
    [4000, STAGES[3], 0, null], [5100, STAGES[3], 50, null],
    [6200, STAGES[3], 100, 'ace'], [7100, STAGES[4], null, null],
    [8000, null, null, null],
  ];
  for (const [time, stage, progress, phase] of checkpoints) {
    clock = time;
    const status = await backend.getStatus(id);
    assert.deepEqual(status, {id, request: input, mode: 'simulation',
      state: stage === null ? 'succeeded' : 'running', stage,
      progress_percent: progress, phase, error: null, download_available: false});
    assert.equal(await backend.getDownload(id), null);
    assert.equal(await backend.getReport(id), null);
  }
});

test('reject invalid and overlapping requests, allow a new completed preview', async () => {
  let clock = 0;
  const backend = createSimulationBackend({now: () => clock});
  await assert.rejects(backend.submit({...input, count: 0}));
  await assert.rejects(backend.submit({...input, count: 11}), /preview accepts/);
  await assert.rejects(backend.getStatus('unknown'));
  await assert.rejects(backend.getDownload('unknown'));
  const {id} = await backend.submit(input);
  await assert.rejects(backend.submit(input));
  const status = await backend.getStatus(id);
  status.request.count = 999;
  assert.equal((await backend.getStatus(id)).request.count, 10);
  clock = 8000;
  const next = await backend.submit({...input, count: 1});
  assert.notEqual(next.id, id);
  assert.equal((await backend.getStatus(next.id)).request.count, 1);
  await assert.rejects(backend.getStatus(id));
});

test('local adapter authenticates same-origin requests and downloads only a validated result', async () => {
  const {createLocalBackend} = await import('../../docs/preview/request-backend.mjs');
  const localInput = {...input, count: 11};
  let done = false;
  const calls = [];
  const backend = createLocalBackend('test-token', {
    fetcher: async (path, options) => {
      calls.push([path, options]);
      assert.equal(options.headers['X-TARA-Session'], 'test-token');
      if (path === '/api/requests') {
        assert.equal(options.method, 'POST');
        assert.deepEqual(JSON.parse(options.body), localInput);
        return {ok: true, json: async () => ({id: 'local-id'})};
      }
      if (path.endsWith('/download')) return {ok: true, blob: async () => 'zip'};
      return {ok: true, json: async () => ({state: done ? 'succeeded' : 'running', download_available: done})};
    }, makeDownloadURL: blob => `blob:${blob}`,
  });
  const {id} = await backend.submit(localInput);
  assert.equal(id, 'local-id');
  assert.equal(await backend.getDownload(id), null);
  assert.equal(calls.length, 2);
  done = true;
  assert.equal(await backend.getDownload(id), 'blob:zip');
  assert.equal(calls.at(-1)[0], '/api/requests/local-id/download');
});

test('local adapter propagates server errors', async () => {
  const {createLocalBackend} = await import('../../docs/preview/request-backend.mjs');
  const backend = createLocalBackend('test-token', {fetcher: async () => ({ok: false, status: 409,
    json: async () => ({error: 'A local calculation is already running.'})})});
  await assert.rejects(backend.submit(input), /already running/);
});


test('only the local adapter sends an authenticated shutdown request', async () => {
  const {createLocalBackend} = await import('../../docs/preview/request-backend.mjs');
  const backend = createLocalBackend('test-token', {fetcher: async (path, options) => {
    assert.equal(path, '/api/close');
    assert.equal(options.method, 'POST');
    assert.equal(options.headers['X-TARA-Session'], 'test-token');
    return {ok: true, json: async () => ({closed: true})};
  }});
  assert.deepEqual(await backend.close(), {closed: true});
  assert.equal(createSimulationBackend().close, undefined);
});

const resultSummary = {
  material: 'graphite', material_state: 'solid', temperature_k: 293.6,
  encoded_temperatures_k: [293.6], sample_count: 2, reference_included: true, ace_export_index: 1, reference_library: 'JEFF-4.0',
  engine: 'njoy', tara_version: '1.1.10', archive_bytes: 1044377,
};

test('solid summary matches the requested row order without encoded temperatures', () => {
  assert.deepEqual(thermalScatteringRows(resultSummary), [
    ['Material', 'graphite'], ['Requested temperature', '293.6 K'],
    ['Stochastic samples', 2], ['Reference evaluation', 'Included'], ['Reference library', 'JEFF-4.0'],
    ['Processing engine', 'NJOY'], ['TARA version', '1.1.10'], null,
    ['ENDF structure and temperature', 'Passed'], ['NJOY ACE conversion', 'Passed (sample 1)'],
    null, ['ZIP size', '1.04 MB'],
  ]);
});

test('liquid summary includes encoded temperatures immediately after the request', () => {
  const rows = thermalScatteringRows({...resultSummary, material: 'fixture-liquid',
    material_state: 'liquid', temperature_k: 300, encoded_temperatures_k: [299.9, 300]});
  assert.deepEqual(rows.slice(0, 3), [
    ['Material', 'fixture-liquid'], ['Requested temperature', '300 K'],
    ['Encoded temperature(s)', '299.9, 300 K'],
  ]);
  assert.equal(rows.length, thermalScatteringRows(resultSummary).length + 1);
});

test('ZIP sizes use readable decimal units', () => {
  for (const [bytes, expected] of [[999, '999 bytes'], [1000, '1.00 kB'],
      [1044377, '1.04 MB'], [2500000000, '2.50 GB']]) {
    assert.equal(formatArchiveSize(bytes), expected);
  }
});

test('download filename reflects the validated scientific request', () => {
  assert.equal(archiveFilename(input), 'graphite_293.6K_10_samples.zip');
  assert.equal(archiveFilename({...input, temperature_k: 600, count: 1}), 'graphite_600K_1_samples.zip');
  assert.throws(() => archiveFilename({...input, material: '../graphite'}));
});


test('shared scientific stage descriptions follow the production request contract', () => {
  assert.deepEqual(STAGE_DETAILS.map(([id]) => id), [
    'validate_request', 'filter_dataset', 'generate_endf', 'validate_endf', 'publish_results',
  ]);
  assert.deepEqual(STAGE_DETAILS.map(([id]) => id), STAGES);
  assert.match(STAGE_DETAILS[1][2], /thermodynamic properties.*inliers/);
  assert.match(STAGE_DETAILS[2][2], /TARA and NJOY/);
  assert.match(STAGE_DETAILS[3][2], /ACE spot check on the first stochastic/);
});

test('both archive trees describe the production ZIP with bounded sample previews', () => {
  const root = ['report.html', 'manifest.json', 'ensemble.h5', 'export_ensemble', 'samples/'];
  for (const [count, tail] of [[1, []], [2, ['sample_2.endf']], [10, ['…', 'sample_10.endf']],
      [5000, ['…', 'sample_5000.endf']]]) {
    const expected = [...root, 'sample_0.endf (reference)', 'sample_1.endf', ...tail];
    const entries = archiveTreeEntries(count);
    assert.deepEqual(entries.map(row => row.name), expected);
    assert.deepEqual(entries.map(row => row.indent), expected.map((_, i) => i >= root.length));
    const document = {createElement: tag => ({tag, className: '', append(child) { this.child = child; }})};
    const tree = {ownerDocument: document, replaceChildren(...rows) { this.rows = rows; }};
    renderArchiveTree(tree, count);
    assert.deepEqual(tree.rows.map(row => row.child.textContent), expected);
    assert.deepEqual(tree.rows.map(row => row.className), entries.map(row => row.indent ? 'indent' : ''));
  }
  for (const count of [0, -1, 1.5, Infinity, '10']) assert.throws(() => archiveTreeEntries(count));
});

test('stage view shows only measured running progress and a distinct ACE phase', () => {
  const status = {state:'running', stage:'generate_endf', progress_percent:64, phase:'file_validation'};
  assert.deepEqual(stageState(status, 1), {state:'done', progress:null, ace:false, combined:false});
  assert.deepEqual(stageState(status, 2), {state:'active', progress:64, ace:false, combined:true});
  assert.deepEqual(stageState(status, 3), {state:'pending', progress:null, ace:false, combined:false});
  assert.deepEqual(stageState({...status, progress_percent:null}, 2), {state:'active', progress:null, ace:false, combined:true});
  const ace = {...status,stage:'validate_endf',phase:'ace',progress_percent:100};
  assert.deepEqual(stageState(ace, 3), {state:'active', progress:null, ace:true, combined:false});
  assert.equal(stageState({...ace,state:'failed'}, 3).state, 'failed');
  assert.equal(stageState({...ace,state:'failed'}, 4).state, 'pending');
  assert.ok(STAGES.every((_,i) => stageState({state:'succeeded'},i).state === 'done'));
  assert.ok(STAGES.every((_,i) => stageState(null,i).state === 'pending'));
  assert.equal(formatElapsed(3661.9), '01:01:01');
});

test('local report adapter gates both archived members and authenticates requests', async () => {
  const {createLocalBackend} = await import('../../docs/preview/request-backend.mjs');
  let done = false;
  const paths = [];
  const backend = createLocalBackend('test-token', {fetcher: async (path,options) => {
    assert.equal(options.headers['X-TARA-Session'], 'test-token');
    paths.push(path);
    if (path.endsWith('/report')) return {ok:true,text:async () => '<h1>Report</h1>'};
    if (path.endsWith('/manifest')) return {ok:true,blob:async () => 'manifest-bytes'};
    return {ok:true,json:async () => ({state:done?'succeeded':'running',download_available:done})};
  }});
  assert.equal(await backend.getReport('test'),null);
  assert.deepEqual(paths,['/api/requests/test']);
  done = true;
  assert.deepEqual(await backend.getReport('test'),{html:'<h1>Report</h1>',manifest:'manifest-bytes'});
  assert.deepEqual(paths.slice(1),['/api/requests/test','/api/requests/test/report','/api/requests/test/manifest']);
});

test('report browser view adapts only the relative manifest link', () => {
  const html = '<h1>Report</h1><a href="manifest.json">Manifest</a><a href="https://example.org">Project</a>';
  assert.equal(reportViewHTML(html,'blob:http://127.0.0.1/manifest'),
    html.replace('href="manifest.json"','href="blob:http://127.0.0.1/manifest" download="manifest.json"'));
  assert.throws(() => reportViewHTML(html,'https://evil.example'));
  assert.throws(() => reportViewHTML(html,'blob:bad"onclick="evil'));
});

test('local selected material is launch-bound and public simulation remains graphite', async () => {
  const {createLocalBackend} = await import('../../docs/preview/request-backend.mjs');
  const selected = {...input, material: 'polyethylene_h', count: 1};
  assert.throws(() => validateRequest(selected));
  assert.deepEqual(validateRequest(selected, selected.material), selected);
  assert.throws(() => archiveFilename(selected));
  assert.equal(archiveFilename(selected, selected.material), 'polyethylene_h_293.6K_1_samples.zip');
  await assert.rejects(createSimulationBackend().submit(selected));
  const adapter = createLocalBackend('test-token', {material: selected.material,
    fetcher: async (_, options) => {
      assert.deepEqual(JSON.parse(options.body), selected);
      return {ok: true, json: async () => ({id: 'selected'})};
    }});
  await assert.rejects(adapter.submit(input));
  assert.deepEqual(await adapter.submit(selected), {id: 'selected'});
});


test('material and atom resolve existing keys and presentation names without changing requests', async () => {
  const {materialGroups, resolveMaterial, datasetDisplay, createLocalBackend} = await import('../../docs/preview/request-backend.mjs');
  const catalogue = [{dataset:'graphite', material:'graphite', atom:'C', state:'solid'},
    {dataset:'polyethylene_h', material:'polyethylene', atom:'H', state:'solid'},
    {dataset:'polyethylene_c', material:'polyethylene', atom:'C', state:'solid'}];
  assert.deepEqual(materialGroups(catalogue), ['graphite', 'polyethylene']);
  assert.equal(datasetDisplay(resolveMaterial(catalogue, 'graphite', 'C')), 'graphite_C');
  assert.equal(datasetDisplay(resolveMaterial(catalogue, 'polyethylene', 'H')), 'polyethylene_H');
  assert.throws(() => resolveMaterial(catalogue, 'graphite', 'H'));
  const allowed = catalogue.map(row => row.dataset);
  const sent = [];
  const backend = createLocalBackend('token', {material: allowed, fetcher: async (_, options) => {
    sent.push(JSON.parse(options.body)); return {ok: true, json: async () => ({id:'request'})};
  }});
  for (const row of catalogue) await backend.submit({...input, material:row.dataset});
  assert.deepEqual(sent.map(row => row.material), allowed);
  await assert.rejects(backend.submit({...input, material:'polyethylene_H'}));
  await assert.rejects(backend.submit({...input, material:'water_h'}));
});
