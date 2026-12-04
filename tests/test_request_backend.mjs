import {test} from 'node:test';
import assert from 'node:assert/strict';
import {STAGES, createSimulationBackend, validateRequest} from '../docs/request-backend.mjs';

const input = {material: 'graphite', temperature_k: 293.6, count: 10};

test('input validation preserves the three scientific inputs', () => {
  assert.deepEqual(validateRequest(input), input);
  for (const change of [{material:'liquid'}, {temperature_k:0}, {temperature_k:Infinity},
    {temperature_k:'293.6'}, {count:0}, {count:11}, {count:2.5}]) {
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
  }
});

test('reject invalid and overlapping requests, allow a new completed preview', async () => {
  let clock = 0;
  const backend = createSimulationBackend({now: () => clock});
  await assert.rejects(backend.submit({...input, count: 0}));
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
  const {createLocalBackend} = await import('../docs/request-backend.mjs');
  let done = false;
  const calls = [];
  const backend = createLocalBackend('test-token', {
    fetcher: async (path, options) => {
      calls.push([path, options]);
      assert.equal(options.headers['X-TARA-Session'], 'test-token');
      if (path === '/api/requests') {
        assert.equal(options.method, 'POST');
        assert.deepEqual(JSON.parse(options.body), input);
        return {ok: true, json: async () => ({id: 'local-id'})};
      }
      if (path.endsWith('/download')) return {ok: true, blob: async () => 'zip'};
      return {ok: true, json: async () => ({state: done ? 'succeeded' : 'running', download_available: done})};
    }, makeDownloadURL: blob => `blob:${blob}`,
  });
  const {id} = await backend.submit(input);
  assert.equal(id, 'local-id');
  assert.equal(await backend.getDownload(id), null);
  assert.equal(calls.length, 2);
  done = true;
  assert.equal(await backend.getDownload(id), 'blob:zip');
  assert.equal(calls.at(-1)[0], '/api/requests/local-id/download');
});

test('local adapter propagates server errors', async () => {
  const {createLocalBackend} = await import('../docs/request-backend.mjs');
  const backend = createLocalBackend('test-token', {fetcher: async () => ({ok: false, status: 409,
    json: async () => ({error: 'A local calculation is already running.'})})});
  await assert.rejects(backend.submit(input), /already running/);
});
