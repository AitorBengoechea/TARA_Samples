// Public request contract. The simulation adapter never performs scientific work.
// Presentation only: describe the existing local NJOY workflow.
export const STAGE_DETAILS = Object.freeze([
  ['validate_request', 'Request validation', 'Check material, temperature and runtime requirements.'],
  ['filter_dataset', 'Statistical sample selection', 'Evaluate thermodynamic properties and select representative inliers.'],
  ['generate_endf', 'ENDF evaluation', 'Calculate thermal scattering laws using TARA and NJOY.'],
  ['validate_endf', 'Scientific verification', 'Check ENDF structure and encoded temperature for all evaluations; perform an NJOY ACE spot check on the first stochastic evaluation.'],
  ['publish_results', 'Report and archive publication', 'Package the verified evaluations, scientific report and portable ensemble.'],
].map(Object.freeze));
export const STAGES = Object.freeze(STAGE_DETAILS.map(([id]) => id));

export function validateRequest({material, temperature_k, count}, allowedMaterial = 'graphite') {
  if (!(Array.isArray(allowedMaterial) ? allowedMaterial.includes(material) : material === allowedMaterial) || !Number.isFinite(temperature_k) || temperature_k <= 0 ||
      !Number.isSafeInteger(count) || count < 1 || count > 1000) {
    throw new Error(`Select ${allowedMaterial}, enter a positive finite temperature and a whole sample count from 1 to 1000.`);
  }
  return {material, temperature_k, count};
}

// Decimal SI units for the displayed ZIP size; the status retains exact bytes.
export function formatArchiveSize(bytes) {
  const units = ['bytes', 'kB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let index = 0;
  while (value >= 1000 && index < units.length - 1) {
    value /= 1000;
    index++;
  }
  return index === 0 ? `${bytes} bytes` : `${value.toFixed(2)} ${units[index]}`;
}

// The GUI saves a descriptive copy; the local server retains its stable internal filename.
// Group presentation entries; only the underlying key enters scientific requests.
export function materialGroups(catalogue) {
  return [...new Set(catalogue.map(entry => entry.material))];
}

export function resolveMaterial(catalogue, material, atom) {
  const entry = catalogue.find(row => row.material === material && row.atom === atom);
  if (!entry) throw new Error('Select an available material and atom.');
  return entry;
}

export function datasetDisplay(entry) {
  return `${entry.material}_${entry.atom}`;
}

export function archiveFilename(input, material = 'graphite') {
  const request = validateRequest(input, material);
  return `${request.material}_${request.temperature_k}K_${request.count}_samples.zip`;
}

// Bounded display of the production ZIP contract, never a ZIP generator.
export function archiveTreeEntries(count) {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('Invalid sample count.');
  const root = ['report.html', 'manifest.json', 'ensemble.h5', 'export_ensemble', 'samples/'];
  const samples = ['sample_0.endf (reference)', 'sample_1.endf'];
  if (count > 2) samples.push('…');
  if (count > 1) samples.push(`sample_${count}.endf`);
  return [...root.map(name => ({name, indent: false})),
    ...samples.map(name => ({name, indent: true}))];
}

export function renderArchiveTree(container, count) {
  const rows = archiveTreeEntries(count).map(({name, indent}) => {
    const row = container.ownerDocument.createElement('div');
    if (indent) row.className = 'indent';
    const code = container.ownerDocument.createElement('code');
    code.textContent = name;
    row.append(code);
    return row;
  });
  container.replaceChildren(...rows);
}

// Presentation only: a summary is supplied after all scientific checks pass.
export function thermalScatteringRows(data) {
  return [
    ['Material', data.material],
    ...(data.selected_component ? [['Selected principal atom', data.selected_component]] : []),
    ['Requested temperature', `${data.temperature_k} K`],
    ...(data.material_state === 'liquid'
      ? [['Encoded temperature(s)', `${data.encoded_temperatures_k.join(', ')} K`]] : []),
    ['Stochastic samples', data.sample_count],
    ...(data.reference_included ? [['Reference evaluation', 'Included']] : []),
    ['Reference library', data.reference_library],
    ['Processing engine', data.engine.toUpperCase()],
    ['TARA version', data.tara_version],
    null,
    ['ENDF structure and temperature', 'Passed'],
    ['NJOY ACE conversion', data.ace_export_index === 1 ? 'Passed (sample 1)' : 'Passed'],
    null,
    ['ZIP size', formatArchiveSize(data.archive_bytes)],
  ];
}

// Derive the view from the actual backend status, never from a guessed duration.
export function stageState(status, index) {
  const current = status?.state === 'succeeded' ? STAGES.length : STAGES.indexOf(status?.stage);
  const state = index < current ? 'done' : index === current && status?.state === 'running'
    ? 'active' : index === current && status?.state === 'failed' ? 'failed' : 'pending';
  const progress = state === 'active' && (index === 2 || index === 3) && status.phase !== 'ace'
    && Number.isFinite(status.progress_percent) && status.progress_percent >= 0 && status.progress_percent <= 100
    ? status.progress_percent : null;
  return {state, progress, ace: state === 'active' && status.phase === 'ace',
    combined: index === 2 && state === 'active' && status.phase === 'file_validation'};
}

export function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  return [Math.floor(total / 3600), Math.floor(total / 60) % 60, total % 60]
    .map(value => String(value).padStart(2, '0')).join(':');
}

// A blob document cannot resolve a sibling ZIP member. Only adapt that link
// for the browser view; the report bytes in the archive remain untouched.
export function reportViewHTML(html, manifestURL) {
  if (!manifestURL.startsWith('blob:') || /["<>\s]/.test(manifestURL)) {
    throw new Error('Invalid manifest object URL.');
  }
  return html.replace('href="manifest.json"', `href="${manifestURL}" download="manifest.json"`);
}

// These durations are illustrative, not performance estimates.
const DURATIONS = [900, 900, 2200, 3100, 900];

export function createSimulationBackend({now = () => performance.now()} = {}) {
  let sequence = 0;
  let activeRequest;

  function lookup(id) {
    if (!activeRequest || activeRequest.id !== id) throw new Error('Unknown preview request.');
    return activeRequest;
  }

  // All adapter methods are asynchronous, including this local simulation.
  return {
    async submit(input) {
      const request = validateRequest(input);
      if (request.count > 10) throw new Error('The preview accepts 1–10 samples.');
      if (activeRequest && now() - activeRequest.started < DURATIONS.reduce((a, b) => a + b, 0)) {
        throw new Error('A preview request is already running.');
      }
      const id = `preview-${++sequence}`;
      activeRequest = {id, request, started: now()};
      return {id};
    },
    async getStatus(id) {
      const {request, started} = lookup(id);
      let elapsed = Math.max(0, now() - started);
      let index = 0;
      while (index < STAGES.length && elapsed >= DURATIONS[index]) elapsed -= DURATIONS[index++];
      const finished = index === STAGES.length;
      const measured = index === 2 || index === 3;
      // A validation percentage of 100 does not imply the ACE check has passed.
      const progress = measured ? Math.min(100, Math.floor(elapsed / 220) * 10) : null;
      return {
        id, request: {...request}, mode: 'simulation', state: finished ? 'succeeded' : 'running',
        stage: finished ? null : STAGES[index], progress_percent: progress,
        phase: index === 3 && elapsed >= 2200 ? 'ace' : null,
        error: null, download_available: false,
      };
    },
    async getDownload(id) {
      lookup(id);
      return null;
    },
    async getReport(id) {
      lookup(id);
      return null;
    },
  };
}

// The local launcher injects a per-session token into its own loopback page.
// Static GitHub Pages builds contain no token and never use this adapter.
export function createLocalBackend(token, {material = 'graphite', fetcher = globalThis.fetch.bind(globalThis),
    makeDownloadURL = blob => URL.createObjectURL(blob)} = {}) {
  if (!token) throw new Error('Missing local session. Reload the interface.');
  async function send(path, options = {}) {
    const response = await fetcher(path, {...options, cache: 'no-store',
      headers: {'X-TARA-Session': token, ...options.headers}});
    if (!response.ok) {
      let message = `Local request failed (HTTP ${response.status}).`;
      try { message = (await response.json()).error || message; } catch {}
      throw new Error(message);
    }
    return response;
  }
  const requestPath = id => `/api/requests/${encodeURIComponent(id)}`;
  return {
    async submit(input) {
      const request = validateRequest(input, material);
      return (await send('/api/requests', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(request)})).json();
    },
    async getStatus(id) {
      return (await send(requestPath(id))).json();
    },
    async close() {
      return (await send('/api/close', {method: 'POST'})).json();
    },
    async getDownload(id) {
      const status = await this.getStatus(id);
      if (status.state !== 'succeeded' || !status.download_available) return null;
      return makeDownloadURL(await (await send(`${requestPath(id)}/download`)).blob());
    },
    async getReport(id) {
      const status = await this.getStatus(id);
      if (status.state !== 'succeeded' || !status.download_available) return null;
      const [report, manifest] = await Promise.all([
        send(`${requestPath(id)}/report`), send(`${requestPath(id)}/manifest`),
      ]);
      return {html: await report.text(), manifest: await manifest.blob()};
    },
  };
}
