// Public request contract. The simulation adapter never performs scientific work.
export const STAGES = Object.freeze([
  'validate_request', 'filter_dataset', 'generate_endf', 'validate_endf', 'publish_results',
]);

// The current graphite pilot limits are not general scientific constraints.
export function validateRequest({material, temperature_k, count}) {
  if (material !== 'graphite' || !Number.isFinite(temperature_k) || temperature_k <= 0 ||
      !Number.isInteger(count) || count < 1 || count > 10) {
    throw new Error('Select graphite, enter a positive finite temperature and 1–10 whole samples.');
  }
  return {material, temperature_k, count};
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
  };
}

// The local launcher injects a per-session token into its own loopback page.
// Static GitHub Pages builds contain no token and never use this adapter.
export function createLocalBackend(token, {fetcher = globalThis.fetch.bind(globalThis),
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
      const request = validateRequest(input);
      return (await send('/api/requests', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(request)})).json();
    },
    async getStatus(id) {
      return (await send(requestPath(id))).json();
    },
    async getDownload(id) {
      const status = await this.getStatus(id);
      if (status.state !== 'succeeded' || !status.download_available) return null;
      return makeDownloadURL(await (await send(`${requestPath(id)}/download`)).blob());
    },
  };
}
