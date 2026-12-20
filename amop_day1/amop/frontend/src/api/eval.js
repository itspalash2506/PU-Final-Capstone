const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const API_KEY = import.meta.env.VITE_API_KEY || 'amop-dev-secret';

export async function runEvaluation(testCases = [], useCachedOutputs = false) {
  const res = await fetch(`${API_URL}/api/v1/eval`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-API-Key': API_KEY,
    },
    body: JSON.stringify({ test_cases: testCases, use_cached_outputs: useCachedOutputs }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchTestCases() {
  const res = await fetch(`${API_URL}/api/v1/eval/test-cases`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchCachedOutputs() {
  const res = await fetch(`${API_URL}/api/v1/eval/cached-outputs`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchEvalHistory(limit = 10) {
  const res = await fetch(`${API_URL}/api/v1/eval/history?limit=${limit}`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchEvalRunDetail(runId) {
  const res = await fetch(`${API_URL}/api/v1/eval/runs/${runId}`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchJudgeStats() {
  const res = await fetch(`${API_URL}/api/v1/eval/judge/stats`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchJudgeRecent(limit = 20) {
  const res = await fetch(`${API_URL}/api/v1/eval/judge/recent?limit=${limit}`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchJudgeScore(queryLogId) {
  const res = await fetch(`${API_URL}/api/v1/eval/judge/${queryLogId}`, {
    headers: { 'X-API-Key': API_KEY },
  });
  if (res.status === 404) return null;
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}
