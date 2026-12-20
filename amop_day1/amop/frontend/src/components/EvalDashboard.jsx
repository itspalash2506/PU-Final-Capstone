import React, { useState, useEffect, useRef } from 'react';
import { runEvaluation, fetchEvalHistory, fetchEvalRunDetail, fetchCachedOutputs, fetchTestCases, fetchJudgeStats, fetchJudgeRecent } from '../api/eval';

const THRESHOLDS = {
  answer_relevancy: 0.7,
  faithfulness: 0.7,
  contextual_precision: 0.6,
  contextual_recall: 0.6,
};

const METRIC_LABELS = {
  answer_relevancy: 'Answer Relevancy',
  faithfulness: 'Faithfulness',
  contextual_precision: 'Contextual Precision',
  contextual_recall: 'Contextual Recall',
};

const METRIC_ORDER = ['answer_relevancy', 'faithfulness', 'contextual_precision', 'contextual_recall'];

function getScoreColor(score, metric) {
  const t = THRESHOLDS[metric] || 0.6;
  if (score >= t) return '#22c55e';
  if (score >= t * 0.85) return '#eab308';
  return '#ef4444';
}

function countPassing(scores) {
  return Object.entries(scores).filter(([m, v]) => v >= (THRESHOLDS[m] || 0.6)).length;
}

function formatDate(isoStr) {
  if (!isoStr) return 'Unknown';
  const d = new Date(isoStr);
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

function formatRunId(runId) {
  return runId.length > 12 ? runId.slice(0, 8) + '…' : runId;
}

function humanizeCaseId(id) {
  return id.replace(/^tc_/, '').replace(/_/g, ' ');
}

function casesEqual(a, b) {
  if (!a || !b) return false;
  return a.input === b.input &&
    a.expected_output === b.expected_output &&
    JSON.stringify(a.retrieval_context) === JSON.stringify(b.retrieval_context);
}

// ── MetricBar ────────────────────────────────────────────────────────────────

function MetricBar({ metric, score }) {
  const threshold = THRESHOLDS[metric] || 0.6;
  const label = METRIC_LABELS[metric] || metric;
  const color = getScoreColor(score, metric);
  const pct = Math.round(score * 100);
  const passed = score >= threshold;

  return (
    <div className="eval-metric-row">
      <div className="eval-metric-header">
        <span className="eval-metric-name">{label}</span>
        <span className={`eval-metric-badge ${passed ? 'eval-metric-badge--pass' : 'eval-metric-badge--fail'}`}>
          {passed ? '✓ PASS' : '✗ FAIL'}
        </span>
      </div>
      <div className="eval-metric-bar-wrap">
        <div className="eval-metric-bar-fill" style={{ width: `${pct}%`, background: color }} />
        <div className="eval-metric-threshold-marker" style={{ left: `${Math.round(threshold * 100)}%` }} />
      </div>
      <div className="eval-metric-footer">
        <span className="eval-metric-score" style={{ color }}>{score.toFixed(3)}</span>
        <span className="eval-metric-threshold">threshold {threshold.toFixed(1)}</span>
      </div>
    </div>
  );
}

// ── PerCaseTable ─────────────────────────────────────────────────────────────

function PerCaseTable({ perCase }) {
  if (!perCase || perCase.length === 0) return null;
  const metrics = METRIC_ORDER.filter(m => perCase.some(tc => tc.scores && m in tc.scores));

  return (
    <div className="eval-cases">
      <div className="eval-cases-title">Per-Case Scores</div>
      <div className="eval-cases-table">
        <div className="eval-cases-thead">
          <div className="eval-cases-cell eval-cases-cell--id">Test Case</div>
          {metrics.map(m => (
            <div key={m} className="eval-cases-cell eval-cases-cell--metric" title={METRIC_LABELS[m]}>
              {METRIC_LABELS[m].split(' ').slice(-1)[0]}
            </div>
          ))}
        </div>
        {perCase.map(tc => (
          <div key={tc.id} className="eval-cases-row">
            <div className="eval-cases-cell eval-cases-cell--id eval-case-id-text">
              {humanizeCaseId(tc.id)}
            </div>
            {metrics.map(m => {
              const score = tc.scores?.[m];
              if (score === undefined) {
                return <div key={m} className="eval-cases-cell eval-cases-cell--metric eval-case-score--na">—</div>;
              }
              return (
                <div key={m} className="eval-cases-cell eval-cases-cell--metric">
                  <span className="eval-case-score-chip" style={{ color: getScoreColor(score, m) }}>
                    {score.toFixed(2)}
                  </span>
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

// ── TestCaseCard ─────────────────────────────────────────────────────────────

function TestCaseCard({ tc, index, expanded, onToggle, onChange, isModified }) {
  const [ctxOpen, setCtxOpen] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState({
    input: tc.input,
    expected_output: tc.expected_output,
    context: (tc.retrieval_context || []).join('\n'),
  });

  // Sync draft when tc is reset externally
  useEffect(() => {
    if (!isEditing) {
      setDraft({
        input: tc.input,
        expected_output: tc.expected_output,
        context: (tc.retrieval_context || []).join('\n'),
      });
    }
  }, [tc.input, tc.expected_output, tc.retrieval_context, isEditing]);

  function handleEditClick(e) {
    e.stopPropagation();
    setDraft({
      input: tc.input,
      expected_output: tc.expected_output,
      context: (tc.retrieval_context || []).join('\n'),
    });
    setIsEditing(true);
  }

  function handleSave() {
    const updatedContext = draft.context
      .split('\n')
      .map(s => s.trim())
      .filter(Boolean);
    onChange({
      ...tc,
      input: draft.input.trim() || tc.input,
      expected_output: draft.expected_output.trim() || tc.expected_output,
      retrieval_context: updatedContext.length ? updatedContext : (tc.retrieval_context || []),
    });
    setIsEditing(false);
  }

  function handleCancel() {
    setDraft({
      input: tc.input,
      expected_output: tc.expected_output,
      context: (tc.retrieval_context || []).join('\n'),
    });
    setIsEditing(false);
  }

  function handleReset(e) {
    e.stopPropagation();
    onChange(null); // null = reset this case to original
    setIsEditing(false);
  }

  return (
    <div className={`eval-tc-card ${expanded ? 'eval-tc-card--open' : ''} ${isModified ? 'eval-tc-card--modified' : ''}`}>
      <button className="eval-tc-card__header" onClick={onToggle}>
        <span className="eval-tc-card__index">#{index}</span>
        <span className="eval-tc-card__id">{humanizeCaseId(tc.id)}</span>
        {isModified && <span className="eval-tc-modified-badge">edited</span>}
        <span className="eval-tc-card__spacer" />
        {tc.actual_output && !isModified && (
          <span className="eval-tc-cached-badge">cached ✓</span>
        )}
        <span className="eval-tc-card__chevron">{expanded ? '▲' : '▼'}</span>
      </button>

      {expanded && (
        <div className="eval-tc-card__body">
          {isEditing ? (
            /* ── Edit mode ── */
            <div className="eval-tc-edit-form">
              <div className="eval-tc-field">
                <div className="eval-tc-field__label">Question sent to RAG</div>
                <textarea
                  className="eval-tc-edit-textarea"
                  value={draft.input}
                  onChange={e => setDraft(d => ({ ...d, input: e.target.value }))}
                  rows={3}
                />
              </div>

              <div className="eval-tc-field">
                <div className="eval-tc-field__label">Expected answer (ground truth)</div>
                <textarea
                  className="eval-tc-edit-textarea"
                  value={draft.expected_output}
                  onChange={e => setDraft(d => ({ ...d, expected_output: e.target.value }))}
                  rows={4}
                />
              </div>

              <div className="eval-tc-field">
                <div className="eval-tc-field__label">
                  Reference context
                  <span className="eval-tc-field__meta"> — one chunk per line, used as retrieval context by DeepEval judge</span>
                </div>
                <textarea
                  className="eval-tc-edit-textarea eval-tc-edit-textarea--ctx"
                  value={draft.context}
                  onChange={e => setDraft(d => ({ ...d, context: e.target.value }))}
                  rows={6}
                  placeholder="Each non-empty line becomes one retrieval context chunk…"
                />
              </div>

              <div className="eval-tc-edit-actions">
                <button className="eval-tc-btn eval-tc-btn--save" onClick={handleSave}>✓ Save</button>
                <button className="eval-tc-btn eval-tc-btn--cancel" onClick={handleCancel}>Cancel</button>
                {isModified && (
                  <button className="eval-tc-btn eval-tc-btn--reset" onClick={handleReset}>↩ Reset</button>
                )}
              </div>
            </div>
          ) : (
            /* ── View mode ── */
            <>
              <div className="eval-tc-field">
                <div className="eval-tc-field__label">Question sent to RAG</div>
                <div className="eval-tc-field__value">{tc.input}</div>
              </div>

              <div className="eval-tc-field">
                <div className="eval-tc-field__label">Expected answer (ground truth)</div>
                <div className="eval-tc-field__value">{tc.expected_output}</div>
              </div>

              {tc.actual_output ? (
                <div className="eval-tc-field eval-tc-field--cached">
                  <div className="eval-tc-field__label">
                    Cached RAG answer
                    {tc.cached_at && (
                      <span className="eval-tc-field__meta"> · generated {formatDate(tc.cached_at)}</span>
                    )}
                  </div>
                  <div className="eval-tc-field__value">{tc.actual_output}</div>
                </div>
              ) : (
                <div className="eval-tc-field eval-tc-field--empty">
                  <div className="eval-tc-field__label">RAG answer</div>
                  <div className="eval-tc-field__value eval-tc-field__value--muted">
                    Not yet generated — run a full evaluation to populate
                  </div>
                </div>
              )}

              {tc.retrieval_context?.length > 0 && (
                <div className="eval-tc-field">
                  <button className="eval-tc-ctx-toggle" onClick={() => setCtxOpen(v => !v)}>
                    {ctxOpen ? '▲' : '▼'} Reference context ({tc.retrieval_context.length} chunks)
                  </button>
                  {ctxOpen && (
                    <div className="eval-tc-ctx-list">
                      {tc.retrieval_context.map((chunk, j) => (
                        <div key={j} className="eval-tc-ctx-chunk">
                          <span className="eval-tc-ctx-index">#{j + 1}</span>
                          <span className="eval-tc-ctx-text">{chunk}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="eval-tc-view-actions">
                <button className="eval-tc-btn eval-tc-btn--edit" onClick={handleEditClick}>
                  ✎ Edit
                </button>
                {isModified && (
                  <button className="eval-tc-btn eval-tc-btn--reset" onClick={handleReset}>
                    ↩ Reset to default
                  </button>
                )}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

// ── TestCasesPanel ────────────────────────────────────────────────────────────

function TestCasesPanel({ onCasesChange }) {
  const [cases, setCases] = useState([]);
  const [originalCases, setOriginalCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [expandedId, setExpandedId] = useState(null);

  useEffect(() => {
    fetchTestCases()
      .then(data => {
        const fetched = data.test_cases || [];
        setCases(fetched);
        setOriginalCases(fetched);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  function isModified(tc, i) {
    const orig = originalCases[i];
    return orig ? !casesEqual(tc, orig) : false;
  }

  function getModifiedCount(caseList) {
    return caseList.filter((c, i) => isModified(c, i)).length;
  }

  function handleCaseChange(index, updatedCase) {
    const updated = cases.map((c, i) =>
      i === index ? (updatedCase === null ? originalCases[i] : updatedCase) : c
    );
    setCases(updated);
    const modCount = getModifiedCount(updated);
    onCasesChange(modCount > 0 ? updated : null, modCount);
  }

  function handleResetAll() {
    setCases(originalCases);
    onCasesChange(null, 0);
  }

  const modifiedCount = getModifiedCount(cases);

  return (
    <div className="eval-tc-panel">
      <div className="eval-tc-panel__header">
        <span className="section-title" style={{ fontSize: '0.78rem' }}>Test Cases</span>
        {modifiedCount > 0 && (
          <span className="eval-tc-modified-count">{modifiedCount} modified</span>
        )}
        <span className="eval-tc-panel__hint">
          {modifiedCount > 0
            ? 'Modified cases will be used for the next run instead of the defaults'
            : 'Expand a case and click "Edit" to customize the question, expected answer, or context'}
        </span>
        {modifiedCount > 0 && (
          <button className="eval-tc-reset-all-btn" onClick={handleResetAll}>
            ↩ Reset all
          </button>
        )}
      </div>

      {loading ? (
        <div className="eval-tc-loading">
          <span className="spinner" style={{ width: 12, height: 12 }} />
          Loading test cases…
        </div>
      ) : (
        <div className="eval-tc-list">
          {cases.map((tc, i) => (
            <TestCaseCard
              key={tc.id}
              tc={tc}
              index={i + 1}
              expanded={expandedId === tc.id}
              onToggle={() => setExpandedId(expandedId === tc.id ? null : tc.id)}
              onChange={updated => handleCaseChange(i, updated)}
              isModified={isModified(tc, i)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

// ── Judge helpers ─────────────────────────────────────────────────────────────

const JUDGE_DIMS = ['groundedness', 'actionability', 'completeness', 'specificity', 'safety'];
const JUDGE_LABELS = {
  groundedness: 'Groundedness',
  actionability: 'Actionability',
  completeness: 'Completeness',
  specificity: 'Specificity',
  safety: 'Safety',
};
const JUDGE_WEIGHTS = { groundedness: 0.30, actionability: 0.25, completeness: 0.20, specificity: 0.15, safety: 0.10 };
const JUDGE_PASS = 0.60;

function judgeScoreColor(score) {
  if (score >= JUDGE_PASS) return '#22c55e';
  if (score >= JUDGE_PASS * 0.85) return '#eab308';
  return '#ef4444';
}

function JudgeStatBar({ dim, score }) {
  const color = judgeScoreColor(score);
  const pct = Math.round(score * 100);
  const passed = score >= JUDGE_PASS;
  return (
    <div className="eval-metric-row">
      <div className="eval-metric-header">
        <span className="eval-metric-name">
          {JUDGE_LABELS[dim]}
          <span className="judge-weight-chip">{Math.round(JUDGE_WEIGHTS[dim] * 100)}%</span>
        </span>
        <span className={`eval-metric-badge ${passed ? 'eval-metric-badge--pass' : 'eval-metric-badge--fail'}`}>
          {passed ? '✓ PASS' : '✗ FAIL'}
        </span>
      </div>
      <div className="eval-metric-bar-wrap">
        <div className="eval-metric-bar-fill" style={{ width: `${pct}%`, background: color }} />
        <div className="eval-metric-threshold-marker" style={{ left: `${Math.round(JUDGE_PASS * 100)}%` }} />
      </div>
      <div className="eval-metric-footer">
        <span className="eval-metric-score" style={{ color }}>{score.toFixed(3)}</span>
        <span className="eval-metric-threshold">threshold {JUDGE_PASS}</span>
      </div>
    </div>
  );
}

function JudgeRecentTable({ rows }) {
  const [expanded, setExpanded] = useState(null);
  if (!rows || rows.length === 0) return (
    <div className="eval-empty">
      <div className="eval-empty__icon">🤖</div>
      <div className="eval-empty__text">No scored responses yet</div>
      <div className="eval-empty__hint">Submit a query to trigger automatic scoring</div>
    </div>
  );

  return (
    <div className="judge-recent-table">
      <div className="judge-recent-title">Recent Scored Responses</div>
      {rows.map((row, i) => {
        const isOpen = expanded === i;
        const color = judgeScoreColor(row.overall_score);
        return (
          <div key={row.query_log_id} className={`judge-recent-row ${isOpen ? 'judge-recent-row--open' : ''}`}>
            <button className="judge-recent-row__header" onClick={() => setExpanded(isOpen ? null : i)}>
              <span className="judge-recent-score" style={{ color }}>{(row.overall_score * 100).toFixed(0)}%</span>
              <span className={`judge-recent-badge ${row.passed ? 'eval-metric-badge--pass' : 'eval-metric-badge--fail'}`}>
                {row.passed ? 'PASS' : 'FAIL'}
              </span>
              <span className="judge-recent-query">{row.query_text || '—'}</span>
              <span className="judge-recent-time">{formatDate(row.created_at)}</span>
              <span className="judge-recent-chevron">{isOpen ? '▲' : '▼'}</span>
            </button>
            {isOpen && (
              <div className="judge-recent-detail">
                <div className="judge-recent-dims">
                  {JUDGE_DIMS.map(d => (
                    <div key={d} className="judge-recent-dim">
                      <span className="judge-recent-dim__label">{JUDGE_LABELS[d]}</span>
                      <span className="judge-recent-dim__bar-wrap">
                        <span
                          className="judge-recent-dim__bar-fill"
                          style={{ width: `${Math.round(row[d] * 100)}%`, background: judgeScoreColor(row[d]) }}
                        />
                      </span>
                      <span className="judge-recent-dim__score" style={{ color: judgeScoreColor(row[d]) }}>
                        {row[d].toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
                {row.reasoning && (
                  <div className="judge-recent-reasoning">
                    <span className="judge-recent-reasoning__label">Judge reasoning: </span>
                    {row.reasoning}
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

// ── JudgeDashboard ────────────────────────────────────────────────────────────

function JudgeDashboard() {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    load();
  }, []);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const [statsData, recentData] = await Promise.all([
        fetchJudgeStats(),
        fetchJudgeRecent(30),
      ]);
      setStats(statsData);
      setRecent(recentData.scores || []);
    } catch (e) {
      setError(e.message || 'Failed to load judge data');
    } finally {
      setLoading(false);
    }
  }

  const hasData = stats && stats.total_scored > 0;
  const overallColor = hasData ? judgeScoreColor(stats.overall) : '#64748b';

  return (
    <div className="judge-dashboard">
      <div className="eval-header">
        <div>
          <div className="section-title">Live Response Quality</div>
          <div className="eval-subtitle">
            LLM-as-a-Judge · 5-dimension rubric · auto-scored after every query · no ground truth required
          </div>
        </div>
        <button
          className="submit-btn"
          onClick={load}
          disabled={loading}
          style={{ height: '44px', padding: '0 1.25rem' }}
        >
          {loading ? <><span className="spinner" /> Loading…</> : '↻ Refresh'}
        </button>
      </div>

      {error && (
        <div className="error-banner">
          <span className="error-banner__icon">✗</span>
          {error}
        </div>
      )}

      {loading && !hasData ? (
        <div className="eval-empty">
          <span className="spinner" />
          <span style={{ marginLeft: '0.5rem', color: 'var(--text-muted)' }}>Loading judge scores…</span>
        </div>
      ) : (
        <div className="eval-content">
          <div className="eval-results-panel">
            {hasData ? (
              <>
                <div className="eval-run-meta-bar">
                  <span className="meta-chip meta-chip--intent" style={{ textTransform: 'none', letterSpacing: 0 }}>
                    {stats.total_scored} response{stats.total_scored !== 1 ? 's' : ''} scored
                  </span>
                  <span className="meta-chip" style={{ color: overallColor, fontWeight: 600 }}>
                    avg {(stats.overall * 100).toFixed(1)}%
                  </span>
                  <span className={`meta-chip eval-overall-chip ${stats.pass_rate >= 0.7 ? 'eval-overall-chip--pass' : stats.pass_rate >= 0.4 ? 'eval-overall-chip--partial' : 'eval-overall-chip--fail'}`}>
                    {Math.round(stats.pass_rate * 100)}% pass rate
                  </span>
                </div>
                <div className="eval-metrics">
                  {JUDGE_DIMS.map(d => (
                    <JudgeStatBar key={d} dim={d} score={stats[d] || 0} />
                  ))}
                </div>
                <div className="judge-rubric-note">
                  Weights: Groundedness 30% · Actionability 25% · Completeness 20% · Specificity 15% · Safety 10%
                </div>
              </>
            ) : (
              <div className="eval-empty">
                <div className="eval-empty__icon">🤖</div>
                <div className="eval-empty__text">No responses scored yet</div>
                <div className="eval-empty__hint">
                  Submit a query on the Query tab — the judge will score it automatically in the background
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      <JudgeRecentTable rows={recent} />
    </div>
  );
}

// ── EvalDashboard (main) ──────────────────────────────────────────────────────

export default function EvalDashboard() {
  const [activeTab, setActiveTab] = useState('deepeval');   // 'deepeval' | 'judge'
  const [isRunning, setIsRunning] = useState(false);
  const [history, setHistory] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState(null);
  const [selectedRunDetail, setSelectedRunDetail] = useState(null);
  const [error, setError] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [useCached, setUseCached] = useState(false);
  const [hasCached, setHasCached] = useState(false);
  const [showTestCases, setShowTestCases] = useState(false);
  const [panelMounted, setPanelMounted] = useState(false);
  const [customCases, setCustomCases] = useState(null);   // null = use server defaults
  const [modifiedCount, setModifiedCount] = useState(0);
  const timerRef = useRef(null);

  useEffect(() => {
    loadHistory();
    checkCache();
  }, []);

  useEffect(() => {
    if (history.length > 0 && !selectedRunId) {
      setSelectedRunId(history[0].eval_run_id);
    }
  }, [history, selectedRunId]);

  useEffect(() => {
    if (!selectedRunId) { setSelectedRunDetail(null); return; }
    fetchEvalRunDetail(selectedRunId)
      .then(setSelectedRunDetail)
      .catch(() => setSelectedRunDetail(null));
  }, [selectedRunId]);

  async function loadHistory() {
    try {
      const data = await fetchEvalHistory(15);
      setHistory(data.runs || []);
    } catch (_) {}
  }

  async function checkCache() {
    try {
      const data = await fetchCachedOutputs();
      setHasCached((data.count || 0) > 0);
    } catch (_) {
      setHasCached(false);
    }
  }

  function handleToggleTestCases() {
    if (!panelMounted) setPanelMounted(true);
    setShowTestCases(v => !v);
  }

  function handleCasesChange(cases, count) {
    setCustomCases(cases);
    setModifiedCount(count || 0);
  }

  async function handleRunEval() {
    setIsRunning(true);
    setError(null);
    setElapsed(0);
    timerRef.current = setInterval(() => setElapsed(e => e + 1), 1000);

    try {
      const casesToSend = customCases
        ? customCases.map(tc => ({
            id: tc.id,
            input: tc.input,
            expected_output: tc.expected_output,
            retrieval_context: tc.retrieval_context || [],
          }))
        : [];
      const result = await runEvaluation(casesToSend, useCached);
      clearInterval(timerRef.current);
      setIsRunning(false);
      await loadHistory();
      if (!useCached) setHasCached(true);
      setSelectedRunId(result.eval_run_id);
    } catch (e) {
      clearInterval(timerRef.current);
      setIsRunning(false);
      setError(e.message || 'Evaluation failed');
    }
  }

  const displayRun = selectedRunId
    ? history.find(r => r.eval_run_id === selectedRunId)
    : history[0] || null;

  const orderedScores = displayRun
    ? METRIC_ORDER.filter(m => m in (displayRun.scores || {})).map(m => [m, displayRun.scores[m]])
    : [];

  const passingCount = displayRun ? countPassing(displayRun.scores || {}) : 0;
  const totalMetrics = orderedScores.length;

  const subtitleCasesLabel = modifiedCount > 0
    ? `${modifiedCount} case${modifiedCount !== 1 ? 's' : ''} modified`
    : '5 built-in test cases';

  return (
    <div className="eval-dashboard">
      {/* Tab switcher */}
      <div className="eval-tab-row">
        <button
          className={`eval-tab ${activeTab === 'deepeval' ? 'eval-tab--active' : ''}`}
          onClick={() => setActiveTab('deepeval')}
        >
          DeepEval
          <span className="eval-tab-hint">batch · ground-truth · 5 test cases</span>
        </button>
        <button
          className={`eval-tab ${activeTab === 'judge' ? 'eval-tab--active' : ''}`}
          onClick={() => setActiveTab('judge')}
        >
          Live Judge
          <span className="eval-tab-hint">rubric · auto-scored · every query</span>
        </button>
      </div>

      {activeTab === 'judge' && <JudgeDashboard />}

      {activeTab === 'deepeval' && <>
      {/* Header */}
      <div className="eval-header">
        <div>
          <div className="section-title">RAG Quality Evaluation</div>
          <div className="eval-subtitle">
            DeepEval ·{' '}
            <button
              className={`eval-tc-trigger ${showTestCases ? 'eval-tc-trigger--active' : ''} ${modifiedCount > 0 ? 'eval-tc-trigger--modified' : ''}`}
              onClick={handleToggleTestCases}
            >
              {subtitleCasesLabel} {showTestCases ? '▲' : '▼'}
            </button>
            {' '}· 4 metrics · OpenRouter LLM judge
          </div>
        </div>
        <button
          className={`submit-btn ${isRunning ? 'loading' : ''}`}
          onClick={handleRunEval}
          disabled={isRunning}
          style={{ height: '44px', padding: '0 1.25rem' }}
        >
          {isRunning
            ? <><span className="spinner" /> Running… {elapsed}s</>
            : modifiedCount > 0
              ? `▶ Run with custom cases`
              : '▶ Run Evaluation'}
        </button>
      </div>

      {/* Test cases panel — lazy-mounts on first open, then stays mounted (CSS toggle preserves edit state) */}
      {panelMounted && (
        <div style={!showTestCases ? { display: 'none' } : {}}>
          <TestCasesPanel onCasesChange={handleCasesChange} />
        </div>
      )}

      {/* Mode toggle */}
      <div className="eval-mode-row">
        <label className={`eval-mode-toggle ${!hasCached ? 'eval-mode-toggle--disabled' : ''}`}>
          <input
            type="checkbox"
            checked={useCached}
            disabled={!hasCached || isRunning}
            onChange={e => setUseCached(e.target.checked)}
          />
          <span className="eval-mode-toggle__label">Use cached outputs (skip live RAG)</span>
        </label>
        {useCached && hasCached && (
          <span className="eval-mode-hint">
            DeepEval will re-score the answers from the last live run — no RAG calls, ~1–2 min
          </span>
        )}
        {!hasCached && (
          <span className="eval-mode-hint eval-mode-hint--muted">
            Run a full evaluation once to enable this option
          </span>
        )}
      </div>

      {/* Running notice */}
      {isRunning && (
        <div className="eval-running-notice">
          <span className="pulse-dot" />
          {useCached
            ? 'Re-scoring cached outputs with DeepEval… This typically takes 1–2 minutes.'
            : `Querying the live RAG pipeline for ${modifiedCount > 0 ? 'custom' : 'each'} test case, then scoring with DeepEval. This typically takes 3–8 minutes.`}
        </div>
      )}

      {error && (
        <div className="error-banner">
          <span className="error-banner__icon">✗</span>
          {error}
        </div>
      )}

      {/* Results + history */}
      <div className="eval-content">
        <div className="eval-results-panel">
          {displayRun ? (
            <>
              <div className="eval-run-meta-bar">
                <span className="meta-chip meta-chip--intent" style={{ textTransform: 'none', letterSpacing: 0 }}>
                  {formatRunId(displayRun.eval_run_id)}
                </span>
                <span className="meta-chip">{formatDate(displayRun.run_at)}</span>
                <span className="meta-chip">{displayRun.total_cases} cases</span>
                {totalMetrics > 0 && (
                  <span className={`meta-chip eval-overall-chip ${
                    passingCount === totalMetrics ? 'eval-overall-chip--pass'
                    : passingCount === 0 ? 'eval-overall-chip--fail'
                    : 'eval-overall-chip--partial'
                  }`}>
                    {passingCount}/{totalMetrics} metrics passing
                  </span>
                )}
              </div>

              <div className="eval-metrics">
                {orderedScores.map(([metric, score]) => (
                  <MetricBar key={metric} metric={metric} score={score} />
                ))}
                {orderedScores.length === 0 && (
                  <div className="eval-empty">
                    <div className="eval-empty__text">Score data unavailable for this run</div>
                  </div>
                )}
              </div>

              <PerCaseTable perCase={selectedRunDetail?.per_case} />
            </>
          ) : (
            <div className="eval-empty">
              <div className="eval-empty__icon">📊</div>
              <div className="eval-empty__text">No evaluation runs yet</div>
              <div className="eval-empty__hint">
                Click "Run Evaluation" to benchmark the RAG pipeline against 5 curated test cases
              </div>
            </div>
          )}
        </div>

        {history.length > 0 && (
          <div className="eval-history-panel">
            <div className="eval-history-title">Run History</div>
            {history.map(run => {
              const passing = countPassing(run.scores || {});
              const total = Object.keys(run.scores || {}).length;
              const isSelected = run.eval_run_id === selectedRunId;
              return (
                <button
                  key={run.eval_run_id}
                  className={`eval-history-item ${isSelected ? 'eval-history-item--active' : ''}`}
                  onClick={() => setSelectedRunId(run.eval_run_id)}
                >
                  <div className="eval-history-item__top">
                    <span className="eval-history-item__date">{formatDate(run.run_at)}</span>
                    <span className={`eval-history-item__status ${
                      passing === total ? 'eval-status--pass'
                      : passing === 0 ? 'eval-status--fail'
                      : 'eval-status--partial'
                    }`}>{passing}/{total}</span>
                  </div>
                  <div className="eval-history-item__id">{formatRunId(run.eval_run_id)}</div>
                </button>
              );
            })}
          </div>
        )}
      </div>
      </>}
    </div>
  );
}
