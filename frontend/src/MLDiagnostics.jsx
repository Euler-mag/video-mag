import { useEffect, useState } from 'react'
import {
  AnomalyTimelineChart,
  ClassProbabilityChart,
  ConfusionMatrixChart,
  FeatureSpaceScatterChart,
  HorizontalBarChart,
  LossCurveChart,
  SpectrogramChart,
} from './Charts.jsx'
import './MLDiagnostics.css'

async function apiJson(path, options) {
  const response = await fetch(path, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'ML request failed.')
  return data
}

export default function MLDiagnostics() {
  const [runs, setRuns] = useState([])
  const [subTab, setSubTab] = useState('anomaly')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  // Module 1: Anomaly Detection state
  const [baselineIds, setBaselineIds] = useState([])
  const [testRunId, setTestRunId] = useState('')
  const [aeEpochs, setAeEpochs] = useState(80)
  const [thresholdPct, setThresholdPct] = useState(95)
  const [anomalyResult, setAnomalyResult] = useState(null)

  // Module 2: Supervised Classifier state
  const [runLabels, setRunLabels] = useState({})
  const [predictRunId, setPredictRunId] = useState('')
  const [clfEpochs, setClfEpochs] = useState(120)
  const [clfResult, setClfResult] = useState(null)

  // Module 3: STFT Spectrogram + K-Means state
  const [specRunId, setSpecRunId] = useState('')
  const [specClusters, setSpecClusters] = useState(3)
  const [specResult, setSpecResult] = useState(null)

  async function refreshRuns() {
    setError('')
    try {
      const data = await apiJson('/api/analyses')
      const list = data.analyses || []
      setRuns(list)
      if (list.length) {
        if (!baselineIds.length) setBaselineIds([list[list.length - 1].id])
        if (!testRunId) setTestRunId(list[0].id)
        if (!predictRunId) setPredictRunId(list[0].id)
        if (!specRunId) setSpecRunId(list[0].id)
        setRunLabels(prev => {
          const next = { ...prev }
          for (const r of list) {
            if (!(r.id in next)) {
              next[r.id] = r.rpm != null ? `${r.part} ${Math.round(r.rpm)} RPM` : (r.part || '')
            }
          }
          return next
        })
      }
    } catch (err) {
      setError(err.message)
    }
  }

  useEffect(() => {
    refreshRuns()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function toggleBaseline(id) {
    setBaselineIds(prev => (prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]))
  }

  async function runAnomaly() {
    setBusy(true); setError('')
    try {
      const res = await apiJson('/api/ml/anomaly', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          baseline_run_ids: baselineIds,
          test_run_id: testRunId,
          epochs: Number(aeEpochs),
          threshold_pct: Number(thresholdPct),
        }),
      })
      setAnomalyResult(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function runClassifier() {
    const labeled = runs
      .map(r => ({ run_id: r.id, label: (runLabels[r.id] || '').trim() }))
      .filter(item => item.label.length > 0)
    setBusy(true); setError('')
    try {
      const res = await apiJson('/api/ml/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          labeled_runs: labeled,
          predict_run_id: predictRunId || null,
          epochs: Number(clfEpochs),
        }),
      })
      setClfResult(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function runSpectrogram() {
    setBusy(true); setError('')
    try {
      const res = await apiJson('/api/ml/spectrogram', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          run_id: specRunId,
          n_clusters: Number(specClusters),
        }),
      })
      setSpecResult(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="ml-shell">
      <div className="analysis-header">
        <div>
          <p className="eyebrow">MACHINE LEARNING · VIBRATION FEATURE DIAGNOSTICS</p>
          <h2>Autoencoder anomaly detection, state classification &amp; spectrogram clustering</h2>
          <p>Trains lightweight per-machine ML models directly on 14 time- and frequency-domain vibration features extracted from your saved Method B video runs.</p>
        </div>
        <div className="analysis-header-actions">
          <button className="secondary" disabled={busy} onClick={refreshRuns}>Refresh runs ({runs.length})</button>
        </div>
      </div>

      <div className="segmented ml-subtabs">
        <button className={subTab === 'anomaly' ? 'selected' : ''} onClick={() => setSubTab('anomaly')}>1. Anomaly Autoencoder</button>
        <button className={subTab === 'classify' ? 'selected' : ''} onClick={() => setSubTab('classify')}>2. State Classifier</button>
        <button className={subTab === 'spectrogram' ? 'selected' : ''} onClick={() => setSubTab('spectrogram')}>3. STFT Spectrogram &amp; Regimes</button>
      </div>

      {error && <div role="alert" className="error-message">{error}</div>}

      {!runs.length && (
        <div className="video-empty">
          <span>◎</span>
          <strong>No saved vibration analysis runs yet</strong>
          <p>Record or upload a clip on the <strong>Vibration analysis</strong> tab and run tracking first — ML diagnostics trains directly on those displacement traces.</p>
        </div>
      )}

      {!!runs.length && subTab === 'anomaly' && (
        <div className="ml-section">
          <div className="ml-controls-card">
            <div className="ml-grid-2">
              <div>
                <strong>Healthy baseline run(s) (train autoencoder)</strong>
                <div className="ml-check-list">
                  {runs.map(r => (
                    <label key={r.id} className="ml-check-item">
                      <input type="checkbox" checked={baselineIds.includes(r.id)} onChange={() => toggleBaseline(r.id)} />
                      <span>{`${r.label} · peak ${r.metrics?.peak_hz ?? '—'} Hz · RMS ${r.metrics?.rms_total_px ?? '—'} px`}</span>
                    </label>
                  ))}
                </div>
              </div>
              <div className="ml-form-col">
                <label htmlFor="ml-test-run">Test run to inspect for anomalies</label>
                <select id="ml-test-run" value={testRunId} onChange={e => setTestRunId(e.target.value)}>
                  {runs.map(r => <option key={r.id} value={r.id}>{`${r.label} (${r.metrics?.rms_total_px ?? '—'} px)`}</option>)}
                </select>
                <div className="band-inputs">
                  <div>
                    <label htmlFor="ml-ae-epochs">Epochs</label>
                    <input id="ml-ae-epochs" type="number" min="20" max="300" step="10" value={aeEpochs} onChange={e => setAeEpochs(e.target.value)} />
                  </div>
                  <div>
                    <label htmlFor="ml-ae-pct">Threshold %ile</label>
                    <input id="ml-ae-pct" type="number" min="80" max="99.5" step="1" value={thresholdPct} onChange={e => setThresholdPct(e.target.value)} />
                  </div>
                </div>
                <button className="primary" disabled={busy || !baselineIds.length || !testRunId} onClick={runAnomaly}>
                  {busy ? 'Training autoencoder…' : 'Train baseline & detect anomalies'}
                </button>
              </div>
            </div>
          </div>

          {anomalyResult && (
            <div className="ml-results">
              <div className={`ml-verdict verdict-${anomalyResult.verdict}`}>
                <div>
                  <strong>{anomalyResult.test_label}</strong>
                  <span className={`pulse-pill ${anomalyResult.verdict === 'normal' ? 'good' : anomalyResult.verdict === 'borderline' ? 'weak' : 'unreliable'}`}>
                    {anomalyResult.verdict === 'normal' ? 'Normal (within baseline)' : anomalyResult.verdict === 'borderline' ? 'Borderline deviation' : 'Anomaly detected'}
                  </span>
                </div>
                <span className="pulse-meta">{`${anomalyResult.backend} · ${anomalyResult.architecture} · ${anomalyResult.baseline_windows} train / ${anomalyResult.test_windows} test windows`}</span>
              </div>

              <div className="metrics">
                <div><span>Anomaly windows</span><strong>{anomalyResult.anomaly_pct}<small>%</small></strong></div>
                <div><span>Test mean MSE</span><strong>{anomalyResult.test_mean_score}</strong></div>
                <div><span>Baseline mean MSE</span><strong>{anomalyResult.baseline_mean_score}</strong></div>
                <div><span>Learned threshold</span><strong>{anomalyResult.threshold}</strong></div>
              </div>

              <div className="charts-grid">
                <div className="chart-card">
                  <h3>Anomaly score timeline</h3>
                  <AnomalyTimelineChart timeline={anomalyResult.timeline} threshold={anomalyResult.threshold} />
                </div>
                <div className="chart-card">
                  <h3>2D PCA feature-space separation</h3>
                  <FeatureSpaceScatterChart pca={anomalyResult.pca} />
                </div>
                <div className="chart-card">
                  <h3>Autoencoder training loss</h3>
                  <LossCurveChart curve={anomalyResult.loss_curve} label="Reconstruction MSE" />
                </div>
                <div className="chart-card">
                  <h3>Top contributing features (explainability)</h3>
                  <HorizontalBarChart items={anomalyResult.top_features} valueKey="recon_error" labelKey="label" accent="#f3c4a7" />
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {!!runs.length && subTab === 'classify' && (
        <div className="ml-section">
          <div className="ml-controls-card">
            <div className="ml-grid-2">
              <div>
                <strong>Assign class labels to training runs (leave blank to exclude)</strong>
                <div className="ml-label-list">
                  {runs.map(r => (
                    <div key={r.id} className="ml-label-row">
                      <span className="ml-run-tag">{r.label}</span>
                      <input
                        type="text"
                        value={runLabels[r.id] || ''}
                        onChange={e => setRunLabels(prev => ({ ...prev, [r.id]: e.target.value }))}
                        placeholder="e.g. Healthy, Imbalanced, Idle…"
                      />
                    </div>
                  ))}
                </div>
              </div>
              <div className="ml-form-col">
                <label htmlFor="ml-pred-run">Predict class timeline on run</label>
                <select id="ml-pred-run" value={predictRunId} onChange={e => setPredictRunId(e.target.value)}>
                  <option value="">None (evaluate holdout only)</option>
                  {runs.map(r => <option key={r.id} value={r.id}>{r.label}</option>)}
                </select>
                <label htmlFor="ml-clf-epochs">Training epochs</label>
                <input id="ml-clf-epochs" type="number" min="20" max="400" step="10" value={clfEpochs} onChange={e => setClfEpochs(e.target.value)} />
                <button className="primary" disabled={busy || runs.length < 2} onClick={runClassifier}>
                  {busy ? 'Training classifier…' : 'Train & evaluate state classifier'}
                </button>
                <p className="notice">Uses chronological time-blocked holdout with an overlap guard gap so overlapping windows cannot leak between train and test.</p>
              </div>
            </div>
          </div>

          {clfResult && (
            <div className="ml-results">
              <div className="ml-verdict verdict-normal">
                <div>
                  <strong>{clfResult.architecture}</strong>
                  <span className="pulse-pill good">{`${clfResult.classes.length} classes`}</span>
                  {clfResult.prediction && (
                    <span className="pulse-pill warming_up">{`Predicted: ${clfResult.prediction.predicted_class} (${clfResult.prediction.confidence_pct}%)`}</span>
                  )}
                </div>
                <span className="pulse-meta">{`${clfResult.backend} · ${clfResult.split_method}`}</span>
              </div>

              <div className="metrics">
                <div><span>Holdout test accuracy</span><strong>{clfResult.test_accuracy_pct}<small>%</small></strong></div>
                <div><span>Macro F1-score</span><strong>{clfResult.macro_f1_pct}<small>%</small></strong></div>
                <div><span>Train accuracy</span><strong>{clfResult.train_accuracy_pct}<small>%</small></strong></div>
                <div><span>Train / Test windows</span><strong>{`${clfResult.train_windows} / ${clfResult.test_windows}`}</strong></div>
              </div>

              <div className="charts-grid">
                <div className="chart-card">
                  <h3>Holdout confusion matrix</h3>
                  <ConfusionMatrixChart classes={clfResult.classes} matrix={clfResult.confusion_matrix} />
                </div>
                <div className="chart-card">
                  <h3>Permutation feature importance</h3>
                  <HorizontalBarChart items={clfResult.feature_importance} valueKey="importance_pct" labelKey="label" unit="%" accent="#b4c7ff" />
                </div>
                <div className="chart-card">
                  <h3>Classifier training loss</h3>
                  <LossCurveChart curve={clfResult.loss_curve} label="Cross-Entropy Loss" />
                </div>
                <div className="chart-card">
                  <h3>{clfResult.prediction ? `Predicted state timeline · ${clfResult.prediction.run_label}` : 'Per-class holdout metrics'}</h3>
                  {clfResult.prediction ? (
                    <ClassProbabilityChart timeline={clfResult.prediction.timeline} classes={clfResult.classes} />
                  ) : (
                    <table className="peaks-table">
                      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
                      <tbody>
                        {clfResult.per_class.map(c => (
                          <tr key={c.label}><td>{c.label}</td><td>{c.precision}%</td><td>{c.recall}%</td><td>{c.f1}%</td><td>{c.support}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {!!runs.length && subTab === 'spectrogram' && (
        <div className="ml-section">
          <div className="ml-controls-card">
            <div className="ml-spec-bar">
              <div>
                <label htmlFor="ml-spec-run">Saved analysis run</label>
                <select id="ml-spec-run" value={specRunId} onChange={e => setSpecRunId(e.target.value)}>
                  {runs.map(r => <option key={r.id} value={r.id}>{`${r.label} (${r.metrics?.duration_s ?? '—'}s @ ${r.metrics?.fs_hz ?? '—'} Hz)`}</option>)}
                </select>
              </div>
              <div>
                <label htmlFor="ml-spec-k">K-Means regimes (k)</label>
                <input id="ml-spec-k" type="number" min="2" max="5" value={specClusters} onChange={e => setSpecClusters(e.target.value)} />
              </div>
              <button className="primary ml-spec-btn" disabled={busy || !specRunId} onClick={runSpectrogram}>
                {busy ? 'Computing…' : 'Compute spectrogram & regimes'}
              </button>
            </div>
          </div>

          {specResult && (
            <div className="ml-results">
              <div className="chart-card">
                <div className="card-topbar">
                  <strong>{`STFT Spectrogram & K-Means Regimes · ${specResult.run_label}`}</strong>
                  <span className="pulse-meta">{`k=${specResult.regimes.k} · Silhouette=${specResult.regimes.silhouette} · ${specResult.fs_hz} Hz`}</span>
                </div>
                <SpectrogramChart spectrogram={specResult.spectrogram} regimes={specResult.regimes} />
              </div>

              <div className="chart-card">
                <h3>Discovered operating regimes (unsupervised K-Means++)</h3>
                <table className="peaks-table">
                  <thead><tr><th>Regime</th><th>Share</th><th>Mean RMS (px)</th><th>Mean Peak Hz</th><th>Spectral Centroid</th></tr></thead>
                  <tbody>
                    {specResult.regimes.summary.map(row => (
                      <tr key={row.regime}>
                        <td>{row.name}</td>
                        <td>{`${row.pct}% (${row.windows} win)`}</td>
                        <td>{row.mean_rms_px}</td>
                        <td>{row.mean_peak_hz}</td>
                        <td>{row.mean_centroid_hz}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      <p className="footnote">Per-machine ML trained on real extracted video displacement features (pixel units). Not a calibrated industrial diagnostic or medical instrument.</p>
    </section>
  )
}
