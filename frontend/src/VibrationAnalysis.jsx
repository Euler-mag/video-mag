import { useEffect, useRef, useState } from 'react'
import { RpmReportChart, SpectrumChart, TimeTraceChart, TrajectoryChart } from './Charts.jsx'
import './VibrationAnalysis.css'

async function apiJson(path, options) {
  const response = await fetch(path, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed.')
  return data
}

export default function VibrationAnalysis({ initialRecordingId = '' }) {
  const [sourceMode, setSourceMode] = useState('recording')
  const [recordings, setRecordings] = useState([])
  const [selectedRecording, setSelectedRecording] = useState(initialRecordingId)
  const [uploadMeta, setUploadMeta] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [previewAspect, setPreviewAspect] = useState('16 / 9')
  const [activeBrush, setActiveBrush] = useState('target')
  const [targetRoi, setTargetRoi] = useState(null)
  const [refRoi, setRefRoi] = useState(null)
  const [dragStart, setDragStart] = useState(null)
  const [dragCurrent, setDragCurrent] = useState(null)
  const [part, setPart] = useState('Motor Housing')
  const [rpm, setRpm] = useState('')
  const [label, setLabel] = useState('')
  const [captureFps, setCaptureFps] = useState('')
  const [startS, setStartS] = useState('')
  const [endS, setEndS] = useState('')
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const [runs, setRuns] = useState([])
  const [activeRun, setActiveRun] = useState(null)
  const stageRef = useRef(null)

  async function refreshLists() {
    try {
      const [recData, anaData] = await Promise.all([
        apiJson('/api/recordings'),
        apiJson('/api/analyses'),
      ])
      const recList = recData.recordings || []
      setRecordings(recList)
      if (!selectedRecording && recList.length) {
        setSelectedRecording(recList[0].id)
      } else if (!initialRecordingId && !recList.length && !uploadMeta) {
        setSourceMode('upload')
      }
      setRuns(anaData.analyses || [])
    } catch (err) {
      setError(err.message)
    }
  }

  useEffect(() => {
    refreshLists()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (initialRecordingId) {
      setSourceMode('recording')
      setSelectedRecording(initialRecordingId)
    }
  }, [initialRecordingId])

  async function handleUpload(file) {
    if (!file) return
    setUploading(true)
    setError('')
    try {
      const query = new URLSearchParams({ filename: file.name })
      const meta = await apiJson(`/api/analyses/upload?${query}`, {
        method: 'POST',
        headers: { 'Content-Type': file.type || 'application/octet-stream' },
        body: file,
      })
      setUploadMeta(meta)
      setSourceMode('upload')
      setTargetRoi(null)
      setRefRoi(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setUploading(false)
    }
  }

  function normPos(event) {
    const rect = stageRef.current.getBoundingClientRect()
    return [
      Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    ]
  }

  function onPointerDown(event) {
    if (!previewUrl) return
    event.currentTarget.setPointerCapture(event.pointerId)
    const pt = normPos(event)
    setDragStart(pt)
    setDragCurrent(pt)
  }

  function onPointerMove(event) {
    if (!dragStart) return
    setDragCurrent(normPos(event))
  }

  function onPointerUp() {
    if (!dragStart || !dragCurrent) {
      setDragStart(null)
      setDragCurrent(null)
      return
    }
    const x = Math.min(dragStart[0], dragCurrent[0])
    const y = Math.min(dragStart[1], dragCurrent[1])
    const w = Math.abs(dragCurrent[0] - dragStart[0])
    const h = Math.abs(dragCurrent[1] - dragStart[1])
    if (w >= 0.025 && h >= 0.025) {
      const box = [Number(x.toFixed(4)), Number(y.toFixed(4)), Number(w.toFixed(4)), Number(h.toFixed(4))]
      if (activeBrush === 'target') setTargetRoi(box)
      else setRefRoi(box)
    }
    setDragStart(null)
    setDragCurrent(null)
  }

  const draftBox = dragStart && dragCurrent ? [
    Math.min(dragStart[0], dragCurrent[0]),
    Math.min(dragStart[1], dragCurrent[1]),
    Math.abs(dragCurrent[0] - dragStart[0]),
    Math.abs(dragCurrent[1] - dragStart[1]),
  ] : null

  const previewUrl = sourceMode === 'upload'
    ? (uploadMeta ? `/api/analyses/uploads/${uploadMeta.id}/preview` : '')
    : (selectedRecording ? `/api/recording/${selectedRecording}/preview` : '')

  async function runAnalysis() {
    const sourceId = sourceMode === 'upload' ? uploadMeta?.id : selectedRecording
    if (!sourceId || !targetRoi) return
    setRunning(true)
    setError('')
    try {
      const payload = {
        source_type: sourceMode,
        source_id: sourceId,
        target_roi: targetRoi,
        reference_roi: refRoi,
        capture_fps: captureFps ? Number(captureFps) : null,
        rpm: rpm ? Number(rpm) : null,
        part: part || 'Housing',
        label: label || '',
        start_s: startS ? Number(startS) : null,
        end_s: endS ? Number(endS) : null,
      }
      const result = await apiJson('/api/analyses/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      setActiveRun(result)
      await refreshLists()
    } catch (err) {
      setError(err.message)
    } finally {
      setRunning(false)
    }
  }

  async function inspectRun(runId) {
    setError('')
    try {
      const detail = await apiJson(`/api/analyses/${runId}`)
      setActiveRun(detail)
    } catch (err) {
      setError(err.message)
    }
  }

  async function deleteRun(runId) {
    setError('')
    try {
      await apiJson(`/api/analyses/${runId}`, { method: 'DELETE' })
      if (activeRun?.id === runId) setActiveRun(null)
      await refreshLists()
    } catch (err) {
      setError(err.message)
    }
  }

  const activeRecObj = recordings.find(r => r.id === selectedRecording)

  return (
    <section className="analysis-shell">
      <div className="analysis-header">
        <div>
          <p className="eyebrow">METHOD B · ORIGINAL FRAMES &amp; RPM REPORT</p>
          <h2>Vibration spectrum &amp; RPM analysis</h2>
          <p>Track a textured target on original frames, subtract camera shake using a stationary reference, and plot Welch/FFT spectra, H/V traces, trajectories, and RPM-vs-RMS curves.</p>
        </div>
        <div className="analysis-header-actions">
          <button className="secondary" onClick={refreshLists}>Refresh runs</button>
          <a className="secondary-link" href="/api/analyses/rpm-report.csv">Download RPM Report CSV</a>
        </div>
      </div>

      {error && <div role="alert" className="error-message">{error}</div>}

      <div className="analysis-setup">
        <div className="roi-stage-card">
          <div className="card-topbar">
            <strong>1. Pick source &amp; draw ROIs</strong>
            <div className="segmented brush-toggle">
              <button className={activeBrush === 'target' ? 'selected' : ''} onClick={() => setActiveBrush('target')}>Target ROI</button>
              <button className={activeBrush === 'reference' ? 'selected ref-selected' : ''} onClick={() => setActiveBrush('reference')}>Reference ROI</button>
            </div>
          </div>

          <div className="source-bar">
            <div className="segmented">
              <button className={sourceMode === 'recording' ? 'selected' : ''} onClick={() => setSourceMode('recording')}>Live recording</button>
              <button className={sourceMode === 'upload' ? 'selected' : ''} onClick={() => setSourceMode('upload')}>Upload clip (bike / slow-mo)</button>
            </div>
            {sourceMode === 'recording' ? (
              <select value={selectedRecording} onChange={e => { setSelectedRecording(e.target.value); setTargetRoi(null); setRefRoi(null) }}>
                {!recordings.length && <option value="">No live recordings yet</option>}
                {recordings.map(rec => (
                  <option key={rec.id} value={rec.id}>
                    {`${rec.id.slice(0, 8)} · ${rec.mode} · ${rec.actual_fps || rec.fps} FPS · ${rec.elapsed}s${rec.has_timestamps ? ' · timestamps' : ''}`}
                  </option>
                ))}
              </select>
            ) : (
              <label className="upload-inline">
                {uploading ? 'Uploading…' : uploadMeta ? `${uploadMeta.filename} (${uploadMeta.fps} FPS)` : 'Choose MP4 / MOV / MKV clip'}
                <input type="file" disabled={uploading} accept="video/mp4,video/quicktime,video/x-matroska,video/x-msvideo,.m4v" onChange={e => handleUpload(e.target.files?.[0])} />
              </label>
            )}
          </div>

          <div
            ref={stageRef}
            className="roi-canvas"
            style={previewUrl ? { aspectRatio: previewAspect } : undefined}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
          >
            {previewUrl ? (
              <>
                <img
                  src={previewUrl}
                  alt="First frame for ROI selection"
                  draggable={false}
                  onLoad={e => {
                    const { naturalWidth, naturalHeight } = e.currentTarget
                    if (naturalWidth && naturalHeight) setPreviewAspect(`${naturalWidth} / ${naturalHeight}`)
                  }}
                />
                <svg className="roi-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none">
                  {targetRoi && (
                    <g>
                      <rect className="roi-rect target" x={targetRoi[0] * 1000} y={targetRoi[1] * 1000} width={targetRoi[2] * 1000} height={targetRoi[3] * 1000} />
                      <text className="roi-label target" x={targetRoi[0] * 1000 + 6} y={targetRoi[1] * 1000 + 18}>TARGET</text>
                    </g>
                  )}
                  {refRoi && (
                    <g>
                      <rect className="roi-rect ref" x={refRoi[0] * 1000} y={refRoi[1] * 1000} width={refRoi[2] * 1000} height={refRoi[3] * 1000} />
                      <text className="roi-label ref" x={refRoi[0] * 1000 + 6} y={refRoi[1] * 1000 + 18}>REFERENCE</text>
                    </g>
                  )}
                  {draftBox && (
                    <rect className={`roi-rect draft ${activeBrush}`} x={draftBox[0] * 1000} y={draftBox[1] * 1000} width={draftBox[2] * 1000} height={draftBox[3] * 1000} />
                  )}
                </svg>
              </>
            ) : (
              <div className="empty-preview"><span>◎</span><p>Record a live clip or upload a video to mark Target and Reference regions.</p></div>
            )}
          </div>

          <div className="roi-footer">
            <span>Drag to draw {activeBrush === 'target' ? 'housing / part Target ROI (blue)' : 'stationary Reference ROI (amber)'}.</span>
            <div className="roi-clear-row">
              <button className="secondary" disabled={!targetRoi} onClick={() => setTargetRoi(null)}>Clear target</button>
              <button className="secondary" disabled={!refRoi} onClick={() => setRefRoi(null)}>Clear ref</button>
            </div>
          </div>
        </div>

        <aside className="analysis-form">
          <strong>2. Run settings &amp; RPM tag</strong>
          <label htmlFor="ana-part">Part / Location</label>
          <input id="ana-part" type="text" value={part} onChange={e => setPart(e.target.value)} placeholder="Motor Housing, Handlebar, Footpeg…" />

          <label htmlFor="ana-rpm">
            RPM (optional)
            {rpm && Number(rpm) > 0 && <strong>{`${(Number(rpm) / 60).toFixed(2)} Hz`}</strong>}
          </label>
          <input id="ana-rpm" type="number" min="1" max="60000" step="10" value={rpm} onChange={e => setRpm(e.target.value)} placeholder="e.g. 300 or 2500" />

          <label htmlFor="ana-label">Run label (optional)</label>
          <input id="ana-label" type="text" value={label} onChange={e => setLabel(e.target.value)} placeholder="Auto-filled from Part + RPM" />

          <label htmlFor="ana-fps">Capture FPS override (for slow-mo)</label>
          <input id="ana-fps" type="number" min="1" max="1000" step="1" value={captureFps} onChange={e => setCaptureFps(e.target.value)}
            placeholder={sourceMode === 'upload' ? (uploadMeta ? `Detected: ${uploadMeta.fps} FPS` : 'Auto') : (activeRecObj ? `Recorded: ${activeRecObj.actual_fps || activeRecObj.fps} FPS` : 'Auto')} />

          <div className="band-inputs">
            <div>
              <label htmlFor="ana-start">Start · s</label>
              <input id="ana-start" type="number" min="0" step="0.5" value={startS} onChange={e => setStartS(e.target.value)} placeholder="0" />
            </div>
            <div>
              <label htmlFor="ana-end">End · s</label>
              <input id="ana-end" type="number" min="0.5" step="0.5" value={endS} onChange={e => setEndS(e.target.value)} placeholder="Full" />
            </div>
          </div>

          <button className="primary" disabled={running || !previewUrl || !targetRoi} onClick={runAnalysis}>
            {running ? 'Tracking & computing FFT…' : 'Run vibration analysis'}
          </button>
          <p className="notice">Amplitudes are measured in <strong>pixels</strong> on original (non-magnified) frames. Reference ROI subtracts camera shake.</p>
        </aside>
      </div>

      {activeRun && (
        <div className="analysis-results">
          <div className="card-topbar">
            <div>
              <strong>{activeRun.label}</strong>
              <span className="muted-meta"> · {activeRun.source_name} · {activeRun.metrics.frames} frames @ {activeRun.metrics.fs_hz} Hz (Δf ≈ {activeRun.metrics.freq_resolution_hz} Hz)</span>
            </div>
            <div className="csv-links">
              <a className="record-download" href={`/api/analyses/${activeRun.id}/csv/trace`}>Trace CSV</a>
              <a className="record-download" href={`/api/analyses/${activeRun.id}/csv/spectrum`}>Spectrum CSV</a>
            </div>
          </div>

          {!!activeRun.warnings?.length && (
            <div className="warning">{activeRun.warnings.join(' ')}</div>
          )}

          <div className="metrics">
            <div><span>Dominant peak</span><strong>{activeRun.metrics.peak_hz != null ? `${activeRun.metrics.peak_hz} ` : '—'}<small>{activeRun.metrics.peak_hz != null ? `Hz (${activeRun.metrics.peak_rpm_equiv} RPM)` : ''}</small></strong></div>
            <div><span>Total RMS</span><strong>{activeRun.metrics.rms_total_px} <small>px</small></strong></div>
            <div><span>H / V RMS</span><strong>{activeRun.metrics.rms_x_px} / {activeRun.metrics.rms_y_px} <small>px</small></strong></div>
            <div><span>Peak amplitude</span><strong>{activeRun.metrics.peak_amp_px} <small>px</small></strong></div>
          </div>

          <div className="charts-grid">
            <div className="chart-card">
              <h3>Frequency spectrum (Welch / FFT)</h3>
              <SpectrumChart spectrum={activeRun.spectrum_preview} peaks={activeRun.peaks} expectedHz={activeRun.expected_1x_hz} />
            </div>
            <div className="chart-card">
              <h3>Horizontal &amp; vertical displacement</h3>
              <TimeTraceChart trace={activeRun.trace_preview} />
            </div>
            <div className="chart-card">
              <h3>In-plane trajectory (orbit)</h3>
              <TrajectoryChart trajectory={activeRun.trajectory_preview} />
            </div>
            <div className="chart-card">
              <h3>Top spectral peaks</h3>
              {activeRun.peaks?.length ? (
                <table className="peaks-table">
                  <thead><tr><th>Freq (Hz)</th><th>Equiv RPM</th><th>Total (px)</th><th>H / V (px)</th></tr></thead>
                  <tbody>
                    {activeRun.peaks.map((p, idx) => (
                      <tr key={idx}>
                        <td>{p.frequency_hz.toFixed(2)}</td>
                        <td>{p.rpm_equiv.toFixed(0)}</td>
                        <td>{p.amp_total_px.toFixed(4)}</td>
                        <td>{`${p.amp_x_px.toFixed(4)} / ${p.amp_y_px.toFixed(4)}`}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : <p className="notice">No significant peaks above 0.4 Hz.</p>}
            </div>
          </div>
        </div>
      )}

      <div className="rpm-report-section">
        <div className="card-topbar">
          <div>
            <strong>RPM vs. Vibration Report</strong>
            <span className="muted-meta"> · Grouped by part across all saved runs with RPM tags</span>
          </div>
          <a className="record-download" href="/api/analyses/rpm-report.csv">Export combined CSV</a>
        </div>
        <RpmReportChart runs={runs} />
        {!!runs.length && (
          <table className="runs-table">
            <thead>
              <tr><th>Label</th><th>Part</th><th>RPM</th><th>Peak Hz</th><th>RMS (px)</th><th>Actions</th></tr>
            </thead>
            <tbody>
              {runs.map(run => (
                <tr key={run.id} className={activeRun?.id === run.id ? 'selected-row' : ''}>
                  <td>{run.label}</td>
                  <td>{run.part}</td>
                  <td>{run.rpm ?? '—'}</td>
                  <td>{run.metrics?.peak_hz ?? '—'}</td>
                  <td>{run.metrics?.rms_total_px ?? '—'}</td>
                  <td className="row-actions">
                    <button className="secondary" onClick={() => inspectRun(run.id)}>View</button>
                    <button className="secondary" onClick={() => deleteRun(run.id)}>Delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  )
}
