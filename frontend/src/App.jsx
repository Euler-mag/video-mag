import { useEffect, useRef, useState } from 'react'
import './App.css'
import { BandSweepChart } from './Charts.jsx'
import FilterSettings from './FilterSettings.jsx'
import MLDiagnostics from './MLDiagnostics.jsx'
import VibrationAnalysis from './VibrationAnalysis.jsx'
import VideoWorkflow from './VideoWorkflow.jsx'

async function api(path, method = 'GET', body) {
  const response = await fetch(`/api/${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Check the frequency band and gain settings.')
  return data
}

export default function App() {
  const [workspaceMode, setWorkspaceMode] = useState('video')
  const [status, setStatus] = useState({ state: 'idle', frames: 0, fps: 0, clipping: 0, revision: 0, rois: { target: null, reference: null }, change_log: [], warnings: [], sweep: null })
  const [inventory, setInventory] = useState({ devices: [], loopbacks: [] })
  const [source, setSource] = useState('phone')
  const [serial, setSerial] = useState('')
  const [cameras, setCameras] = useState([])
  const [cameraId, setCameraId] = useState('')
  const [cameraSize, setCameraSize] = useState('1280x720')
  const [cameraTorch, setCameraTorch] = useState(false)
  const [cameraDetails, setCameraDetails] = useState('')
  const [settings, setSettings] = useState({ method: 'linear', mode: 'color', rppg_method: 'auto', adaptive_gain: true, gain: 20, low: 0.7, high: 3, fps: 30, device: 'auto', levels: 4, order: 2, min_detail: 0 })
  const [recordingMode, setRecordingMode] = useState('original')
  const [liveBrush, setLiveBrush] = useState('target')
  const [liveDragStart, setLiveDragStart] = useState(null)
  const [liveDragCurrent, setLiveDragCurrent] = useState(null)
  const [sweepParams, setSweepParams] = useState({ low_hz: 1, high_hz: 14, step_hz: 1, settle_s: 3, measure_s: 1.5, gain: 15 })
  const [analysisRecId, setAnalysisRecId] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [streamKey, setStreamKey] = useState(0)
  const [recordingResult, setRecordingResult] = useState(null)
  const previewsRef = useRef(null)
  const originalRef = useRef(null)
  const amplifiedRef = useRef(null)
  const originalSurfaceRef = useRef(null)
  const lastRevisionRef = useRef(-1)
  const [fullscreenTarget, setFullscreenTarget] = useState(null)
  const active = ['starting', 'running'].includes(status.state)
  const maxBandHz = Math.max(0.2, Number(((settings.fps || 30) / 2 - 0.1).toFixed(1)))

  useEffect(() => {
    const update = () => setFullscreenTarget(document.fullscreenElement)
    document.addEventListener('fullscreenchange', update)
    return () => document.removeEventListener('fullscreenchange', update)
  }, [])

  async function toggleFullscreen(element) {
    try {
      if (document.fullscreenElement === element) await document.exitFullscreen()
      else await element.requestFullscreen()
    } catch {
      setError('Fullscreen is unavailable in this browser.')
    }
  }

  async function refresh() {
    const data = await api('devices')
    setInventory(data)
    const nextSerial = data.devices.some(device => device.serial === serial) ? serial : data.devices.find(device => device.state === 'device')?.serial || ''
    if (nextSerial !== serial) { setCameras([]); setCameraId(''); setCameraDetails('') }
    setSerial(nextSerial)
  }

  useEffect(() => {
    let mounted = true
    async function poll() {
      try {
        const data = await api('status')
        if (mounted) {
          setStatus(data)
          if (data.last_recording) setRecordingResult(data.last_recording)
          if (typeof data.revision === 'number' && data.revision !== lastRevisionRef.current) {
            setSettings(data.config)
            if (lastRevisionRef.current === -1 && data.source) setSource(data.source)
            lastRevisionRef.current = data.revision
          }
          setError(previous => previous === 'Backend unavailable. Start the local server.' ? '' : previous)
        }
      } catch {
        if (mounted) setError('Backend unavailable. Start the local server.')
      }
    }
    poll()
    api('devices').then(data => {
      if (!mounted) return
      setInventory(data)
      setSerial(data.devices.find(device => device.state === 'device')?.serial || '')
    }).catch(err => { if (mounted) setError(err.message) })
    const timer = setInterval(poll, 800)
    return () => { mounted = false; clearInterval(timer) }
  }, [])

  async function action(task) {
    setBusy(true); setError('')
    try { await task() } catch (err) { setError(err.message) } finally { setBusy(false) }
  }

  async function applySettings(nextValues, reason = 'Updated in UI') {
    const applied = await api('settings', 'PUT', { ...nextValues, actor: 'user', reason })
    lastRevisionRef.current = applied.revision
    setStatus(applied)
    setSettings(applied.config)
    return applied
  }

  async function start() {
    await applySettings(settings, 'Applied before capture start')
    const data = await api('start', 'POST', { source, serial, camera_id: cameraId || null, camera_size: cameraSize, camera_torch: cameraTorch })
    setStatus(data); setStreamKey(key => key + 1)
  }

  async function chooseMode(mode) {
    const nextMethod = mode === 'motion' && settings.method === 'pulse'
      ? 'linear'
      : mode === 'color' && settings.method === 'riesz'
        ? 'linear'
        : settings.method
    const values = { ...settings, mode, method: nextMethod, gain: mode === 'motion' ? 10 : 20 }
    await applySettings(values, `Switched mode to ${mode}`)
  }

  function normLivePos(event) {
    const rect = originalSurfaceRef.current.getBoundingClientRect()
    return [
      Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    ]
  }

  function onLiveRoiDown(event) {
    if (status.frames <= 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    const pt = normLivePos(event)
    setLiveDragStart(pt)
    setLiveDragCurrent(pt)
  }

  function onLiveRoiMove(event) {
    if (!liveDragStart) return
    setLiveDragCurrent(normLivePos(event))
  }

  async function onLiveRoiUp() {
    if (!liveDragStart || !liveDragCurrent) {
      setLiveDragStart(null); setLiveDragCurrent(null)
      return
    }
    const x = Math.min(liveDragStart[0], liveDragCurrent[0])
    const y = Math.min(liveDragStart[1], liveDragCurrent[1])
    const w = Math.abs(liveDragCurrent[0] - liveDragStart[0])
    const h = Math.abs(liveDragCurrent[1] - liveDragStart[1])
    setLiveDragStart(null)
    setLiveDragCurrent(null)
    if (w >= 0.025 && h >= 0.025) {
      const box = [Number(x.toFixed(4)), Number(y.toFixed(4)), Number(w.toFixed(4)), Number(h.toFixed(4))]
      await action(async () => {
        const payload = liveBrush === 'target' ? { target: box } : { reference: box }
        setStatus(await api('rois', 'PUT', payload))
      })
    }
  }

  const liveDraftBox = liveDragStart && liveDragCurrent ? [
    Math.min(liveDragStart[0], liveDragCurrent[0]),
    Math.min(liveDragStart[1], liveDragCurrent[1]),
    Math.abs(liveDragCurrent[0] - liveDragStart[0]),
    Math.abs(liveDragCurrent[1] - liveDragStart[1]),
  ] : null

  const sweep = status.sweep
  const sweepRunning = sweep?.state === 'running'
  const selectedPhone = inventory.devices.find(device => device.serial === serial)
  const canStart = source === 'demo' || selectedPhone?.state === 'device'

  return (
    <main className="app-shell">
      <header>
        <div><p className="eyebrow">VIDEO MAGNIFICATION / LOCAL LAB</p><h1>Make the subtle visible.</h1></div>
        <div className="workspace-switch">
          <button className={workspaceMode === 'video' ? 'selected' : ''} onClick={() => setWorkspaceMode('video')}>Process a video</button>
          <button className={workspaceMode === 'camera' ? 'selected' : ''} onClick={() => setWorkspaceMode('camera')}>Live camera</button>
          <button className={workspaceMode === 'analysis' ? 'selected' : ''} onClick={() => setWorkspaceMode('analysis')}>Vibration analysis</button>
          <button className={workspaceMode === 'ml' ? 'selected' : ''} onClick={() => setWorkspaceMode('ml')}>ML diagnostics</button>
          {workspaceMode === 'camera' && <span className={`status ${status.state}`}><i />{status.state === 'running' ? 'Live' : status.state}</span>}
        </div>
      </header>

      {workspaceMode === 'video' ? <VideoWorkflow /> : workspaceMode === 'analysis' ? <VibrationAnalysis initialRecordingId={analysisRecId} /> : workspaceMode === 'ml' ? <MLDiagnostics /> : (
        <div className="workspace">
          <aside className="controls">
            <section>
              <h2>Camera source</h2>
              <div className="segmented source-toggle">
                <button disabled={active || busy} className={source === 'phone' ? 'selected' : ''} onClick={() => setSource('phone')}>S24 · USB</button>
                <button disabled={active || busy} className={source === 'demo' ? 'selected' : ''} onClick={() => setSource('demo')}>Synthetic demo</button>
              </div>
              {source === 'phone' ? <>
                <label htmlFor="phone">USB device</label>
                <select id="phone" value={serial} disabled={active} onChange={event => { setSerial(event.target.value); setCameras([]); setCameraId(''); setCameraDetails('') }}>
                  {!inventory.devices.length && <option value="">No phone connected</option>}
                  {inventory.devices.map(device => <option key={device.serial} value={device.serial}>{device.name} · {device.state}</option>)}
                </select>
                <div className="button-row">
                  <button className="secondary" disabled={active || busy} onClick={() => action(refresh)}>Refresh</button>
                  <button className="secondary" disabled={!serial || active || busy} onClick={() => action(async () => {
                    const data = await api(`cameras?serial=${encodeURIComponent(serial)}`)
                    setCameras(data.cameras); setCameraDetails(data.details)
                  })}>Find lenses</button>
                </div>
                <label htmlFor="lens">Camera lens</label>
                <select id="lens" value={cameraId} disabled={active} onChange={event => { setCameraId(event.target.value); setSettings(previous => ({ ...previous, fps: 30 })) }}>
                  <option value="">Automatic rear camera</option>
                  {cameras.map(camera => <option key={camera.id} value={camera.id}>{camera.id} · {camera.description}</option>)}
                </select>
                <label htmlFor="camera-size">Capture and processing resolution</label>
                <select id="camera-size" value={cameraSize} disabled={active} onChange={event => setCameraSize(event.target.value)}>
                  {[...new Set(['1280x720', '1920x1080', ...(cameras.find(camera => camera.id === cameraId)?.sizes || [])])].map(size => <option key={size} value={size}>{size}</option>)}
                </select>
                <label htmlFor="camera-fps">Capture FPS</label>
                <select id="camera-fps" value={settings.fps} disabled={active} onChange={event => {
                  const nextFps = Number(event.target.value)
                  const cap = Number((nextFps / 2 - 0.1).toFixed(1))
                  const high = Math.min(settings.high, cap)
                  const low = Math.min(settings.low, Number(Math.max(0.1, high - 0.2).toFixed(1)))
                  setSettings({ ...settings, fps: nextFps, low, high })
                  setSweepParams(prev => ({ ...prev, high_hz: Math.min(prev.high_hz, Math.floor(nextFps / 2 - 0.5)) }))
                }}>
                  {[15, 20, 24, 30, 60].filter(fps => !cameraId || (cameras.find(camera => camera.id === cameraId)?.fps || []).includes(fps)).map(fps => <option key={fps} value={fps}>{fps}</option>)}
                </select>
                {cameraDetails && <details><summary>Camera capabilities</summary><pre>{cameraDetails}</pre></details>}
                <label htmlFor="camera-torch">Flashlight
                  <input id="camera-torch" type="checkbox" checked={cameraTorch} disabled={active || busy}
                    onChange={event => setCameraTorch(event.target.checked)} />
                </label>
                <p className="notice">Set before starting capture. Changing it requires restarting the camera.</p>
                {!serial && <p className="notice">Connect your phone, enable USB debugging and accept the authorization prompt. Then refresh.</p>}
              </> : <p className="notice">A 1.2 Hz color signal on the left and a subtly moving stripe on the right. Generated locally; this is not a phone feed.</p>}
              <button className="primary" disabled={busy || status.recording || (!active && !canStart)} onClick={() => action(active ? async () => setStatus(await api('stop', 'POST')) : start)}>{busy ? 'Please wait…' : active ? 'Stop capture' : 'Start capture'}</button>
            </section>
            <section>
              <h2>Processing settings <span className="rev-badge">rev {status.revision ?? 0}</span></h2>
              <label htmlFor="compute-device">Processing device</label>
              <select id="compute-device" value={settings.device || 'auto'} disabled={active} onChange={event => setSettings({ ...settings, device: event.target.value })}>
                <option value="auto">Auto</option><option value="cuda">NVIDIA CUDA</option><option value="cpu">CPU</option>
              </select>
              {status.device_message && <p className="notice">{status.device_message}</p>}
              <div className="segmented modes">
                <button className={settings.mode === 'color' ? 'selected' : ''} disabled={busy || sweepRunning} onClick={() => action(() => chooseMode('color'))}>Color amp</button>
                <button className={settings.mode === 'motion' ? 'selected' : ''} disabled={busy || sweepRunning} onClick={() => action(() => chooseMode('motion'))}>Motion amp</button>
              </div>
              {settings.mode === 'color' && <>
                <label htmlFor="color-method">Color method</label>
                <select id="color-method" value={settings.method || 'linear'} disabled={busy || sweepRunning}
                  onChange={event => action(async () => {
                    const values = { ...settings, method: event.target.value }
                    await applySettings(values, `Switched color method to ${event.target.value}`)
                  })}>
                  <option value="linear">Linear Color EVM</option>
                  <option value="pulse">Pulse-guided (rPPG · POS/CHROM)</option>
                </select>
                {settings.method === 'pulse' && <>
                  <label htmlFor="live-rppg-method">rPPG extractor</label>
                  <select id="live-rppg-method" value={settings.rppg_method || 'auto'} disabled={busy || sweepRunning}
                    onChange={event => action(async () => {
                      await applySettings({ ...settings, rppg_method: event.target.value }, `Set rPPG method to ${event.target.value}`)
                    })}>
                    <option value="auto">Auto (POS / CHROM)</option>
                    <option value="pos">POS</option>
                    <option value="chrom">CHROM</option>
                  </select>
                  <label htmlFor="live-adaptive-gain">Quality-adaptive gain
                    <input id="live-adaptive-gain" type="checkbox" checked={settings.adaptive_gain ?? true} disabled={busy || sweepRunning}
                      onChange={event => action(async () => {
                        await applySettings({ ...settings, adaptive_gain: event.target.checked }, `Set adaptive gain to ${event.target.checked}`)
                      })} />
                  </label>
                </>}
              </>}
              {settings.mode === 'motion' && <>
                <label htmlFor="motion-method">Motion method</label>
                <select id="motion-method" value={settings.method || 'linear'} disabled={busy || sweepRunning}
                  onChange={event => action(async () => {
                    const values = { ...settings, method: event.target.value }
                    const data = await applySettings(values, `Switched motion method to ${event.target.value}`)
                    if (data.config.method !== values.method) throw new Error('The backend did not apply the selected method. Restart the app to load the latest version.')
                  })}>
                  <option value="linear">Linear EVM</option>
                  <option value="riesz">Riesz phase (CUDA)</option>
                </select>
              </>}
              <label htmlFor="gain">Added gain <strong>{settings.gain}×</strong></label>
              <input id="gain" type="range" min="0" max="100" disabled={sweepRunning} value={settings.gain} onChange={event => setSettings({ ...settings, gain: Number(event.target.value) })} />
              <div className="band-inputs">
                <div><label htmlFor="low">Low · Hz</label><input id="low" type="number" min="0.05" max={maxBandHz} step="0.1" disabled={sweepRunning} value={settings.low} onChange={event => setSettings({ ...settings, low: Number(event.target.value) })} /></div>
                <div><label htmlFor="high">High · Hz</label><input id="high" type="number" min="0.1" max={maxBandHz} step="0.1" disabled={sweepRunning} value={settings.high} onChange={event => setSettings({ ...settings, high: Number(event.target.value) })} /></div>
              </div>
              <details>
                <summary>Advanced filter settings</summary>
                <FilterSettings prefix="live" settings={settings}
                  update={patch => setSettings(previous => ({ ...previous, ...patch }))} />
              </details>
              <div className="button-row">
                <button className="secondary" disabled={busy || sweepRunning} onClick={() => action(() => applySettings(settings))}>Apply settings</button>
                <button className="secondary" disabled={busy || sweepRunning} onClick={() => action(async () => {
                  const data = await api('settings/reset', 'POST', { actor: 'user', reason: 'Manual reset' })
                  lastRevisionRef.current = data.revision
                  setStatus(data); setSettings(data.config)
                })}>Reset</button>
              </div>
              <p className="notice">{settings.mode === 'color' ? (settings.method === 'pulse' ? 'Causal POS/CHROM pulse-guided chromatic magnification. Draw a Target ROI on skin for best signal extraction.' : 'Eulerian color magnification.') : 'Laplacian Eulerian motion magnification.'} Allow a few seconds for the causal filter to settle after changing settings.</p>
              {!!status.change_log?.length && (
                <details className="audit-log">
                  <summary>AI &amp; settings log ({status.change_log.length})</summary>
                  <ul>
                    {[...status.change_log].reverse().slice(0, 8).map((entry, idx) => (
                      <li key={idx}>
                        <strong>[{entry.actor.toUpperCase()} · r{entry.revision}]</strong> {entry.reason || 'Settings changed'}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </section>
          </aside>

          <div className="view-area">
            {(error || status.error) && <div role="alert" className="error-message">{error || status.error}</div>}
            <div className="preview-actions">
              <div className="roi-toolbar">
                <span className="toolbar-label">Live ROI:</span>
                <div className="segmented compact">
                  <button className={liveBrush === 'target' ? 'selected' : ''} onClick={() => setLiveBrush('target')}>Target</button>
                  <button className={liveBrush === 'reference' ? 'selected ref-selected' : ''} onClick={() => setLiveBrush('reference')}>Reference</button>
                </div>
                {(status.rois?.target || status.rois?.reference) && (
                  <button className="secondary" disabled={busy} onClick={() => action(async () => setStatus(await api('rois', 'PUT', { clear_target: true, clear_reference: true })))}>Clear ROIs</button>
                )}
              </div>
              <div className="record-controls">
                <select aria-label="Recording mode" className="record-mode" value={recordingMode} disabled={status.recording || busy} onChange={e => setRecordingMode(e.target.value)}>
                  <option value="original">Original + timestamps</option>
                  <option value="side_by_side">Side-by-side backup</option>
                </select>
                <button className={status.recording ? 'record-button recording' : 'record-button'}
                  disabled={busy || (!status.recording && status.state !== 'running')}
                  onClick={() => action(async () => {
                    if (status.recording) {
                      const result = await api('recording/stop', 'POST')
                      setRecordingResult(result)
                      setStatus(previous => ({ ...previous, recording: false }))
                    } else {
                      setRecordingResult(null)
                      setStatus(await api('recording/start', 'POST', { mode: recordingMode }))
                    }
                  })}>{status.recording ? '■ Stop recording' : '● Record'}</button>
              </div>
              {recordingResult && <a className="record-download" href={`/api/recording/${recordingResult.id}`}>MP4</a>}
              {recordingResult?.has_timestamps && <a className="record-download" href={`/api/recording/${recordingResult.id}/timestamps`}>Timestamps CSV</a>}
              {recordingResult && (
                <button className="secondary" onClick={() => { setAnalysisRecId(recordingResult.id); setWorkspaceMode('analysis') }}>Analyze →</button>
              )}
              {recordingResult && (recordingResult.dropped > 0 || recordingResult.frames / recordingResult.fps < recordingResult.elapsed * 0.9) && <span className="record-warning">Some frames were missed; playback may be faster than real time.</span>}
              <button className="secondary" onClick={() => toggleFullscreen(previewsRef.current)}>Fullscreen</button>
            </div>

            <div className="previews" ref={previewsRef}>
              {['original', 'amplified'].map(kind => (
                <section className="preview" key={kind} ref={kind === 'original' ? originalRef : amplifiedRef}>
                  <div className="preview-title">
                    <h2>{kind === 'original' ? 'Original' : 'Amplified'}</h2>
                    <span>{kind === 'original' ? 'DRAG FOR ROI' : `${settings.mode.toUpperCase()} · ${settings.low}–${settings.high} HZ`}</span>
                  </div>
                  <div
                    className={`video-surface ${kind === 'original' && status.frames > 0 ? 'roi-enabled' : ''}`}
                    style={{ aspectRatio: source === 'demo' ? '16 / 9' : cameraSize.replace('x', ' / ') }}
                    ref={kind === 'original' ? originalSurfaceRef : undefined}
                    onPointerDown={kind === 'original' ? onLiveRoiDown : undefined}
                    onPointerMove={kind === 'original' ? onLiveRoiMove : undefined}
                    onPointerUp={kind === 'original' ? onLiveRoiUp : undefined}
                  >
                    {status.frames > 0 ? <>
                      <img key={streamKey} src={`/api/stream/${kind}?session=${streamKey}`} alt={`${kind} live video`} draggable={false} />
                      {kind === 'original' && (
                        <svg className="live-roi-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none">
                          {status.rois?.target && (
                            <g>
                              <rect className="roi-rect target" x={status.rois.target[0] * 1000} y={status.rois.target[1] * 1000} width={status.rois.target[2] * 1000} height={status.rois.target[3] * 1000} />
                              <text className="roi-label target" x={status.rois.target[0] * 1000 + 8} y={status.rois.target[1] * 1000 + 22}>TARGET</text>
                            </g>
                          )}
                          {status.rois?.reference && (
                            <g>
                              <rect className="roi-rect ref" x={status.rois.reference[0] * 1000} y={status.rois.reference[1] * 1000} width={status.rois.reference[2] * 1000} height={status.rois.reference[3] * 1000} />
                              <text className="roi-label ref" x={status.rois.reference[0] * 1000 + 8} y={status.rois.reference[1] * 1000 + 22}>REF</text>
                            </g>
                          )}
                          {liveDraftBox && (
                            <rect className={`roi-rect draft ${liveBrush}`} x={liveDraftBox[0] * 1000} y={liveDraftBox[1] * 1000} width={liveDraftBox[2] * 1000} height={liveDraftBox[3] * 1000} />
                          )}
                        </svg>
                      )}
                    </> : <div className="empty-preview"><span>◉</span><p>{status.state === 'starting' ? 'Opening camera…' : 'Ready for capture'}</p></div>}
                  </div>
                  <div className="preview-footer">
                    <button className="fullscreen-button" aria-label={`Toggle fullscreen for ${kind} video`}
                      title="Fullscreen view" onClick={() => toggleFullscreen(kind === 'original' ? originalRef.current : amplifiedRef.current)}>
                      <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5" /></svg>
                    </button>
                  </div>
                </section>
              ))}
              {fullscreenTarget?.classList.contains('previews') && <button className="split-exit" onClick={() => toggleFullscreen(previewsRef.current)}>Exit fullscreen</button>}
            </div>

            <div className="metrics">
              <div><span>Processing rate</span><strong>{status.fps} <small>FPS</small></strong></div>
              <div><span>Processing device</span><strong>{status.device || 'CPU'}</strong></div>
              <div><span>EVM / preview</span><strong>{status.processing_ms ?? 0} / {status.preview_ms ?? 0} <small>ms</small></strong></div>
              <div><span>Processing size</span><strong>{source === 'demo' ? '640×360' : cameraSize}</strong></div>
            </div>

            {status.state === 'running' && status.frames > 90 && status.fps < settings.fps * .9 && <p className="warning">Frame delivery is below the configured FPS. Frequency filtering may be inaccurate; this feed is a qualitative preview.</p>}
            {status.clipping > 1 && <p className="warning">Output is clipping. Reduce gain for a cleaner result.</p>}
            {status.pulse && (
              <div className={`live-pulse-banner status-${status.pulse.status}`}>
                <div className="pulse-report-top">
                  <div>
                    <strong>Live pulse-guided color</strong>
                    <span className={`pulse-pill ${status.pulse.status}`}>
                      {status.pulse.status === 'warming_up' ? 'Warming up' : status.pulse.status === 'good' ? 'Clear chromatic signal' : status.pulse.status === 'weak' ? 'Weak signal' : 'Unreliable — suppressed'}
                    </span>
                  </div>
                  <span className="pulse-meta">
                    {`${(status.pulse.chosen_method || 'auto').toUpperCase()} · quality ${Math.round((status.pulse.quality ?? 0) * 100)}% · eff. gain ${status.pulse.effective_gain ?? 0}×`}
                    {status.pulse.estimated_bpm != null ? ` · est. ${status.pulse.estimated_bpm} BPM (${status.pulse.peak_hz} Hz)` : ''}
                  </span>
                </div>
                <div className="pulse-subscores">
                  <span>SNR: <strong>{Math.round((status.pulse.scores?.snr ?? 0) * 100)}%</strong></span>
                  <span>Coherence: <strong>{Math.round((status.pulse.scores?.coherence ?? 0) * 100)}%</strong></span>
                  <span>Chromatic purity: <strong>{Math.round((status.pulse.scores?.chrom_purity ?? 0) * 100)}%</strong></span>
                  <span>Motion stability: <strong>{Math.round((status.pulse.scores?.motion_stability ?? 1) * 100)}%</strong></span>
                  <span>Region: <strong>{status.pulse.used_roi ? 'Target ROI' : 'Auto skin fallback'}</strong></span>
                </div>
                {!!status.pulse.warnings?.length && <p className="pulse-warn-text">{status.pulse.warnings.join(' ')}</p>}
              </div>
            )}

            <section className="sweep-panel">
              <div className="sweep-header">
                <div>
                  <h2>Live band sweep (Method A)</h2>
                  <p className="sweep-sub">
                    {sweepRunning && sweep.current_band
                      ? `Band ${sweep.completed_bands + 1}/${sweep.total_bands}: ${sweep.current_band.low_hz}–${sweep.current_band.high_hz} Hz (${sweep.phase}) · ${sweep.progress_pct}%`
                      : sweep?.peak_band
                        ? `Peak band: ${sweep.peak_band.low_hz}–${sweep.peak_band.high_hz} Hz (~${sweep.peak_band.rpm_equiv} RPM) · status: ${sweep.state}`
                        : 'Draw a Target ROI on Original preview, then sweep across bands while keeping motor speed constant.'}
                  </p>
                </div>
                <div className="sweep-actions">
                  {!sweepRunning ? (
                    <button className="primary sweep-start-btn" disabled={busy || status.state !== 'running' || !status.rois?.target}
                      onClick={() => action(async () => {
                        await api('sweep/start', 'POST', { ...sweepParams, expected_revision: status.revision, actor: 'user' })
                        setStatus(await api('status'))
                      })}>Run band sweep</button>
                  ) : (
                    <button className="record-button recording" disabled={busy}
                      onClick={() => action(async () => { await api('sweep/stop', 'POST'); setStatus(await api('status')) })}>
                      ■ Stop sweep
                    </button>
                  )}
                </div>
              </div>
              {sweep?.error && <div role="alert" className="warning">{sweep.error}</div>}
              <div className="sweep-inputs">
                <div><label htmlFor="sw-low">Start Hz</label><input id="sw-low" type="number" min="0.2" max={maxBandHz} step="0.5" disabled={sweepRunning} value={sweepParams.low_hz} onChange={e => setSweepParams({ ...sweepParams, low_hz: Number(e.target.value) })} /></div>
                <div><label htmlFor="sw-high">End Hz</label><input id="sw-high" type="number" min="0.5" max={maxBandHz} step="0.5" disabled={sweepRunning} value={sweepParams.high_hz} onChange={e => setSweepParams({ ...sweepParams, high_hz: Number(e.target.value) })} /></div>
                <div><label htmlFor="sw-step">Step Hz</label><input id="sw-step" type="number" min="0.5" max="5" step="0.5" disabled={sweepRunning} value={sweepParams.step_hz} onChange={e => setSweepParams({ ...sweepParams, step_hz: Number(e.target.value) })} /></div>
                <div><label htmlFor="sw-settle">Settle s</label><input id="sw-settle" type="number" min="0.5" max="8" step="0.5" disabled={sweepRunning} value={sweepParams.settle_s} onChange={e => setSweepParams({ ...sweepParams, settle_s: Number(e.target.value) })} /></div>
                <div><label htmlFor="sw-measure">Measure s</label><input id="sw-measure" type="number" min="0.5" max="5" step="0.5" disabled={sweepRunning} value={sweepParams.measure_s} onChange={e => setSweepParams({ ...sweepParams, measure_s: Number(e.target.value) })} /></div>
                <div><label htmlFor="sw-gain">Gain</label><input id="sw-gain" type="number" min="1" max="40" step="1" disabled={sweepRunning} value={sweepParams.gain} onChange={e => setSweepParams({ ...sweepParams, gain: Number(e.target.value) })} /></div>
              </div>
              {sweepRunning && <progress className="sweep-progress" max="100" value={sweep.progress_pct} />}
              <BandSweepChart results={sweep?.results || []} peakBand={sweep?.peak_band} currentBand={sweep?.current_band} />
            </section>

            <p className="footnote">Configured FPS capture target · local processing · frame-arrival timing · qualitative to semi-quantitative tool (pixel units)</p>
            {!!status.logs?.length && <details className="capture-log"><summary>Capture log</summary><pre>{status.logs.join('\n')}</pre></details>}
          </div>
        </div>
      )}
    </main>
  )
}
