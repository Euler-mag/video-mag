const PALETTE = ['#b4c7ff', '#9de8ba', '#f3c4a7', '#e2b4ff', '#ffd98a', '#8ce0f5']

function niceMax(value, fallback = 1) {
  if (!Number.isFinite(value) || value <= 0) return fallback
  const mag = 10 ** Math.floor(Math.log10(value))
  const norm = value / mag
  if (norm <= 1.2) return 1.2 * mag
  if (norm <= 2) return 2 * mag
  if (norm <= 5) return 5 * mag
  return 10 * mag
}

export function BandSweepChart({ results = [], peakBand = null, currentBand = null }) {
  const width = 640
  const height = 220
  const pad = { top: 20, right: 16, bottom: 38, left: 48 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  if (!results.length) {
    return (
      <div className="chart-empty">
        {currentBand
          ? `Sweeping ${currentBand.low_hz}–${currentBand.high_hz} Hz… waiting for first band score.`
          : 'Select a Target ROI on the live preview and run a band sweep to fill this graph.'}
      </div>
    )
  }

  const maxScore = niceMax(Math.max(...results.map(r => r.score)), 0.1)
  const barSlot = plotW / results.length
  const barW = Math.max(8, Math.min(44, barSlot * 0.72))

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Live band sweep vibration chart">
      {[0, 0.5, 1].map(frac => {
        const y = pad.top + plotH * (1 - frac)
        return (
          <g key={frac}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#2a3242" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">
              {(maxScore * frac).toFixed(2)}
            </text>
          </g>
        )
      })}
      {results.map((band, index) => {
        const x = pad.left + index * barSlot + (barSlot - barW) / 2
        const barH = Math.max(2, (band.score / maxScore) * plotH)
        const y = pad.top + plotH - barH
        const isPeak = peakBand && band.low_hz === peakBand.low_hz && band.high_hz === peakBand.high_hz
        return (
          <g key={`${band.low_hz}-${band.high_hz}`}>
            <rect x={x} y={y} width={barW} height={barH} rx="3" fill={isPeak ? '#9de8ba' : '#6f8fe8'}>
              <title>{`${band.low_hz}–${band.high_hz} Hz (~${band.rpm_equiv} RPM): score ${band.score}`}</title>
            </rect>
            {(results.length <= 16 || index % 2 === 0) && (
              <text x={x + barW / 2} y={height - 16} textAnchor="middle" fill={isPeak ? '#9de8ba' : '#9aa7be'} fontSize="9.5">
                {`${band.low_hz}–${band.high_hz}`}
              </text>
            )}
          </g>
        )
      })}
      <text x={width / 2} y={height - 2} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        Frequency band (Hz) · Net band-passed motion score
      </text>
    </svg>
  )
}

export function SpectrumChart({ spectrum, peaks = [], expectedHz = null }) {
  const width = 600
  const height = 220
  const pad = { top: 20, right: 16, bottom: 34, left: 48 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  const freqs = spectrum?.f || []
  const total = spectrum?.total || []
  const ax = spectrum?.ax || []
  const ay = spectrum?.ay || []
  if (freqs.length < 2) return <div className="chart-empty">No spectrum data available.</div>

  const maxF = Math.max(freqs[freqs.length - 1], 1)
  const maxA = niceMax(Math.max(...total), 0.05)
  const mapX = f => pad.left + (f / maxF) * plotW
  const mapY = a => pad.top + plotH - (a / maxA) * plotH

  const line = arr => freqs.map((f, i) => `${mapX(f).toFixed(1)},${mapY(arr[i] ?? 0).toFixed(1)}`).join(' ')
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map(frac => maxF * frac)

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Frequency spectrum chart">
      {[0, 0.5, 1].map(frac => {
        const y = pad.top + plotH * (1 - frac)
        return (
          <g key={frac}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#2a3242" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">
              {(maxA * frac).toFixed(3)}
            </text>
          </g>
        )
      })}
      {xTicks.map((tick, idx) => (
        <text key={idx} x={mapX(tick)} y={height - 14} textAnchor="middle" fill="#8b99b1" fontSize="10">
          {tick.toFixed(1)}
        </text>
      ))}
      {expectedHz != null && expectedHz > 0 && expectedHz <= maxF && (
        <g>
          <line x1={mapX(expectedHz)} y1={pad.top} x2={mapX(expectedHz)} y2={pad.top + plotH} stroke="#f3c4a7" strokeDasharray="4 3" />
          <text x={mapX(expectedHz) + 4} y={pad.top + 11} fill="#f3c4a7" fontSize="9.5">
            {`1× ${expectedHz.toFixed(1)} Hz`}
          </text>
        </g>
      )}
      {ax.length === freqs.length && <polyline fill="none" stroke="#6f8fe844" strokeWidth="1" points={line(ax)} />}
      {ay.length === freqs.length && <polyline fill="none" stroke="#9de8ba44" strokeWidth="1" points={line(ay)} />}
      <polyline fill="none" stroke="#b4c7ff" strokeWidth="2" points={line(total)} />
      {peaks.slice(0, 3).map((peak, idx) => (
        <g key={idx}>
          <circle cx={mapX(peak.frequency_hz)} cy={mapY(peak.amp_total_px)} r="3.5" fill={idx === 0 ? '#9de8ba' : '#f3c4a7'} />
          {idx === 0 && (
            <text x={Math.min(width - 95, mapX(peak.frequency_hz) + 6)} y={Math.max(pad.top + 12, mapY(peak.amp_total_px) - 5)} fill="#9de8ba" fontSize="10">
              {`${peak.frequency_hz.toFixed(2)} Hz`}
            </text>
          )}
        </g>
      ))}
      <text x={width / 2} y={height - 2} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        Frequency (Hz) · Amplitude (px)
      </text>
    </svg>
  )
}

export function TimeTraceChart({ trace }) {
  const width = 600
  const height = 220
  const pad = { top: 20, right: 16, bottom: 34, left: 48 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  const t = trace?.t || []
  const x = trace?.x || []
  const y = trace?.y || []
  if (t.length < 2) return <div className="chart-empty">No displacement trace available.</div>

  const maxT = Math.max(t[t.length - 1], 0.1)
  const maxAbs = niceMax(Math.max(...x.map(Math.abs), ...y.map(Math.abs)), 0.1)
  const mapX = tv => pad.left + (tv / maxT) * plotW
  const mapY = v => pad.top + plotH / 2 - (v / maxAbs) * (plotH / 2)
  const line = arr => t.map((tv, i) => `${mapX(tv).toFixed(1)},${mapY(arr[i] ?? 0).toFixed(1)}`).join(' ')

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Horizontal and vertical displacement trace">
      {[-1, 0, 1].map(sign => {
        const py = mapY(sign * maxAbs)
        return (
          <g key={sign}>
            <line x1={pad.left} y1={py} x2={width - pad.right} y2={py} stroke={sign === 0 ? '#3b465c' : '#2a3242'} strokeDasharray={sign === 0 ? undefined : '3 3'} />
            <text x={pad.left - 8} y={py + 4} textAnchor="end" fill="#8b99b1" fontSize="10">
              {(sign * maxAbs).toFixed(2)}
            </text>
          </g>
        )
      })}
      <polyline fill="none" stroke="#b4c7ff" strokeWidth="1.5" points={line(x)} />
      <polyline fill="none" stroke="#9de8ba" strokeWidth="1.5" points={line(y)} />
      <text x={pad.left + 6} y={pad.top + 10} fill="#b4c7ff" fontSize="10">Horizontal (X px)</text>
      <text x={pad.left + 115} y={pad.top + 10} fill="#9de8ba" fontSize="10">Vertical (Y px)</text>
      <text x={width / 2} y={height - 2} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        {`Time (0 – ${maxT.toFixed(1)} s)`}
      </text>
    </svg>
  )
}

export function TrajectoryChart({ trajectory = [] }) {
  const size = 240
  const pad = 28
  const plot = size - pad * 2

  if (trajectory.length < 2) return <div className="chart-empty">No trajectory points available.</div>

  const maxAbs = niceMax(Math.max(...trajectory.map(([xv, yv]) => Math.max(Math.abs(xv), Math.abs(yv)))), 0.1)
  const cx = size / 2
  const cy = size / 2
  const scale = (plot / 2) / maxAbs
  const points = trajectory.map(([xv, yv]) => `${(cx + xv * scale).toFixed(1)},${(cy - yv * scale).toFixed(1)}`).join(' ')

  return (
    <svg className="chart-svg chart-square" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="In-plane trajectory plot">
      <rect x={pad} y={pad} width={plot} height={plot} fill="#11161e" stroke="#2d3647" rx="4" />
      <line x1={pad} y1={cy} x2={size - pad} y2={cy} stroke="#2e384b" />
      <line x1={cx} y1={pad} x2={cx} y2={size - pad} stroke="#2e384b" />
      <polyline fill="none" stroke="#b4c7ff" strokeWidth="1.3" strokeOpacity="0.85" points={points} />
      <text x={cx} y={size - 8} textAnchor="middle" fill="#8b99b1" fontSize="9.5">
        {`±${maxAbs.toFixed(2)} px (X / Y)`}
      </text>
    </svg>
  )
}

export function RpmReportChart({ runs = [] }) {
  const width = 640
  const height = 230
  const pad = { top: 24, right: 20, bottom: 38, left: 52 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  const valid = runs.filter(r => typeof r.rpm === 'number' && r.rpm > 0 && r.metrics?.rms_total_px != null)
  if (!valid.length) {
    return <div className="chart-empty">Run analyses with an RPM value entered (e.g., from your bike dashboard or motor speed) to build the RPM-vs-vibration plot.</div>
  }

  const byPart = new Map()
  for (const run of valid) {
    const part = run.part || 'Housing'
    if (!byPart.has(part)) byPart.set(part, [])
    byPart.get(part).push(run)
  }
  for (const list of byPart.values()) list.sort((a, b) => a.rpm - b.rpm)

  const minRpm = Math.min(...valid.map(r => r.rpm))
  const maxRpm = Math.max(...valid.map(r => r.rpm))
  const spanRpm = Math.max(maxRpm - minRpm, 200)
  const lowRpm = Math.max(0, minRpm - spanRpm * 0.1)
  const highRpm = maxRpm + spanRpm * 0.1
  const maxRms = niceMax(Math.max(...valid.map(r => r.metrics.rms_total_px)), 0.1)

  const mapX = rpm => pad.left + ((rpm - lowRpm) / (highRpm - lowRpm)) * plotW
  const mapY = rms => pad.top + plotH - (rms / maxRms) * plotH
  const parts = Array.from(byPart.entries())

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="RPM versus RMS vibration chart">
      {[0, 0.5, 1].map(frac => {
        const y = pad.top + plotH * (1 - frac)
        return (
          <g key={frac}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#2a3242" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">
              {(maxRms * frac).toFixed(3)}
            </text>
          </g>
        )
      })}
      {[0, 0.25, 0.5, 0.75, 1].map(frac => {
        const rpmVal = lowRpm + (highRpm - lowRpm) * frac
        return (
          <text key={frac} x={mapX(rpmVal)} y={height - 16} textAnchor="middle" fill="#8b99b1" fontSize="10">
            {Math.round(rpmVal)}
          </text>
        )
      })}
      {parts.map(([part, list], pIdx) => {
        const color = PALETTE[pIdx % PALETTE.length]
        const pts = list.map(r => `${mapX(r.rpm).toFixed(1)},${mapY(r.metrics.rms_total_px).toFixed(1)}`).join(' ')
        return (
          <g key={part}>
            {list.length > 1 && <polyline fill="none" stroke={color} strokeWidth="2" points={pts} />}
            {list.map(run => (
              <circle key={run.id} cx={mapX(run.rpm)} cy={mapY(run.metrics.rms_total_px)} r="4.5" fill={color}>
                <title>{`${part} · ${run.rpm} RPM → RMS ${run.metrics.rms_total_px} px (peak ${run.metrics.peak_hz ?? '-'} Hz)`}</title>
              </circle>
            ))}
            <text x={pad.left + pIdx * 120} y={13} fill={color} fontSize="10.5">● {part}</text>
          </g>
        )
      })}
      <text x={width / 2} y={height - 2} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        Speed (RPM) · Total RMS displacement (px)
      </text>
    </svg>
  )
}

function heatColor(t) {
  const v = Math.max(0, Math.min(1, t))
  // Dark-lab plasma-inspired ramp: #0f1524 -> #3b4b9b -> #c05689 -> #f4b96b -> #fff2b2
  const stops = [
    [15, 21, 36],
    [59, 75, 155],
    [192, 86, 137],
    [244, 185, 107],
    [255, 242, 178],
  ]
  const scaled = v * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(scaled))
  const f = scaled - i
  const r = Math.round(stops[i][0] + (stops[i + 1][0] - stops[i][0]) * f)
  const g = Math.round(stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f)
  const b = Math.round(stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f)
  return `rgb(${r},${g},${b})`
}

export function LossCurveChart({ curve = [], label = 'Training Loss' }) {
  const width = 560
  const height = 200
  const pad = { top: 20, right: 16, bottom: 32, left: 50 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  if (curve.length < 2) return <div className="chart-empty">No training curve available.</div>

  const maxEp = Math.max(curve[curve.length - 1].epoch, 1)
  const maxLoss = niceMax(Math.max(...curve.map(c => c.loss)), 0.1)
  const mapX = ep => pad.left + ((ep - 1) / Math.max(maxEp - 1, 1)) * plotW
  const mapY = l => pad.top + plotH - (l / maxLoss) * plotH
  const pts = curve.map(c => `${mapX(c.epoch).toFixed(1)},${mapY(c.loss).toFixed(1)}`).join(' ')

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      {[0, 0.5, 1].map(frac => {
        const y = pad.top + plotH * (1 - frac)
        return (
          <g key={frac}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#2a3242" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">{(maxLoss * frac).toFixed(3)}</text>
          </g>
        )
      })}
      <polyline fill="none" stroke="#9de8ba" strokeWidth="2" points={pts} />
      <text x={pad.left + 6} y={pad.top + 11} fill="#9de8ba" fontSize="10">
        {`Start ${curve[0].loss.toFixed(4)} → End ${curve[curve.length - 1].loss.toFixed(4)}`}
      </text>
      <text x={width / 2} y={height - 4} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        {`Epoch (1 – ${maxEp}) · ${label}`}
      </text>
    </svg>
  )
}

export function AnomalyTimelineChart({ timeline = [], threshold = 0 }) {
  const width = 600
  const height = 220
  const pad = { top: 20, right: 16, bottom: 34, left: 50 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  if (timeline.length < 2) return <div className="chart-empty">No anomaly timeline data available.</div>

  const maxT = Math.max(timeline[timeline.length - 1].time_s, 0.5)
  const maxScore = niceMax(Math.max(threshold * 1.25, ...timeline.map(p => p.score)), 0.1)
  const mapX = t => pad.left + (t / maxT) * plotW
  const mapY = s => pad.top + plotH - (s / maxScore) * plotH
  const pts = timeline.map(p => `${mapX(p.time_s).toFixed(1)},${mapY(p.score).toFixed(1)}`).join(' ')
  const threshY = mapY(threshold)

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Anomaly score timeline">
      {[0, 0.5, 1].map(frac => {
        const y = pad.top + plotH * (1 - frac)
        return (
          <g key={frac}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#2a3242" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">{(maxScore * frac).toFixed(2)}</text>
          </g>
        )
      })}
      <line x1={pad.left} y1={threshY} x2={width - pad.right} y2={threshY} stroke="#ff8e8e" strokeWidth="1.5" strokeDasharray="5 4" />
      <text x={width - pad.right - 4} y={Math.max(pad.top + 11, threshY - 5)} textAnchor="end" fill="#ff8e8e" fontSize="10">
        {`Threshold (${threshold.toFixed(3)})`}
      </text>
      <polyline fill="none" stroke="#b4c7ff" strokeWidth="1.8" points={pts} />
      {timeline.map((p, idx) => (
        <circle key={idx} cx={mapX(p.time_s)} cy={mapY(p.score)} r="3.2" fill={p.is_anomaly ? '#ff7b7b' : '#9de8ba'}>
          <title>{`t=${p.time_s}s · MSE=${p.score} · ${p.is_anomaly ? 'ANOMALY' : 'Normal'}`}</title>
        </circle>
      ))}
      <text x={width / 2} y={height - 4} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        {`Time (0 – ${maxT.toFixed(1)} s) · Autoencoder Reconstruction Error (MSE)`}
      </text>
    </svg>
  )
}

export function FeatureSpaceScatterChart({ pca }) {
  const width = 560
  const height = 220
  const pad = { top: 24, right: 16, bottom: 32, left: 46 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  const basePts = pca?.baseline || []
  const testPts = pca?.test || []
  if (!basePts.length && !testPts.length) return <div className="chart-empty">No PCA projection data.</div>

  const allX = [...basePts.map(p => p[0]), ...testPts.map(p => p[0])]
  const allY = [...basePts.map(p => p[1]), ...testPts.map(p => p[1])]
  const minX = Math.min(...allX)
  const maxX = Math.max(...allX)
  const minY = Math.min(...allY)
  const maxY = Math.max(...allY)
  const spanX = Math.max(maxX - minX, 0.5)
  const spanY = Math.max(maxY - minY, 0.5)

  const mapX = v => pad.left + ((v - minX + spanX * 0.08) / (spanX * 1.16)) * plotW
  const mapY = v => pad.top + plotH - ((v - minY + spanY * 0.08) / (spanY * 1.16)) * plotH
  const ev = pca?.explained_var_pct || [0, 0]

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="2D PCA feature space scatter plot">
      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="#11161e" stroke="#2d3647" rx="4" />
      <text x={pad.left + 6} y={14} fill="#6f8fe8" fontSize="10.5">● Healthy baseline</text>
      <text x={pad.left + 135} y={14} fill="#9de8ba" fontSize="10.5">● Test (normal)</text>
      <text x={pad.left + 248} y={14} fill="#ff7b7b" fontSize="10.5">● Test (anomaly)</text>
      {basePts.map((p, i) => (
        <circle key={`b-${i}`} cx={mapX(p[0])} cy={mapY(p[1])} r="4" fill="#6f8fe8" fillOpacity="0.8">
          <title>{`Baseline window ${i + 1} (PC1=${p[0]}, PC2=${p[1]})`}</title>
        </circle>
      ))}
      {testPts.map((p, i) => (
        <circle key={`t-${i}`} cx={mapX(p[0])} cy={mapY(p[1])} r="4.5" fill={p[2] ? '#ff7b7b' : '#9de8ba'} stroke="#0b0f17" strokeWidth="0.8">
          <title>{`Test t=${p[3]}s · ${p[2] ? 'Anomaly' : 'Normal'} (PC1=${p[0]}, PC2=${p[1]})`}</title>
        </circle>
      ))}
      <text x={width / 2} y={height - 4} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        {`PC1 (${ev[0] ?? 0}% var) vs PC2 (${ev[1] ?? 0}% var)`}
      </text>
    </svg>
  )
}

export function HorizontalBarChart({ items = [], valueKey = 'recon_error', labelKey = 'label', unit = '', accent = '#b4c7ff' }) {
  const width = 560
  const rowH = 26
  const pad = { top: 10, right: 64, bottom: 10, left: 145 }
  const height = Math.max(120, pad.top + pad.bottom + items.length * rowH)
  const plotW = width - pad.left - pad.right

  if (!items.length) return <div className="chart-empty">No feature contribution scores available.</div>

  const maxVal = Math.max(...items.map(it => Number(it[valueKey]) || 0), 1e-6)

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Feature ranking bar chart">
      {items.map((item, idx) => {
        const val = Number(item[valueKey]) || 0
        const barW = Math.max(2, (val / maxVal) * plotW)
        const y = pad.top + idx * rowH
        return (
          <g key={item.feature || idx}>
            <text x={pad.left - 8} y={y + 16} textAnchor="end" fill="#c6d0e3" fontSize="10.5">{item[labelKey]}</text>
            <rect x={pad.left} y={y + 4} width={barW} height={15} rx="3" fill={accent} fillOpacity={1 - idx * 0.06} />
            <text x={pad.left + barW + 6} y={y + 15} fill="#9aa7be" fontSize="10">
              {`${val.toFixed(val >= 10 ? 1 : 3)}${unit}`}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export function ConfusionMatrixChart({ classes = [], matrix = [] }) {
  if (!classes.length || !matrix.length) return <div className="chart-empty">No confusion matrix available.</div>

  const n = classes.length
  const cell = Math.min(72, Math.max(44, Math.floor(240 / n)))
  const left = 115
  const top = 46
  const width = left + n * cell + 20
  const height = top + n * cell + 34
  const maxVal = Math.max(1, ...matrix.flat())

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Classification confusion matrix">
      <text x={left + (n * cell) / 2} y={14} textAnchor="middle" fill="#8c9bba" fontSize="10.5">Predicted class</text>
      {classes.map((c, j) => (
        <text key={`col-${j}`} x={left + j * cell + cell / 2} y={34} textAnchor="middle" fill="#d4def0" fontSize="10">
          {c.length > 11 ? `${c.slice(0, 10)}…` : c}
        </text>
      ))}
      {matrix.map((row, i) => (
        <g key={`row-${i}`}>
          <text x={left - 8} y={top + i * cell + cell / 2 + 4} textAnchor="end" fill="#d4def0" fontSize="10">
            {classes[i].length > 14 ? `${classes[i].slice(0, 13)}…` : classes[i]}
          </text>
          {row.map((val, j) => {
            const frac = val / maxVal
            const fill = i === j
              ? `rgba(157, 232, 186, ${(0.14 + 0.65 * frac).toFixed(2)})`
              : `rgba(255, 123, 123, ${(val > 0 ? 0.18 + 0.6 * frac : 0.04).toFixed(2)})`
            return (
              <g key={`c-${i}-${j}`}>
                <rect x={left + j * cell + 2} y={top + i * cell + 2} width={cell - 4} height={cell - 4} rx="5" fill={fill} stroke="#2d3647" />
                <text x={left + j * cell + cell / 2} y={top + i * cell + cell / 2 + 5} textAnchor="middle" fill="#f3f6fc" fontSize="13" fontWeight="600">
                  {val}
                </text>
              </g>
            )
          })}
        </g>
      ))}
      <text x={left - 8} y={top + n * cell + 20} textAnchor="end" fill="#7d8ba3" fontSize="9.5">Rows = True</text>
    </svg>
  )
}

export function ClassProbabilityChart({ timeline = [], classes = [] }) {
  const width = 600
  const height = 220
  const pad = { top: 26, right: 16, bottom: 32, left: 46 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  if (timeline.length < 2 || !classes.length) return <div className="chart-empty">Select a target run to plot predicted class probabilities over time.</div>

  const maxT = Math.max(timeline[timeline.length - 1].time_s, 0.5)
  const mapX = t => pad.left + (t / maxT) * plotW
  const mapY = p => pad.top + plotH - p * plotH

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Class probability timeline">
      {[0, 0.5, 1].map(frac => {
        const y = mapY(frac)
        return (
          <g key={frac}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#2a3242" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">{`${Math.round(frac * 100)}%`}</text>
          </g>
        )
      })}
      {classes.map((cls, cIdx) => {
        const color = PALETTE[cIdx % PALETTE.length]
        const pts = timeline.map(pt => `${mapX(pt.time_s).toFixed(1)},${mapY(pt.probs?.[cls] ?? 0).toFixed(1)}`).join(' ')
        return (
          <g key={cls}>
            <polyline fill="none" stroke={color} strokeWidth="2" points={pts} />
            <text x={pad.left + cIdx * 125} y={14} fill={color} fontSize="10.5">● {cls}</text>
          </g>
        )
      })}
      <text x={width / 2} y={height - 4} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        {`Time (0 – ${maxT.toFixed(1)} s) · Predicted class probability`}
      </text>
    </svg>
  )
}

export function SpectrogramChart({ spectrogram, regimes }) {
  const width = 640
  const height = 265
  const pad = { top: 18, right: 18, bottom: 58, left: 48 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  const freqs = spectrogram?.freqs_hz || []
  const times = spectrogram?.times_s || []
  const matrix = spectrogram?.matrix || []
  const maxAmp = Math.max(spectrogram?.max_amp_px || 0, 1e-6)
  if (!freqs.length || !times.length || !matrix.length) {
    return <div className="chart-empty">Select a saved analysis run to compute its STFT spectrogram &amp; K-Means operating regimes.</div>
  }

  const nF = freqs.length
  const nT = times.length
  const cellW = plotW / nT
  const cellH = plotH / nF
  const regimeTl = regimes?.timeline || []
  const maxT = Math.max(times[times.length - 1], 0.5)

  return (
    <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="STFT spectrogram heatmap and operating regimes">
      {matrix.map((row, fi) => {
        const y = pad.top + plotH - (fi + 1) * cellH
        return row.map((val, ti) => (
          <rect
            key={`${fi}-${ti}`}
            x={pad.left + ti * cellW}
            y={y}
            width={cellW + 0.6}
            height={cellH + 0.6}
            fill={heatColor(Math.sqrt(val / maxAmp))}
          >
            <title>{`t=${times[ti]}s · f=${freqs[fi]} Hz · amp=${val} px`}</title>
          </rect>
        ))
      })}
      {[0, 0.5, 1].map(frac => {
        const fVal = freqs[0] + (freqs[nF - 1] - freqs[0]) * frac
        const y = pad.top + plotH * (1 - frac)
        return (
          <text key={frac} x={pad.left - 8} y={y + 4} textAnchor="end" fill="#8b99b1" fontSize="10">
            {`${fVal.toFixed(1)}`}
          </text>
        )
      })}
      {!!regimeTl.length && (
        <g>
          <text x={pad.left - 8} y={pad.top + plotH + 22} textAnchor="end" fill="#8b99b1" fontSize="9.5">Regime</text>
          {regimeTl.map((item, idx) => {
            const x0 = idx === 0 ? pad.left : pad.left + (item.time_s / maxT) * plotW
            const nextT = idx + 1 < regimeTl.length ? regimeTl[idx + 1].time_s : maxT
            const x1 = idx + 1 < regimeTl.length ? pad.left + (nextT / maxT) * plotW : pad.left + plotW
            const w = Math.max(2, x1 - x0 + 0.8)
            return (
              <rect
                key={idx}
                x={Math.min(pad.left + plotW - 2, x0)}
                y={pad.top + plotH + 11}
                width={Math.min(w, pad.left + plotW - x0)}
                height={14}
                fill={PALETTE[item.regime % PALETTE.length]}
              >
                <title>{`t=${item.time_s}s · Regime ${item.regime + 1}`}</title>
              </rect>
            )
          })}
        </g>
      )}
      <text x={width / 2} y={height - 6} textAnchor="middle" fill="#7d8ba3" fontSize="10">
        {`Time (0 – ${maxT.toFixed(1)} s) · Frequency (${freqs[0]}–${freqs[nF - 1]} Hz) · Max ${maxAmp.toFixed(3)} px`}
      </text>
    </svg>
  )
}
