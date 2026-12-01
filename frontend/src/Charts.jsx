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
