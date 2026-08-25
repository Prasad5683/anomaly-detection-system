/**
 * ConfigPanel — lets auditors adjust detection parameters and re-run.
 * Requirement FR-DASH-06, FR-DET-04.
 */
import React, { useState } from 'react'
import Tooltip from './Tooltip.jsx'

const panelStyle = {
  background: '#fff',
  border: '1px solid #e0e0e0',
  borderRadius: 8,
  padding: '16px 20px',
  marginTop: 16,
}
const row = { display: 'flex', alignItems: 'center', gap: 12, marginBottom: 14, flexWrap: 'wrap' }
const label = { fontSize: 13, fontWeight: 500, minWidth: 160, color: '#333' }
const inputStyle = { border: '1px solid #ccc', borderRadius: 4, padding: '5px 10px', fontSize: 13, width: 90 }
const btn = (disabled) => ({
  background: disabled ? '#ccc' : '#1565c0',
  color: '#fff',
  border: 'none',
  borderRadius: 6,
  padding: '8px 20px',
  cursor: disabled ? 'not-allowed' : 'pointer',
  fontWeight: 600,
  fontSize: 13,
  marginTop: 4,
})

export default function ConfigPanel({ config, onRerun, loading }) {
  const [contamination, setContamination] = useState(config?.contamination ?? 0.05)
  const [zscoreThreshold, setZscoreThreshold] = useState(config?.zscore_threshold ?? 3.0)
  const [topN, setTopN] = useState(config?.top_n_features ?? 3)

  const handleRerun = () => {
    onRerun({ contamination: parseFloat(contamination), zscore_threshold: parseFloat(zscoreThreshold), top_n_features: parseInt(topN, 10) })
  }

  return (
    <section style={panelStyle} aria-label="Detection configuration">
      <h3 style={{ fontSize: 14, fontWeight: 600, color: '#444', marginBottom: 14 }}>
        Detection Configuration
      </h3>
      <div style={row}>
        <span style={label}>
          <Tooltip term="contamination">Contamination</Tooltip>
        </span>
        <input
          type="number" min="0.001" max="0.499" step="0.01"
          value={contamination} onChange={(e) => setContamination(e.target.value)}
          style={inputStyle} aria-label="Contamination parameter"
        />
        <span style={{ fontSize: 11, color: '#888' }}>Expected fraction of anomalies (0.001–0.499)</span>
      </div>
      <div style={row}>
        <span style={label}>
          <Tooltip term="z-score">Z-Score Threshold</Tooltip>
        </span>
        <input
          type="number" min="1" max="10" step="0.5"
          value={zscoreThreshold} onChange={(e) => setZscoreThreshold(e.target.value)}
          style={inputStyle} aria-label="Z-score threshold"
        />
        <span style={{ fontSize: 11, color: '#888' }}>Flag records where |z| exceeds this value</span>
      </div>
      <div style={row}>
        <span style={label}>Top Features in Explanation</span>
        <input
          type="number" min="1" max="10" step="1"
          value={topN} onChange={(e) => setTopN(e.target.value)}
          style={inputStyle} aria-label="Top N features"
        />
        <span style={{ fontSize: 11, color: '#888' }}>How many features to name in explanations</span>
      </div>
      <button onClick={handleRerun} disabled={loading} style={btn(loading)} aria-busy={loading}>
        {loading ? 'Re-running…' : 'Re-run Detection'}
      </button>
      <p style={{ fontSize: 11, color: '#888', marginTop: 8 }}>
        Re-running applies new parameters without re-uploading data.
      </p>
    </section>
  )
}
