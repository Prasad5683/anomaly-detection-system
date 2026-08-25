/**
 * SummaryPanel — dataset summary statistics after a pipeline run.
 * Requirement FR-DASH-01.
 */
import React from 'react'

const card = {
  background: '#fff',
  border: '1px solid #e0e0e0',
  borderRadius: 8,
  padding: '16px 20px',
  flex: '1 1 160px',
  minWidth: 140,
}
const label = { fontSize: 11, color: '#666', textTransform: 'uppercase', letterSpacing: 0.5 }
const value = { fontSize: 28, fontWeight: 700, color: '#1a1a2e', margin: '4px 0' }
const sub = { fontSize: 12, color: '#888' }

export default function SummaryPanel({ summary }) {
  if (!summary) return null
  const anomalyPct = summary.anomaly_pct ?? 0

  return (
    <section aria-label="Dataset summary">
      <h2 style={{ fontSize: 15, fontWeight: 600, marginBottom: 10, color: '#444' }}>
        Dataset Summary
      </h2>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
        <div style={card}>
          <div style={label}>Total Records</div>
          <div style={value}>{summary.record_count?.toLocaleString()}</div>
          <div style={sub}>Dataset: {summary.dataset_type}</div>
        </div>
        <div style={card}>
          <div style={label}>Features</div>
          <div style={value}>{summary.column_count}</div>
          <div style={sub}>{summary.numeric_columns?.length} numeric</div>
        </div>
        <div style={{ ...card, borderTop: `3px solid ${anomalyPct > 10 ? '#e53935' : '#ff9800'}` }}>
          <div style={label}>Anomalies</div>
          <div style={{ ...value, color: '#e53935' }}>{summary.anomaly_count}</div>
          <div style={sub}>{anomalyPct.toFixed(1)}% of records</div>
        </div>
        <div style={card}>
          <div style={label}>Status</div>
          <div style={{ ...value, fontSize: 18 }}>
            <StatusBadge status={summary.status} />
          </div>
        </div>
      </div>
    </section>
  )
}

function StatusBadge({ status }) {
  const colours = {
    complete: '#2e7d32',
    running: '#1565c0',
    ingested: '#6a1b9a',
    error: '#c62828',
    pending: '#e65100',
  }
  return (
    <span style={{
      background: colours[status] || '#666',
      color: '#fff',
      borderRadius: 12,
      padding: '3px 10px',
      fontSize: 12,
      fontWeight: 600,
      textTransform: 'capitalize',
    }}>
      {status}
    </span>
  )
}
