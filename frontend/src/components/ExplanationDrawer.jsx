/**
 * ExplanationDrawer — full SHAP/DIFFI explanation + optional LLM validation.
 * All values come from the live API for this specific record.
 */
import React, { useEffect, useState } from 'react'
import { getAnomalyDetail, validateRecord } from '../api/client.js'
import ShapChart from './ShapChart.jsx'
import DiffiChart from './DiffiChart.jsx'
import Tooltip from './Tooltip.jsx'

const overlay = {
  position: 'fixed', inset: 0, background: 'rgba(15,23,42,0.45)', zIndex: 40,
}
const drawer = {
  position: 'fixed', top: 0, right: 0, height: '100%', width: 'min(560px, 100%)',
  background: '#f8fafc', zIndex: 41, overflowY: 'auto',
  boxShadow: '-8px 0 24px rgba(0,0,0,0.15)', padding: '20px 22px 40px',
}

const verdictStyle = (v) => {
  const map = {
    supports_anomaly: { bg: '#fdecea', color: '#b71c1c', label: 'Supports anomaly' },
    plausible_alternative: { bg: '#e8f5e9', color: '#1b5e20', label: 'Plausible alternative' },
    insufficient_context: { bg: '#fff8e1', color: '#e65100', label: 'Insufficient context' },
    mock_mode: { bg: '#eceff1', color: '#37474f', label: 'Offline mock (not a real LLM call)' },
    not_run: { bg: '#eceff1', color: '#546e7a', label: 'Not run' },
  }
  return map[v] || map.not_run
}

export default function ExplanationDrawer({ sessionId, recordId, onClose }) {
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [validating, setValidating] = useState(false)

  const load = async () => {
    setLoading(true)
    setError('')
    try {
      const { data } = await getAnomalyDetail(sessionId, recordId)
      setDetail(data)
    } catch (err) {
      setError(err.message || 'Failed to load explanation')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [sessionId, recordId])

  const runValidation = async () => {
    setValidating(true)
    setError('')
    try {
      await validateRecord(sessionId, recordId)
      await load()
    } catch (err) {
      setError(err.message || 'Validation failed')
    } finally {
      setValidating(false)
    }
  }

  const v = verdictStyle(detail?.llm_verdict)

  return (
    <>
      <div style={overlay} onClick={onClose} aria-hidden="true" />
      <aside style={drawer} role="dialog" aria-label="Anomaly explanation">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <h2 style={{ fontSize: 18, margin: 0 }}>Record explanation</h2>
          <button className="btn btn-ghost" onClick={onClose} type="button">Close</button>
        </div>

        {loading && <p>Loading live attribution for this record…</p>}
        {error && <p className="error-text">{error}</p>}

        {detail && (
          <>
            <p style={{ fontSize: 13, color: '#546e7a', marginBottom: 12 }}>
              Row {detail.record_index} · <Tooltip term="anomaly score">score</Tooltip> {detail.composite_score}
              {' '}· detectors: {(detail.flag_sources || []).join(', ') || '—'}
            </p>

            <section className="card" style={{ marginBottom: 14 }}>
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>Plain-language explanation</h3>
              <p style={{ fontSize: 14, lineHeight: 1.5 }}>{detail.explanation}</p>
            </section>

            <ShapChart shapValues={detail.shap_values} />
            <DiffiChart diffiScores={detail.diffi_scores} />

            <section className="card" style={{ marginBottom: 14 }}>
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>LLM plausibility check</h3>
              <span style={{
                display: 'inline-block', background: v.bg, color: v.color,
                borderRadius: 12, padding: '3px 10px', fontSize: 12, fontWeight: 600, marginBottom: 8,
              }}>
                {v.label}
              </span>
              {detail.llm_reasoning ? (
                <p style={{ fontSize: 13, lineHeight: 1.5, marginTop: 8 }}>{detail.llm_reasoning}</p>
              ) : (
                <p style={{ fontSize: 13, color: '#789' }}>Not run. Optional — the pipeline works without this step.</p>
              )}
              {detail.llm_confidence > 0 && (
                <p style={{ fontSize: 12, color: '#789', marginTop: 6 }}>Confidence: {detail.llm_confidence}</p>
              )}
              <button
                className="btn btn-primary"
                style={{ marginTop: 10 }}
                type="button"
                disabled={validating}
                onClick={runValidation}
              >
                {validating ? 'Calling validator…' : 'Run LLM validation'}
              </button>
            </section>

            <section className="card">
              <h3 style={{ fontSize: 14, marginBottom: 8 }}>Raw record fields</h3>
              <table className="data-table compact">
                <tbody>
                  {Object.entries(detail.raw_record || {}).map(([k, val]) => (
                    <tr key={k}>
                      <th>{k}</th>
                      <td>{String(val)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </>
        )}
      </aside>
    </>
  )
}
