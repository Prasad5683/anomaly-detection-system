/**
 * ResultsPage — sortable/filterable anomaly table + explanation drawer + export.
 */
import React, { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import AppHeader from '../components/AppHeader.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'
import ExplanationDrawer from '../components/ExplanationDrawer.jsx'
import { getAnomalies, getExportCsvUrl, getExportPdfUrl } from '../api/client.js'

export default function ResultsPage() {
  const { sessionId } = useParams()
  const [rows, setRows] = useState([])
  const [total, setTotal] = useState(0)
  const [sortBy, setSortBy] = useState('composite_score')
  const [sortOrder, setSortOrder] = useState('desc')
  const [flagSource, setFlagSource] = useState('')
  const [minScore, setMinScore] = useState('')
  const [selectedId, setSelectedId] = useState(null)
  const [error, setError] = useState('')

  const load = async () => {
    setError('')
    try {
      const params = { sort_by: sortBy, sort_order: sortOrder, page_size: 100 }
      if (flagSource) params.flag_source = flagSource
      if (minScore !== '') params.min_score = Number(minScore)
      const { data } = await getAnomalies(sessionId, params)
      setRows(data.anomalies)
      setTotal(data.total)
    } catch (err) {
      setError(err.message || 'Failed to load anomalies')
    }
  }

  useEffect(() => { load() }, [sessionId, sortBy, sortOrder, flagSource, minScore])

  const toggleSort = (field) => {
    if (sortBy === field) {
      setSortOrder(sortOrder === 'desc' ? 'asc' : 'desc')
    } else {
      setSortBy(field)
      setSortOrder('desc')
    }
  }

  return (
    <div className="page">
      <AppHeader />
      <main className="page-body">
        <DisclaimerBanner />
        <div className="page-title-row">
          <h1>Flagged records</h1>
          <Link to={`/dashboard/${sessionId}`}>Back to dashboard</Link>
        </div>
        <p className="lede">{total} ranked review leads. Click a row for SHAP/DIFFI explanation.</p>

        <div className="form-row">
          <label>
            Detector filter
            <select value={flagSource} onChange={(e) => setFlagSource(e.target.value)}>
              <option value="">All</option>
              <option value="isolation_forest">Isolation Forest</option>
              <option value="zscore">Z-score</option>
              <option value="hysteresis">Hysteresis</option>
            </select>
          </label>
          <label>
            Minimum score
            <input
              type="number" step="0.01" value={minScore}
              onChange={(e) => setMinScore(e.target.value)}
              placeholder="0"
            />
          </label>
          <a className="btn btn-ghost" href={getExportCsvUrl(sessionId)}>Export CSV</a>
          <a className="btn btn-ghost" href={getExportPdfUrl(sessionId)}>Export PDF</a>
        </div>

        {error && <p className="error-text">{error}</p>}

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th><button type="button" className="th-btn" onClick={() => toggleSort('record_index')}>Row</button></th>
                <th><button type="button" className="th-btn" onClick={() => toggleSort('composite_score')}>Score</button></th>
                <th>Detectors</th>
                <th>Top features</th>
                <th>LLM</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} onClick={() => setSelectedId(r.id)} className="click-row">
                  <td>{r.record_index}</td>
                  <td>{r.composite_score}</td>
                  <td>{(r.flag_sources || []).join(', ')}</td>
                  <td>{(r.top_features || []).join(', ')}</td>
                  <td>{r.llm_verdict || 'not_run'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {selectedId != null && (
          <ExplanationDrawer
            sessionId={sessionId}
            recordId={selectedId}
            onClose={() => setSelectedId(null)}
          />
        )}
      </main>
    </div>
  )
}
