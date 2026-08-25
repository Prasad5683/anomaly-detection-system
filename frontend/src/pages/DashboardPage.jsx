/**
 * DashboardPage — summary, evaluation, config, pipeline status.
 */
import React, { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import AppHeader from '../components/AppHeader.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'
import SummaryPanel from '../components/SummaryPanel.jsx'
import EvaluationPanel from '../components/EvaluationPanel.jsx'
import ConfigPanel from '../components/ConfigPanel.jsx'
import {
  getSession, getSessionSummary, getEvaluation, getPipelineStatus,
  configurePipeline, getFusionLog,
} from '../api/client.js'

export default function DashboardPage() {
  const { sessionId } = useParams()
  const [summary, setSummary] = useState(null)
  const [evaluation, setEvaluation] = useState(null)
  const [session, setSession] = useState(null)
  const [status, setStatus] = useState(null)
  const [fusion, setFusion] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const refresh = async () => {
    setError('')
    const [sum, sess, evaln, st, fus] = await Promise.all([
      getSessionSummary(sessionId),
      getSession(sessionId),
      getEvaluation(sessionId).catch(() => ({ data: null })),
      getPipelineStatus(sessionId),
      getFusionLog(sessionId),
    ])
    setSummary(sum.data)
    setSession(sess.data)
    setEvaluation(evaln.data)
    setStatus(st.data)
    setFusion(fus.data)
  }

  useEffect(() => {
    refresh().catch((err) => setError(err.message || 'Failed to load dashboard'))
  }, [sessionId])

  const onRerun = async (params) => {
    setLoading(true)
    setError('')
    try {
      await configurePipeline(sessionId, params)
      await refresh()
    } catch (err) {
      setError(err.message || 'Re-run failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <AppHeader />
      <main className="page-body">
        <DisclaimerBanner />
        <div className="page-title-row">
          <h1>Auditor dashboard</h1>
          <Link className="btn btn-primary" to={`/dashboard/${sessionId}/results`}>
            Open flagged records
          </Link>
        </div>
        {error && <p className="error-text">{error}</p>}
        <SummaryPanel summary={summary} />
        <EvaluationPanel evaluation={evaluation} />
        <ConfigPanel config={session?.config} onRerun={onRerun} loading={loading} />

        <section className="card" style={{ marginTop: 16 }}>
          <h3>Pipeline stages</h3>
          <ul className="stage-list">
            {(status?.stages || []).map((s) => (
              <li key={s.stage}>
                <strong>{s.stage}</strong> — {s.status}
                {s.message ? `: ${s.message}` : ''}
              </li>
            ))}
          </ul>
        </section>

        {fusion && (
          <section className="card" style={{ marginTop: 16 }}>
            <h3>Fusion log</h3>
            <p style={{ fontSize: 13, color: '#666' }}>
              {fusion.total_resolutions} conflict resolution(s) logged for this session.
            </p>
            {fusion.total_resolutions > 0 && (
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Entity</th>
                    <th>Field</th>
                    <th>Resolved</th>
                    <th>Strategy</th>
                  </tr>
                </thead>
                <tbody>
                  {fusion.entries.slice(0, 8).map((e) => (
                    <tr key={e.id}>
                      <td>{e.entity_key}</td>
                      <td>{e.field_name}</td>
                      <td>{e.resolved_value}</td>
                      <td>{e.strategy}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
        )}
      </main>
    </div>
  )
}
