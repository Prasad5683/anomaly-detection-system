/**
 * UploadPage — CSV upload, validation errors, then run analysis.
 */
import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import AppHeader from '../components/AppHeader.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'
import { uploadFiles, runPipeline } from '../api/client.js'

export default function UploadPage() {
  const navigate = useNavigate()
  const [files, setFiles] = useState([])
  const [datasetType, setDatasetType] = useState('auto')
  const [missingAction, setMissingAction] = useState('exclude')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [warnings, setWarnings] = useState([])
  const [session, setSession] = useState(null)

  const onDrop = (event) => {
    event.preventDefault()
    const next = Array.from(event.dataTransfer.files || []).filter((f) => f.name.endsWith('.csv'))
    setFiles(next)
    setError(next.length ? '' : 'Only CSV files are accepted.')
  }

  const onPick = (event) => {
    setFiles(Array.from(event.target.files || []))
    setError('')
    setSession(null)
  }

  const handleUpload = async () => {
    if (!files.length) {
      setError('Choose at least one CSV file.')
      return
    }
    setBusy(true)
    setError('')
    setWarnings([])
    try {
      const { data } = await uploadFiles(files, datasetType, missingAction)
      setSession(data)
      setWarnings(data.warnings || [])
    } catch (err) {
      setError(err.message || 'Upload failed')
      setSession(null)
    } finally {
      setBusy(false)
    }
  }

  const handleRun = async () => {
    if (!session?.session_id) return
    setBusy(true)
    setError('')
    try {
      await runPipeline(session.session_id, {
        contamination: 0.05,
        zscore_threshold: 3.0,
        top_n_features: 3,
      })
      navigate(`/dashboard/${session.session_id}`)
    } catch (err) {
      setError(err.message || 'Pipeline failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <AppHeader />
      <main className="page-body">
        <DisclaimerBanner />
        <h1>Upload public-dataset CSVs</h1>
        <p className="lede">
          Use the sample Census, MGNREGA, or Election CSVs in <code>datasets/</code>.
          Live government APIs are out of scope. Scores are computed on the files you upload.
        </p>

        <section
          className="dropzone"
          onDragOver={(e) => e.preventDefault()}
          onDrop={onDrop}
        >
          <p>Drop CSV files here, or browse</p>
          <input type="file" accept=".csv" multiple onChange={onPick} />
          {files.length > 0 && (
            <ul className="file-list">
              {files.map((f) => <li key={f.name}>{f.name} ({Math.round(f.size / 1024)} KB)</li>)}
            </ul>
          )}
        </section>

        <div className="form-row">
          <label>
            Dataset type
            <select value={datasetType} onChange={(e) => setDatasetType(e.target.value)}>
              <option value="auto">Auto-detect</option>
              <option value="census">Census</option>
              <option value="mgnrega">MGNREGA</option>
              <option value="election">Election</option>
            </select>
          </label>
          <label>
            Columns with &gt;40% missing
            <select value={missingAction} onChange={(e) => setMissingAction(e.target.value)}>
              <option value="exclude">Exclude</option>
              <option value="impute">Impute</option>
            </select>
          </label>
        </div>

        <button className="btn btn-primary" type="button" disabled={busy} onClick={handleUpload}>
          {busy && !session ? 'Uploading…' : 'Validate & ingest'}
        </button>

        {error && <p className="error-text">{error}</p>}
        {warnings.length > 0 && (
          <ul className="warn-list">
            {warnings.map((w, i) => <li key={i}>{w}</li>)}
          </ul>
        )}

        {session && (
          <section className="card" style={{ marginTop: 16 }}>
            <h2>Ingestion complete</h2>
            <p>Session: {session.session_id}</p>
            <p>Type: {session.dataset_type} · {session.record_count} records</p>
            <p>Conflicts detected: {session.conflicts_detected} · resolved: {session.conflicts_resolved}</p>
            <button className="btn btn-primary" type="button" disabled={busy} onClick={handleRun}>
              {busy ? 'Running detection…' : 'Run analysis'}
            </button>
          </section>
        )}
      </main>
    </div>
  )
}
