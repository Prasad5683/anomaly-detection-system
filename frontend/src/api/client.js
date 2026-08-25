/**
 * api/client.js
 * Axios instance wired to the FastAPI backend.
 * All API calls in the app go through this instance.
 */
import axios from 'axios'

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const client = axios.create({
  baseURL: BASE_URL,
  timeout: 120_000,       // 2 min — pipeline runs can take time
  headers: { 'Content-Type': 'application/json' },
})

// Response error interceptor — normalise error messages
client.interceptors.response.use(
  (res) => res,
  (err) => {
    const detail = err.response?.data?.detail
    if (typeof detail === 'string') {
      err.message = detail
    } else if (Array.isArray(detail)) {
      err.message = detail.map((d) => d.msg || d).join('; ')
    }
    return Promise.reject(err)
  }
)

// ── Session / Upload ──────────────────────────────────────────────────────────

export const uploadFiles = (files, datasetTypeHint = 'auto', missingAction = 'exclude') => {
  const form = new FormData()
  files.forEach((f) => form.append('files', f))
  form.append('dataset_type_hint', datasetTypeHint)
  form.append('missing_action', missingAction)
  return client.post('/api/sessions/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
}

export const getSession = (sessionId) => client.get(`/api/sessions/${sessionId}`)
export const getSessionSummary = (sessionId) => client.get(`/api/sessions/${sessionId}/summary`)
export const getFusionLog = (sessionId) => client.get(`/api/sessions/${sessionId}/fusion-log`)

// ── Pipeline ──────────────────────────────────────────────────────────────────

export const runPipeline = (sessionId, params) =>
  client.post(`/api/sessions/${sessionId}/run`, params)

export const configurePipeline = (sessionId, params) =>
  client.post(`/api/sessions/${sessionId}/configure`, params)

export const getPipelineStatus = (sessionId) =>
  client.get(`/api/sessions/${sessionId}/status`)

export const getFeaturesSummary = (sessionId) =>
  client.get(`/api/sessions/${sessionId}/features/summary`)

// ── Results ───────────────────────────────────────────────────────────────────

export const getAnomalies = (sessionId, params = {}) =>
  client.get(`/api/sessions/${sessionId}/anomalies`, { params })

export const getAnomalyDetail = (sessionId, recordId) =>
  client.get(`/api/sessions/${sessionId}/anomalies/${recordId}`)

export const validateRecord = (sessionId, recordId) =>
  client.post(`/api/sessions/${sessionId}/anomalies/${recordId}/validate`)

export const getEvaluation = (sessionId) =>
  client.get(`/api/sessions/${sessionId}/evaluation`)

// ── Export ────────────────────────────────────────────────────────────────────

export const getExportCsvUrl = (sessionId) => `${BASE_URL}/api/sessions/${sessionId}/export/csv`
export const getExportPdfUrl = (sessionId) => `${BASE_URL}/api/sessions/${sessionId}/export/pdf`

export default client
