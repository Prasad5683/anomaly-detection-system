/**
 * EvaluationPanel — precision/recall/F1/AUC when ground truth is present.
 * Requirement FR-EVAL-01, FR-EVAL-02.
 */
import React from 'react'

const metricCard = (color) => ({
  background: '#fff',
  border: `2px solid ${color}`,
  borderRadius: 8,
  padding: '12px 16px',
  flex: '1 1 120px',
  minWidth: 110,
  textAlign: 'center',
})

export default function EvaluationPanel({ evaluation }) {
  if (!evaluation) return null

  if (!evaluation.ground_truth_available) {
    return (
      <section style={{ background: '#f5f5f5', borderRadius: 8, padding: '14px 18px', marginTop: 16 }}>
        <h3 style={{ fontSize: 13, fontWeight: 600, color: '#555', marginBottom: 4 }}>
          Evaluation Metrics
        </h3>
        <p style={{ fontSize: 12, color: '#777' }}>{evaluation.message}</p>
      </section>
    )
  }

  const metrics = [
    { label: 'Precision', value: evaluation.precision, color: '#1565c0' },
    { label: 'Recall', value: evaluation.recall, color: '#2e7d32' },
    { label: 'F1 Score', value: evaluation.f1, color: '#6a1b9a' },
    { label: 'ROC-AUC', value: evaluation.roc_auc, color: '#e65100' },
  ]
  const cm = evaluation.confusion_matrix

  return (
    <section style={{ marginTop: 16 }}>
      <h3 style={{ fontSize: 14, fontWeight: 600, color: '#444', marginBottom: 10 }}>
        Evaluation Metrics{' '}
        <span style={{ fontSize: 11, fontWeight: 400, color: '#888' }}>
          (ground-truth labels present)
        </span>
      </h3>
      <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 12 }}>
        {metrics.map((m) => (
          <div key={m.label} style={metricCard(m.color)}>
            <div style={{ fontSize: 10, color: '#777', textTransform: 'uppercase', letterSpacing: 0.5 }}>
              {m.label}
            </div>
            <div style={{ fontSize: 24, fontWeight: 700, color: m.color }}>
              {m.value != null ? m.value.toFixed(3) : 'N/A'}
            </div>
          </div>
        ))}
      </div>
      {cm && (
        <div style={{ fontSize: 12, color: '#555', background: '#fff', borderRadius: 6, padding: 10, border: '1px solid #e0e0e0' }}>
          <strong>Confusion matrix:</strong>&nbsp;
          TP={cm.tp} FP={cm.fp} FN={cm.fn} TN={cm.tn}
          &nbsp;·&nbsp;
          <em style={{ color: '#888' }}>{evaluation.note}</em>
        </div>
      )}
    </section>
  )
}
