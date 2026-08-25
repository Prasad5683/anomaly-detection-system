/**
 * Tooltip — accessible tooltip for ML concepts shown in the UI.
 * Requirement NFR-USE-02.
 */
import React, { useState } from 'react'

const GLOSSARY = {
  'anomaly score': 'A composite score (0–1) ranking how anomalous a record is. Higher = more anomalous. Combines Isolation Forest, z-score, and hysteresis signals.',
  'SHAP value': 'Measures how much each feature contributed to this record\'s anomaly score relative to the model baseline. Positive = pushed toward anomaly, negative = pulled toward normal.',
  'DIFFI importance': 'Depth-based Isolation Forest Feature Importance. Features used at shallower tree depths receive higher importance scores — they isolated this record fastest.',
  'isolation forest': 'An anomaly detection algorithm that isolates records by randomly partitioning features. Anomalous records require fewer splits to isolate, producing lower decision function scores.',
  'z-score': 'Measures how many standard deviations a value is from the population mean. Values beyond ±3 are statistically unusual (occurs ~0.3% of the time in normal data).',
  'hysteresis': 'A detection method that sets a flag when a value crosses an upper threshold and only clears it once the value drops below a lower threshold — prevents repeated false alarms for borderline values.',
  'contamination': 'The expected fraction of anomalies in your dataset. Setting this to 0.05 means you expect ~5% of records to be anomalous.',
}

export default function Tooltip({ term, children }) {
  const [visible, setVisible] = useState(false)
  const definition = GLOSSARY[term?.toLowerCase()] || 'No definition available.'

  return (
    <span style={{ position: 'relative', display: 'inline-block' }}>
      <span
        onMouseEnter={() => setVisible(true)}
        onMouseLeave={() => setVisible(false)}
        onFocus={() => setVisible(true)}
        onBlur={() => setVisible(false)}
        tabIndex={0}
        role="button"
        aria-label={`Definition of ${term}`}
        style={{ cursor: 'help', borderBottom: '1px dotted #1976d2', color: '#1976d2' }}
      >
        {children || term}
      </span>
      {visible && (
        <span
          role="tooltip"
          style={{
            position: 'absolute',
            bottom: '125%',
            left: '50%',
            transform: 'translateX(-50%)',
            background: '#333',
            color: '#fff',
            padding: '8px 12px',
            borderRadius: 6,
            fontSize: 12,
            width: 260,
            zIndex: 1000,
            boxShadow: '0 2px 8px rgba(0,0,0,0.3)',
            lineHeight: 1.4,
            pointerEvents: 'none',
          }}
        >
          <strong>{term}:</strong> {definition}
        </span>
      )}
    </span>
  )
}
