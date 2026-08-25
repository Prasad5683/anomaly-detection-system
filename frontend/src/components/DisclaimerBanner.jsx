/**
 * DisclaimerBanner — persistent reminder that outputs are review leads, not verdicts.
 * Requirement FR-DASH-05.
 */
import React from 'react'

const styles = {
  banner: {
    background: '#fff3cd',
    border: '1px solid #ffc107',
    borderLeft: '4px solid #e65100',
    borderRadius: 6,
    padding: '10px 16px',
    margin: '0 0 16px 0',
    fontSize: 13,
    color: '#5d4037',
    display: 'flex',
    alignItems: 'center',
    gap: 8,
  },
  icon: { fontSize: 16, flexShrink: 0 },
}

export default function DisclaimerBanner() {
  return (
    <div style={styles.banner} role="note" aria-label="Important disclaimer">
      <span style={styles.icon}>⚠️</span>
      <span>
        <strong>Important:</strong> All outputs are statistical review leads for human
        auditors. This system does not produce fraud verdicts or confirm any wrongdoing.
        Every finding must be independently reviewed before action is taken.
      </span>
    </div>
  )
}
