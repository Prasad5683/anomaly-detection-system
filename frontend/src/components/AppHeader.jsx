/**
 * AppHeader — shared chrome for auditor pages.
 */
import React from 'react'
import { Link } from 'react-router-dom'

export default function AppHeader() {
  return (
    <header className="app-header">
      <div>
        <Link to="/" className="brand">Anomaly Detection System</Link>
        <p className="brand-sub">Group G30 · DYPCET Kolhapur · review leads, not verdicts</p>
      </div>
      <nav>
        <Link to="/">New upload</Link>
      </nav>
    </header>
  )
}
