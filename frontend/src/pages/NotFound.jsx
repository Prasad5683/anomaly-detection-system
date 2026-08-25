import React from 'react'
import { Link } from 'react-router-dom'
import AppHeader from '../components/AppHeader.jsx'

export default function NotFound() {
  return (
    <div className="page">
      <AppHeader />
      <main className="page-body">
        <h1>Page not found</h1>
        <Link to="/">Return to upload</Link>
      </main>
    </div>
  )
}
