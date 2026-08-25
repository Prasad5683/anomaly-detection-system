/**
 * DiffiChart — horizontal bar chart of DIFFI (tree-depth) feature importance.
 */
import React from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip, ResponsiveContainer } from 'recharts'
import Tooltip from './Tooltip.jsx'

export default function DiffiChart({ diffiScores }) {
  if (!diffiScores || Object.keys(diffiScores).length === 0) return null

  const data = Object.entries(diffiScores)
    .map(([name, value]) => ({ name, value: parseFloat(Number(value).toFixed(4)) }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 10)

  return (
    <div style={{ marginBottom: 20 }}>
      <h4 style={{ fontSize: 13, fontWeight: 600, marginBottom: 6, color: '#333' }}>
        <Tooltip term="DIFFI importance">DIFFI Feature Importance</Tooltip>
        <span style={{ fontSize: 11, fontWeight: 400, color: '#888', marginLeft: 6 }}>
          (higher = isolated this record earlier)
        </span>
      </h4>
      <ResponsiveContainer width="100%" height={Math.max(160, data.length * 28)}>
        <BarChart data={data} layout="vertical" margin={{ left: 10, right: 20, top: 4, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 10 }} />
          <YAxis type="category" dataKey="name" width={140} tick={{ fontSize: 10 }} />
          <RTooltip
            formatter={(v) => [v.toFixed(4), 'DIFFI importance']}
            labelStyle={{ fontSize: 11 }}
            contentStyle={{ fontSize: 11 }}
          />
          <Bar dataKey="value" fill="#6a1b9a" radius={2} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
