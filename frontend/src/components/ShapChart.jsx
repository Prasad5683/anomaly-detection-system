/**
 * ShapChart — horizontal bar chart of SHAP-style feature contributions.
 * Positive bars = feature pushed toward anomaly.
 * Negative bars = feature pulled toward normal.
 * Requirement FR-DASH-03.
 */
import React from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip, ReferenceLine, ResponsiveContainer, Cell } from 'recharts'
import Tooltip from './Tooltip.jsx'

export default function ShapChart({ shapValues }) {
  if (!shapValues || Object.keys(shapValues).length === 0) return null

  const data = Object.entries(shapValues)
    .map(([name, value]) => ({ name, value: parseFloat(value.toFixed(4)) }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 10)

  return (
    <div style={{ marginBottom: 20 }}>
      <h4 style={{ fontSize: 13, fontWeight: 600, marginBottom: 6, color: '#333' }}>
        <Tooltip term="SHAP value">SHAP Feature Contributions</Tooltip>
        <span style={{ fontSize: 11, fontWeight: 400, color: '#888', marginLeft: 6 }}>
          (positive = toward anomaly)
        </span>
      </h4>
      <ResponsiveContainer width="100%" height={Math.max(160, data.length * 28)}>
        <BarChart data={data} layout="vertical" margin={{ left: 10, right: 20, top: 4, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 10 }} />
          <YAxis type="category" dataKey="name" width={140} tick={{ fontSize: 10 }} />
          <RTooltip
            formatter={(v) => [v.toFixed(4), 'SHAP contribution']}
            labelStyle={{ fontSize: 11 }}
            contentStyle={{ fontSize: 11 }}
          />
          <ReferenceLine x={0} stroke="#666" />
          <Bar dataKey="value" radius={2}>
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.value >= 0 ? '#e53935' : '#1565c0'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
