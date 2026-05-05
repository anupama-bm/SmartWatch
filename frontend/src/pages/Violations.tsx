// Violations.tsx
import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { eventsApi } from '../lib/api'
import { Download } from 'lucide-react'

export default function Violations() {
  const [camId, setCamId] = useState('')
  const { data } = useQuery({
    queryKey: ['violations', camId],
    queryFn: () => eventsApi.violations({ cam_id: camId || undefined, limit: 200 }),
    refetchInterval: 15_000,
  })
  const violations = data?.data?.violations ?? []

  const exportCSV = () => {
    const headers = ['ID', 'Timestamp', 'Camera', 'Zone', 'Person', 'Risk Score']
    const rows = violations.map((v: { id?: number; timestamp: string; cam_id: string; zone_name?: string; entity_label?: string; risk_score?: number }) =>
      [v.id, v.timestamp, v.cam_id, v.zone_name, v.entity_label, v.risk_score?.toFixed(1)].join(',')
    )
    const csv = [headers.join(','), ...rows].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `violations_${Date.now()}.csv`
    a.click()
  }

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <h1 style={{ fontSize: 22 }}>Violation Log</h1>
        <button onClick={exportCSV} className="btn-primary" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Download size={14} /> Export CSV
        </button>
      </div>
      <div className="card" style={{ overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 13 }}>
          {violations.length} unauthorized zone entries
        </div>
        {violations.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>No violations recorded</div>
        ) : violations.map((v: { id?: number; timestamp: string; cam_id: string; zone_name?: string; entity_label?: string; risk_score?: number; clip_url?: string }, i: number) => (
          <div key={i} style={{ display: 'grid', gridTemplateColumns: '60px 1fr 1fr 1fr 80px 100px', gap: 8, padding: '10px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13, alignItems: 'center' }}>
            <span style={{ fontFamily: 'monospace', color: 'var(--col-text-muted)', fontSize: 11 }}>#{v.id}</span>
            <span style={{ fontFamily: 'monospace', fontSize: 12 }}>{new Date(v.timestamp).toLocaleString()}</span>
            <span>{v.cam_id}</span>
            <span style={{ fontWeight: 500 }}>{v.zone_name ?? '—'}</span>
            <span style={{ color: 'var(--col-critical)', fontWeight: 700 }}>{v.risk_score?.toFixed(0) ?? '—'}/100</span>
            <span>
              {v.clip_url ? (
                <a href={v.clip_url} target="_blank" rel="noreferrer" style={{ color: 'var(--col-primary)', fontSize: 12 }}>View clip</a>
              ) : <span style={{ color: 'var(--col-text-muted)', fontSize: 12 }}>No clip</span>}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}
