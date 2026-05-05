// Zones.tsx — Zone Access Manager
// Feature 5: Removed all static text ("Configured Zones (2)", "Define zones...")
// Dynamic count from API only
import React from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { zonesApi } from '../lib/api'
import { Trash2, GitBranch } from 'lucide-react'

interface Zone { name: string; cam_id: string; polygon: number[][]; type: string; violence_sensitivity: number; whitelist: string[] }

export default function Zones() {
  const qc = useQueryClient()

  const { data, isLoading } = useQuery({ queryKey: ['zones'], queryFn: () => zonesApi.list() })
  const zones: Zone[] = data?.data?.zones ?? []

  const deleteMut = useMutation({
    mutationFn: (name: string) => zonesApi.delete(name),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['zones'] }),
  })

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Zone Access Manager</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        {isLoading ? 'Loading zones…' : `${zones.length} zone${zones.length !== 1 ? 's' : ''} configured`}
      </p>

      <div className="card" style={{ overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 8 }}>
          <GitBranch size={15} />
          Zones ({zones.length})
        </div>
        {isLoading ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>Loading…</div>
        ) : zones.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>
            No zones configured. Use the REST API or config.yaml to add zones.
          </div>
        ) : zones.map((zone) => (
          <div key={zone.name} style={{ display: 'flex', alignItems: 'center', gap: 14, padding: '14px 16px', borderBottom: '1px solid var(--col-border)' }}>
            <div style={{
              width: 32, height: 32, borderRadius: 6,
              background: zone.type === 'restricted' ? '#fee2e2' : '#e0f2fe',
              display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 16, flexShrink: 0,
            }}>
              {zone.type === 'restricted' ? '🔒' : '📍'}
            </div>
            <div style={{ flex: 1 }}>
              <div style={{ fontWeight: 600, fontSize: 14 }}>{zone.name}</div>
              <div style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>
                {zone.cam_id} · {zone.type} · threshold: {zone.violence_sensitivity}
                {zone.whitelist.length > 0 ? ` · roles: ${zone.whitelist.join(', ')}` : ''}
              </div>
            </div>
            <span style={{ fontSize: 11, background: '#f1f5f9', borderRadius: 4, padding: '3px 8px', fontFamily: 'monospace' }}>
              {zone.polygon.length} pts
            </span>
            <button
              onClick={() => { if (confirm(`Delete zone "${zone.name}"?`)) deleteMut.mutate(zone.name) }}
              style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--col-critical)', padding: 4 }}
            >
              <Trash2 size={15} />
            </button>
          </div>
        ))}
      </div>

      <div className="card" style={{ padding: 16, marginTop: 16 }}>
        <div style={{ fontWeight: 600, fontSize: 13, color: 'var(--col-text-muted)' }}>
          💡 Use REST API <code style={{ fontFamily: 'monospace', background: '#f1f5f9', padding: '1px 5px', borderRadius: 3 }}>POST /api/zones</code> or config.yaml to add zones with polygon coordinates.
        </div>
      </div>
    </div>
  )
}
