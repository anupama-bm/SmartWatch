// Allowlist.tsx — Identity registry with Face ID enrollment
import React, { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { allowlistApi, enrollApi } from '../lib/api'
import FaceEnrollModal from '../components/FaceEnrollModal'
import { UserPlus, Car, Trash2, Shield } from 'lucide-react'

const ROLE_COLORS: Record<string, string> = {
  owner: '#7c3aed', resident: '#2563eb', employee: '#0891b2', visitor: '#64748b',
}

export default function Allowlist() {
  const qc = useQueryClient()
  const [showEnroll, setShowEnroll] = useState(false)
  const [enrollSessionId, setEnrollSessionId] = useState<string | null>(null)
  const [enrollLabel, setEnrollLabel] = useState('')
  const [enrollRole, setEnrollRole] = useState('visitor')
  const [showFinalize, setShowFinalize] = useState(false)
  const [vehiclePlate, setVehiclePlate] = useState('')
  const [vehicleLabel, setVehicleLabel] = useState('')

  const { data, isLoading } = useQuery({
    queryKey: ['allowlist'],
    queryFn: () => allowlistApi.list(),
    refetchInterval: 30_000,
  })

  const deleteMut = useMutation({
    mutationFn: (id: number) => allowlistApi.delete(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['allowlist'] }),
  })

  const finalizeMut = useMutation({
    mutationFn: () => enrollApi.finalize(enrollSessionId!, enrollLabel, enrollRole),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['allowlist'] })
      setShowFinalize(false)
      setEnrollSessionId(null)
      setEnrollLabel('')
    },
  })

  const enrollVehicleMut = useMutation({
    mutationFn: () => allowlistApi.enrollVehicle(vehiclePlate, vehicleLabel, 'visitor'),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['allowlist'] })
      setVehiclePlate('')
      setVehicleLabel('')
    },
  })

  const entries = data?.data?.entries ?? []
  const faces = entries.filter((e: { entity_type: string }) => e.entity_type === 'face')
  const vehicles = entries.filter((e: { entity_type: string }) => e.entity_type === 'vehicle')

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 22, marginBottom: 2 }}>Allowlist Manager</h1>
          <div style={{ fontSize: 13, color: 'var(--col-text-muted)' }}>
            {faces.length} identities · {vehicles.length} vehicles · Privacy-preserving (AES-256)
          </div>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button
            onClick={() => setShowEnroll(true)}
            className="btn-primary"
            style={{ display: 'flex', alignItems: 'center', gap: 6 }}
          >
            <UserPlus size={14} /> Enroll Face
          </button>
        </div>
      </div>

      {/* Face ID Enrollment Modal */}
      {showEnroll && (
        <FaceEnrollModal
          onClose={() => setShowEnroll(false)}
          onComplete={(sid) => {
            setEnrollSessionId(sid)
            setShowEnroll(false)
            setShowFinalize(true)
          }}
        />
      )}

      {/* Finalize enrollment */}
      {showFinalize && (
        <div style={{
          position: 'fixed', inset: 0, zIndex: 1000,
          background: 'rgba(15,23,42,0.7)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <div className="card" style={{ width: 340, padding: 24 }}>
            <h3 style={{ marginBottom: 16 }}>Complete Enrollment</h3>
            <div style={{ marginBottom: 12 }}>
              <label style={{ fontSize: 13, color: 'var(--col-text-muted)', display: 'block', marginBottom: 4 }}>Name / Label</label>
              <input
                value={enrollLabel}
                onChange={(e) => setEnrollLabel(e.target.value)}
                placeholder="e.g. John Smith"
                style={{ width: '100%', padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 14 }}
              />
            </div>
            <div style={{ marginBottom: 20 }}>
              <label style={{ fontSize: 13, color: 'var(--col-text-muted)', display: 'block', marginBottom: 4 }}>Role</label>
              <select
                value={enrollRole}
                onChange={(e) => setEnrollRole(e.target.value)}
                style={{ width: '100%', padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 14 }}
              >
                {['owner', 'resident', 'employee', 'visitor'].map((r) => (
                  <option key={r} value={r}>{r.charAt(0).toUpperCase() + r.slice(1)}</option>
                ))}
              </select>
            </div>
            <div style={{ display: 'flex', gap: 10 }}>
              <button
                onClick={() => finalizeMut.mutate()}
                className="btn-primary"
                disabled={!enrollLabel || finalizeMut.isPending}
                style={{ flex: 1 }}
              >
                {finalizeMut.isPending ? 'Saving…' : 'Complete Enrollment'}
              </button>
              <button
                onClick={() => { setShowFinalize(false); setEnrollSessionId(null) }}
                style={{ padding: '8px 16px', border: '1px solid var(--col-border)', borderRadius: 8, cursor: 'pointer' }}
              >
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Vehicle enrollment */}
      <div className="card" style={{ padding: 16, marginBottom: 20 }}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12, display: 'flex', alignItems: 'center', gap: 8 }}>
          <Car size={15} /> Enroll Vehicle
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <input
            value={vehiclePlate}
            onChange={(e) => setVehiclePlate(e.target.value.toUpperCase())}
            placeholder="Plate number (e.g. KA01AB1234)"
            style={{ flex: 1, padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
          />
          <input
            value={vehicleLabel}
            onChange={(e) => setVehicleLabel(e.target.value)}
            placeholder="Owner name"
            style={{ flex: 1, padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
          />
          <button
            onClick={() => enrollVehicleMut.mutate()}
            className="btn-primary"
            disabled={!vehiclePlate || !vehicleLabel || enrollVehicleMut.isPending}
          >
            {enrollVehicleMut.isPending ? 'Saving…' : 'Enroll'}
          </button>
        </div>
      </div>

      {/* Entries table */}
      {isLoading ? (
        <div style={{ textAlign: 'center', padding: 40, color: 'var(--col-text-muted)' }}>Loading…</div>
      ) : entries.length === 0 ? (
        <div className="card" style={{ padding: 60, textAlign: 'center', color: 'var(--col-text-muted)' }}>
          <Shield size={40} color="var(--col-border)" style={{ marginBottom: 12 }} />
          <div>No identities enrolled yet.</div>
          <div style={{ fontSize: 13, marginTop: 4 }}>Use "Enroll Face" to add the first identity.</div>
        </div>
      ) : (
        <div className="card" style={{ overflow: 'hidden' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
            <thead>
              <tr style={{ background: 'var(--col-surface-2)', borderBottom: '1px solid var(--col-border)' }}>
                {['Type', 'Label', 'Role', 'Enrolled', 'Features', 'Actions'].map((h) => (
                  <th key={h} style={{ padding: '10px 14px', textAlign: 'left', fontWeight: 600, fontSize: 12, color: 'var(--col-text-muted)' }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {entries.map((entry: { id: number; entity_type: string; label?: string; role: string; enrolled_at: string; has_gait?: boolean; has_head_shape?: boolean; plate_number?: string }) => (
                <tr key={entry.id} style={{ borderBottom: '1px solid var(--col-border)' }}>
                  <td style={{ padding: '10px 14px' }}>
                    <span style={{ fontSize: 11, fontWeight: 600, textTransform: 'uppercase', color: 'var(--col-text-muted)' }}>
                      {entry.entity_type === 'face' ? '👤 Face' : '🚗 Vehicle'}
                    </span>
                  </td>
                  <td style={{ padding: '10px 14px', fontWeight: 500 }}>
                    {entry.label ?? entry.plate_number ?? '—'}
                  </td>
                  <td style={{ padding: '10px 14px' }}>
                    <span style={{
                      background: `${ROLE_COLORS[entry.role] ?? '#64748b'}18`,
                      color: ROLE_COLORS[entry.role] ?? '#64748b',
                      borderRadius: 4, padding: '2px 8px', fontSize: 11, fontWeight: 600,
                    }}>
                      {entry.role}
                    </span>
                  </td>
                  <td style={{ padding: '10px 14px', color: 'var(--col-text-muted)', fontFamily: 'monospace', fontSize: 12 }}>
                    {new Date(entry.enrolled_at).toLocaleDateString()}
                  </td>
                  <td style={{ padding: '10px 14px' }}>
                    <div style={{ display: 'flex', gap: 4 }}>
                      {entry.has_gait && <span style={{ fontSize: 10, background: '#dcfce7', color: '#16a34a', borderRadius: 3, padding: '2px 5px' }}>Gait</span>}
                      {entry.has_head_shape && <span style={{ fontSize: 10, background: '#e0f2fe', color: '#0284c7', borderRadius: 3, padding: '2px 5px' }}>HeadShape</span>}
                    </div>
                  </td>
                  <td style={{ padding: '10px 14px' }}>
                    <button
                      onClick={() => { if (confirm(`Delete ${entry.label}?`)) deleteMut.mutate(entry.id) }}
                      style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--col-critical)', padding: 4 }}
                      aria-label="Delete entry"
                    >
                      <Trash2 size={15} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
