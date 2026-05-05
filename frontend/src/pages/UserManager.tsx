// UserManager.tsx — Feature 4: User & PIN management panel
// Embedded into Notifications/Settings page — no new nav item needed
import React, { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { authApi } from '../lib/api'
import { UserPlus, RefreshCw, UserX, Copy, Check } from 'lucide-react'

interface User { id: number; username: string; created_at: string; last_login?: string; is_active: number }

function CopyablePin({ pin }: { pin: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '10px 14px', background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: 8, marginTop: 10 }}>
      <span style={{ fontFamily: 'monospace', fontSize: 20, letterSpacing: '0.25em', fontWeight: 700, color: '#15803d' }}>{pin}</span>
      <button
        onClick={() => { navigator.clipboard?.writeText(pin); setCopied(true); setTimeout(() => setCopied(false), 2000) }}
        style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#16a34a' }}
      >
        {copied ? <Check size={14} /> : <Copy size={14} />}
      </button>
      <span style={{ fontSize: 11, color: '#16a34a' }}>Save this PIN — it will not be shown again</span>
    </div>
  )
}

export default function UserManager() {
  const qc = useQueryClient()
  const [newUsername, setNewUsername] = useState('')
  const [createdPin, setCreatedPin] = useState<string | null>(null)
  const [msg, setMsg] = useState('')

  const { data } = useQuery({ queryKey: ['users'], queryFn: () => authApi.listUsers(), refetchInterval: 30_000 })
  const users: User[] = data?.data?.users ?? []

  const createMut = useMutation({
    mutationFn: () => authApi.createUser(newUsername.trim()),
    onSuccess: (resp) => {
      setCreatedPin(resp.data.pin)
      setNewUsername('')
      setMsg('')
      qc.invalidateQueries({ queryKey: ['users'] })
    },
    onError: (e: Error) => setMsg('Error: ' + e.message),
  })

  const resetMut = useMutation({
    mutationFn: (username: string) => authApi.resetPin(username),
    onSuccess: (resp) => { setCreatedPin(resp.data.new_pin); qc.invalidateQueries({ queryKey: ['users'] }) },
    onError: (e: Error) => setMsg('Reset failed: ' + e.message),
  })

  const deactivateMut = useMutation({
    mutationFn: (username: string) => authApi.deactivate(username),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['users'] }),
  })

  return (
    <div>
      {/* Create user */}
      <div className="card" style={{ padding: 18, marginBottom: 16 }}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12 }}>Create User</div>
        <div style={{ display: 'flex', gap: 8 }}>
          <input
            value={newUsername}
            onChange={(e) => setNewUsername(e.target.value)}
            placeholder="Username (min 2 chars)"
            style={{ flex: 1, padding: '8px 10px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
            onKeyDown={(e) => e.key === 'Enter' && newUsername.trim() && createMut.mutate()}
          />
          <button
            onClick={() => createMut.mutate()}
            disabled={!newUsername.trim() || createMut.isPending}
            className="btn-primary"
            style={{ display: 'flex', alignItems: 'center', gap: 5 }}
          >
            <UserPlus size={13} /> Create
          </button>
        </div>
        {msg && <div style={{ fontSize: 12, color: 'var(--col-critical)', marginTop: 8 }}>{msg}</div>}
        {createdPin && <CopyablePin pin={createdPin} />}
        <div style={{ fontSize: 11, color: 'var(--col-text-muted)', marginTop: 8 }}>
          A cryptographically secure 6-digit PIN is generated automatically and returned once.
        </div>
      </div>

      {/* User list */}
      <div className="card" style={{ overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 14 }}>
          Users ({users.length})
        </div>
        {users.length === 0 ? (
          <div style={{ padding: 32, textAlign: 'center', color: 'var(--col-text-muted)', fontSize: 13 }}>No users yet</div>
        ) : users.map((u) => (
          <div key={u.id} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13 }}>
            <div style={{ width: 32, height: 32, borderRadius: '50%', background: u.is_active ? '#e0f2fe' : '#f1f5f9', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700, fontSize: 13, color: u.is_active ? '#0284c7' : '#94a3b8', flexShrink: 0 }}>
              {u.username[0].toUpperCase()}
            </div>
            <div style={{ flex: 1 }}>
              <div style={{ fontWeight: 600 }}>{u.username}</div>
              <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>
                Created {new Date(u.created_at).toLocaleDateString()}
                {u.last_login ? ` · Last login: ${new Date(u.last_login).toLocaleString()}` : ' · Never logged in'}
              </div>
            </div>
            <span style={{ fontSize: 11, fontWeight: 600, color: u.is_active ? '#16a34a' : '#94a3b8' }}>
              {u.is_active ? 'Active' : 'Disabled'}
            </span>
            <button
              onClick={() => { setCreatedPin(null); resetMut.mutate(u.username) }}
              title="Reset PIN"
              style={{ background: 'none', border: '1px solid var(--col-border)', borderRadius: 6, cursor: 'pointer', padding: '5px 8px', display: 'flex', alignItems: 'center', gap: 4, fontSize: 12 }}
            >
              <RefreshCw size={12} /> Reset PIN
            </button>
            {u.is_active && (
              <button
                onClick={() => { if (confirm(`Deactivate user "${u.username}"?`)) deactivateMut.mutate(u.username) }}
                title="Deactivate"
                style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--col-critical)', padding: 4 }}
              >
                <UserX size={15} />
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
