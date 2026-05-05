// Notifications.tsx — Notification Settings + User Manager (Feature 4 embedded)
// Layout: existing notification content unchanged; UserManager appended below
import React from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { notificationsApi } from '../lib/api'
import { Send, RefreshCw } from 'lucide-react'
import UserManager from './UserManager'

export default function Notifications() {
  const { data: queueData, refetch } = useQuery({ queryKey: ['notif-queue'], queryFn: () => notificationsApi.queue(), refetchInterval: 10_000 })
  const { data: logData } = useQuery({ queryKey: ['notif-log'], queryFn: () => notificationsApi.log(50), refetchInterval: 30_000 })
  const testMut = useMutation({ mutationFn: () => notificationsApi.test(), onSuccess: () => refetch() })

  const queue = queueData?.data?.queue ?? []
  const logs: Array<{ id: number; channel: string; status: string; delivered_at?: string; retry_count?: number }> = logData?.data?.logs ?? []

  return (
    <div>
      {/* ── Existing notification settings — UNCHANGED ─────────────── */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <h1 style={{ fontSize: 22 }}>Notification Settings</h1>
        <div style={{ display: 'flex', gap: 10 }}>
          <button onClick={() => refetch()} style={{ padding: '8px 14px', border: '1px solid var(--col-border)', borderRadius: 8, background: 'white', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
            <RefreshCw size={13} /> Refresh
          </button>
          <button onClick={() => testMut.mutate()} className="btn-primary" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Send size={14} /> Send Test Alert
          </button>
        </div>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginBottom: 20 }}>
        <div className="card" style={{ padding: 16 }}>
          <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 10 }}>Retry Queue ({queue.length})</div>
          {queue.length === 0 ? (
            <div style={{ color: 'var(--col-text-muted)', fontSize: 13 }}>No pending notifications</div>
          ) : queue.map((n: { channel: string; event_type?: string; retries: number; last_error?: string }, i: number) => (
            <div key={i} style={{ padding: '8px 0', borderBottom: '1px solid var(--col-border)', fontSize: 12 }}>
              <span style={{ fontWeight: 600 }}>{n.channel}</span> · {n.event_type} · {n.retries} retries
              {n.last_error && <div style={{ color: 'var(--col-critical)', marginTop: 2 }}>{n.last_error}</div>}
            </div>
          ))}
        </div>
        <div className="card" style={{ padding: 16 }}>
          <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 10 }}>Configuration</div>
          <p style={{ fontSize: 12, color: 'var(--col-text-muted)', lineHeight: 1.6 }}>
            Configure Telegram bot token, chat ID, and email settings in <code>.env</code> or <code>config.yaml</code>.<br />
            Only CRITICAL events trigger notifications by default.
          </p>
        </div>
      </div>
      <div className="card" style={{ overflow: 'hidden', marginBottom: 28 }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 13 }}>Delivery Log</div>
        {logs.length === 0 ? (
          <div style={{ padding: 30, textAlign: 'center', color: 'var(--col-text-muted)', fontSize: 13 }}>No notification history</div>
        ) : logs.map((log) => (
          <div key={log.id} style={{ display: 'flex', gap: 12, padding: '9px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 12, alignItems: 'center' }}>
            <span style={{ background: log.status === 'delivered' ? '#dcfce7' : '#fee2e2', color: log.status === 'delivered' ? '#16a34a' : '#dc2626', borderRadius: 4, padding: '2px 7px', fontWeight: 600 }}>{log.status}</span>
            <span>{log.channel}</span>
            <span style={{ color: 'var(--col-text-muted)' }}>{log.delivered_at ? new Date(log.delivered_at).toLocaleString() : '—'}</span>
            {(log.retry_count ?? 0) > 0 && <span style={{ color: 'var(--col-text-muted)' }}>{log.retry_count} retries</span>}
          </div>
        ))}
      </div>

      {/* ── Feature 4: User Manager panel (appended, invisible to nav) ── */}
      <div style={{ borderTop: '2px solid var(--col-border)', paddingTop: 24 }}>
        <h2 style={{ fontSize: 18, marginBottom: 4 }}>User Management</h2>
        <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 16 }}>
          Create operators with auto-generated 6-digit PINs · bcrypt-hashed · rate-limited login
        </p>
        <UserManager />
      </div>
    </div>
  )
}
