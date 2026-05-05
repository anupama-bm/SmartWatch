// StatsPage.tsx
import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { systemApi } from '../lib/api'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import { Activity, AlertTriangle, Camera, Wifi } from 'lucide-react'

export default function StatsPage() {
  const { data, dataUpdatedAt } = useQuery({
    queryKey: ['stats'],
    queryFn: () => systemApi.stats(),
    refetchInterval: 3_000,
  })

  const stats = data?.data ?? {}
  const cameras: Record<string, { fps: number; drop_rate: number; uptime_secs: number; is_connected: boolean; frames_captured: number; frames_dropped: number; high_drop_warning: boolean }> = stats.cameras ?? {}
  const events = stats.events ?? {}
  const ws = stats.websocket ?? {}

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <h1 style={{ fontSize: 22 }}>System Stats</h1>
        <div style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>
          Live · Updated {dataUpdatedAt ? new Date(dataUpdatedAt).toLocaleTimeString() : '…'}
        </div>
      </div>

      {/* Event summary */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(160px, 1fr))', gap: 12, marginBottom: 20 }}>
        {[
          { label: 'Total Events', val: events.total_events ?? 0, icon: Activity, color: '#3b5bdb' },
          { label: 'Critical Events', val: events.critical_events ?? 0, icon: AlertTriangle, color: '#e03131' },
          { label: 'Today', val: events.today_events ?? 0, icon: Activity, color: '#0891b2' },
          { label: 'WS Connections', val: ws.event_connections ?? 0, icon: Wifi, color: '#7c3aed' },
        ].map(({ label, val, icon: Icon, color }) => (
          <div key={label} className="card" style={{ padding: '14px 16px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <Icon size={14} color={color} />
              <span style={{ fontSize: 11, color: 'var(--col-text-muted)', fontWeight: 500 }}>{label}</span>
            </div>
            <div style={{ fontSize: 22, fontWeight: 700, fontFamily: 'Space Grotesk' }}>{val.toLocaleString()}</div>
          </div>
        ))}
      </div>

      {/* Camera stats */}
      <h2 style={{ fontSize: 16, marginBottom: 12 }}>Camera Performance</h2>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 12, marginBottom: 20 }}>
        {Object.entries(cameras).map(([camId, s]) => (
          <div key={camId} className="card" style={{ padding: 16, borderLeft: `3px solid ${s.is_connected ? '#22c55e' : '#ef4444'}` }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <div style={{ fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 6 }}>
                <Camera size={14} />{camId}
              </div>
              <span style={{
                fontSize: 11, fontWeight: 700, borderRadius: 4, padding: '2px 7px',
                background: s.is_connected ? '#dcfce7' : '#fee2e2',
                color: s.is_connected ? '#16a34a' : '#dc2626',
              }}>
                {s.is_connected ? 'Online' : 'Offline'}
              </span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 13 }}>
              <div>
                <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>FPS</div>
                <div style={{ fontWeight: 700, fontFamily: 'Space Grotesk' }}>{s.fps}</div>
              </div>
              <div>
                <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>Drop Rate</div>
                <div style={{ fontWeight: 700, fontFamily: 'Space Grotesk', color: s.high_drop_warning ? '#e03131' : 'inherit' }}>
                  {(s.drop_rate * 100).toFixed(1)}%
                  {s.high_drop_warning && ' ⚠️'}
                </div>
              </div>
              <div>
                <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>Captured</div>
                <div style={{ fontWeight: 700, fontFamily: 'Space Grotesk' }}>{s.frames_captured.toLocaleString()}</div>
              </div>
              <div>
                <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>Uptime</div>
                <div style={{ fontWeight: 700, fontFamily: 'Space Grotesk' }}>{Math.round(s.uptime_secs)}s</div>
              </div>
            </div>
            {s.high_drop_warning && (
              <div style={{ marginTop: 8, padding: '6px 8px', background: '#fff5f5', borderRadius: 6, fontSize: 11, color: '#dc2626' }}>
                ⚠️ High drop rate (&gt;20%). Consider reducing resolution or adding GPU.
              </div>
            )}
          </div>
        ))}
      </div>

      {Object.keys(cameras).length === 0 && (
        <div className="card" style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>
          No camera statistics yet. Start the pipeline to see live stats.
        </div>
      )}
    </div>
  )
}
