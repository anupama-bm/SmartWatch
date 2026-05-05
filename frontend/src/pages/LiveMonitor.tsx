// LiveMonitor.tsx — Auto-play cameras + real-time alerts
import React, { useMemo, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useAlertStore, useEventStore, useCameraStore } from '../store'
import CameraGrid from '../components/CameraGrid'
import { camerasApi, systemApi } from '../lib/api'
import { Activity, AlertTriangle, Camera, Shield } from 'lucide-react'
import type { SWEvent } from '../store'

function StatCard({ label, value, color, icon: Icon }: {
  label: string; value: number | string; color: string; icon: React.ElementType
}) {
  return (
    <div className="card" style={{ padding: '14px 18px', display: 'flex', alignItems: 'center', gap: 14, minWidth: 150 }}>
      <div style={{ width: 36, height: 36, borderRadius: 8, background: `${color}18`, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <Icon size={18} color={color} />
      </div>
      <div>
        <div style={{ fontSize: 22, fontWeight: 700, fontFamily: 'Space Grotesk', lineHeight: 1 }}>{value}</div>
        <div style={{ fontSize: 12, color: 'var(--col-text-muted)', marginTop: 2 }}>{label}</div>
      </div>
    </div>
  )
}

export default function LiveMonitor() {
  // Keep previous cameras so grid never flashes "0 cameras" during refetch
  const prevCamerasRef = useRef<any[]>([])

  const { data: camerasResp, isLoading: camsLoading } = useQuery({
    queryKey: ['managed-cameras'],
    queryFn: () => camerasApi.list(),
    refetchInterval: 30_000,
    staleTime: 20_000,   // don't re-fetch if data is fresh
  })

  const { data: statsResp } = useQuery({
    queryKey: ['stats'],
    queryFn: () => systemApi.stats(),
    refetchInterval: 5_000,
  })

  const alerts = useAlertStore((s) => s.alerts)
  const liveEvents = useEventStore((s) => s.liveEvents)
  const setCameras = useCameraStore((s) => s.setCameras)

  const cameras = useMemo(() => {
    const raw = camerasResp?.data?.cameras ?? []
    const adapted = raw
      .filter((c: { enabled: number | boolean }) => c.enabled)
      .map((c: { id: string; name: string; source_type: string; source_uri?: string; enabled: number | boolean }) => ({
        id: c.id, name: c.name, source: c.source_uri ?? c.id, enabled: Boolean(c.enabled),
      }))

    // Never go back to 0 — keep previous list while loading
    if (adapted.length > 0) {
      prevCamerasRef.current = adapted
      setCameras(adapted)
      return adapted
    }
    // Still loading — return cached list so grid doesn't disappear
    if (camsLoading && prevCamerasRef.current.length > 0) {
      return prevCamerasRef.current
    }
    return adapted
  }, [camerasResp, camsLoading, setCameras])

  const alertCameras = useMemo(() => {
    const active = alerts.filter((a) => !a.dismissed && a.severity === 'CRITICAL')
    return new Set(active.map((a) => a.cam_id))
  }, [alerts])

  const stats = statsResp?.data ?? {}
  const eventSummary = stats.events ?? {}
  const criticalCount = alerts.filter((a) => !a.dismissed && a.severity === 'CRITICAL').length

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 22, marginBottom: 2 }}>Live Monitor</h1>
          <div style={{ fontSize: 13, color: 'var(--col-text-muted)' }}>
            {cameras.length > 0
              ? `${cameras.length} camera${cameras.length !== 1 ? 's' : ''} · Auto-play · Real-time alerts`
              : 'No cameras — add them in Camera Manager'}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: '#dcfce7', borderRadius: 20, padding: '5px 12px' }}>
          <Activity size={13} color="#16a34a" />
          <span style={{ fontSize: 12, color: '#15803d', fontWeight: 600 }}>Live</span>
        </div>
      </div>

      <div style={{ display: 'flex', gap: 12, marginBottom: 20, flexWrap: 'wrap' }}>
        <StatCard label="Cameras Online" value={cameras.length} color="#16a34a" icon={Camera} />
        <StatCard label="Critical Alerts" value={criticalCount} color="#e03131" icon={AlertTriangle} />
        <StatCard label="Events Today" value={eventSummary.today_events ?? 0} color="#3b5bdb" icon={Activity} />
        <StatCard label="Total Events" value={eventSummary.total_events ?? 0} color="#7c3aed" icon={Shield} />
      </div>

      {cameras.length === 0 ? (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: 300, color: 'var(--col-text-muted)', fontSize: 15, border: '2px dashed var(--col-border)', borderRadius: 12, flexDirection: 'column', gap: 8 }}>
          <Camera size={32} color="var(--col-border)" />
          <div>No cameras configured</div>
          <div style={{ fontSize: 13 }}>Go to <strong>Camera Manager</strong> to add cameras and upload footage</div>
        </div>
      ) : (
        <CameraGrid cameras={cameras} alertCameras={alertCameras} />
      )}

      {liveEvents.length > 0 && (
        <div style={{ marginTop: 24 }}>
          <h3 style={{ fontSize: 15, marginBottom: 12 }}>Recent Events</h3>
          <div className="card" style={{ overflow: 'hidden' }}>
            {liveEvents.slice(0, 10).map((ev, i) => (
              <EventRow key={`${ev.cam_id}-${ev.timestamp}-${i}`} event={ev} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function EventRow({ event }: { event: SWEvent }) {
  const badgeClass = `badge-${event.severity.toLowerCase()}`
  const time = new Date(event.timestamp).toLocaleTimeString()
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '10px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13 }}>
      <span className={badgeClass} style={{ borderRadius: 4, padding: '2px 8px', fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap' }}>{event.severity}</span>
      <span style={{ fontWeight: 500, flex: 1 }}>{event.event_type.replace(/_/g, ' ')}</span>
      <span style={{ color: 'var(--col-text-muted)' }}>{event.cam_id}</span>
      {event.zone_name && <span style={{ color: 'var(--col-text-muted)' }}>{event.zone_name}</span>}
      {event.entity_label && <span style={{ fontWeight: 500 }}>👤 {event.entity_label}</span>}
      <span style={{ color: 'var(--col-text-muted)', fontFamily: 'monospace', fontSize: 12 }}>{time}</span>
    </div>
  )
}