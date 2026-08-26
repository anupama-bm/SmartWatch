// LiveMonitor.tsx — Auto-play cameras + real-time alerts
import React, { useMemo, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useAlertStore, useEventStore, useCameraStore } from '../store'
import CameraGrid from '../components/CameraGrid'
import { camerasApi, systemApi, eventsApi } from '../lib/api'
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
  const prevCamerasRef = useRef<any[]>([])

  const { data: camerasResp, isLoading: camsLoading } = useQuery({
    queryKey: ['managed-cameras'],
    queryFn: () => camerasApi.list(),
    refetchInterval: 30_000,
    staleTime: 20_000,
  })

  const { data: statsResp } = useQuery({
    queryKey: ['stats'],
    queryFn: () => systemApi.stats(),
    refetchInterval: 5_000,
  })

  // Fetch the 10 most recent events from the API so Recent Events is never
  // empty just because the WS store hasn't received anything yet this session.
  const { data: recentResp } = useQuery({
    queryKey: ['recent-events'],
    queryFn: () => eventsApi.list({ limit: 10, offset: 0 }),
    refetchInterval: 10_000,
  })
  const apiRecentEvents: SWEvent[] = recentResp?.data?.events ?? []

  const alerts = useAlertStore((s) => s.alerts)
  // liveEvents subscription: re-renders whenever WS pushes a new event
  const liveEvents = useEventStore((s) => s.liveEvents)
  const setCameras = useCameraStore((s) => s.setCameras)

  const cameras = useMemo(() => {
    const raw = camerasResp?.data?.cameras ?? []
    const adapted = raw
      .filter((c: { enabled: number | boolean }) => c.enabled)
      .map((c: { id: string; name: string; source_type: string; source_uri?: string; enabled: number | boolean }) => ({
        id: c.id, name: c.name, source: c.source_uri ?? c.id, enabled: Boolean(c.enabled),
      }))

    if (adapted.length > 0) {
      prevCamerasRef.current = adapted
      setCameras(adapted)
      return adapted
    }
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

  // Count live WS events that belong to today, so the stat card stays in
  // sync with what's actually shown below without waiting for the next poll.
  const todayStart = useMemo(() => {
    const d = new Date()
    d.setHours(0, 0, 0, 0)
    return d.getTime()
  }, [])

  const liveToday = useMemo(
    () => liveEvents.filter((e) => new Date(e.timestamp).getTime() >= todayStart),
    [liveEvents, todayStart]
  )

  // Base count from API + any live arrivals not yet reflected in the poll.
  // The API count already includes events that were live when the last poll
  // ran, so we only add the delta (live events newer than the last fetch).
  const apiTodayCount: number = eventSummary.today_events ?? 0
  // liveToday may include events already counted by the API (which polls every
  // 5s). Use whichever is larger — if the WS is ahead of the poll, liveToday
  // wins; once the poll catches up it takes over and liveToday becomes a no-op.
  const eventsToday = Math.max(apiTodayCount, liveToday.length)

  // Merge: live WS events first (newest arrivals), then API-fetched events
  // for anything that arrived before this session or before WS connected.
  // Deduplicate by cam_id + timestamp so nothing appears twice.
  const recentEvents = useMemo(() => {
    const liveSlice = liveEvents.slice(0, 10)
    const liveKeys = new Set(liveSlice.map((e) => e.timestamp + e.cam_id))
    const apiFill = apiRecentEvents.filter((e) => !liveKeys.has(e.timestamp + e.cam_id))
    return [...liveSlice, ...apiFill].slice(0, 10)
  }, [liveEvents, apiRecentEvents])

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
        <StatCard label="Events Today" value={eventsToday} color="#3b5bdb" icon={Activity} />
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

      {/* Recent events — always rendered, not gated on liveEvents.length.
          The list stays visible (empty state) so it doesn't jump in/out of
          the layout as events arrive. */}
      <div style={{ marginTop: 24 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
          <h3 style={{ fontSize: 15, margin: 0 }}>Recent Events</h3>
          <span style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>
            {eventsToday} today{liveEvents.length > 0 ? ` · ${Math.min(liveEvents.length, 10)} shown` : ''}
          </span>
        </div>
        <div className="card" style={{ overflow: 'hidden' }}>
          {recentEvents.length === 0 ? (
            <div style={{ padding: '20px 16px', fontSize: 13, color: 'var(--col-text-muted)', textAlign: 'center' }}>
              No events yet — monitoring in progress
            </div>
          ) : (
            recentEvents.map((ev, i) => (
              <EventRow key={`${ev.cam_id}-${ev.timestamp}-${i}`} event={ev} />
            ))
          )}
        </div>
      </div>
    </div>
  )
}

const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: '#e03131', HIGH: '#f76707', MEDIUM: '#f59f00', LOW: '#1971c2',
}

function EventRow({ event }: { event: SWEvent }) {
  const color = SEVERITY_COLORS[event.severity] ?? '#64748b'
  const time = new Date(event.timestamp).toLocaleTimeString()
  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 12,
      padding: '10px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13,
    }}>
      <span style={{
        background: `${color}18`, color, borderRadius: 4,
        padding: '2px 8px', fontSize: 11, fontWeight: 700, whiteSpace: 'nowrap', flexShrink: 0,
      }}>
        {event.severity}
      </span>
      <span style={{ fontWeight: 500, flex: 1 }}>{event.event_type.replace(/_/g, ' ')}</span>
      <span style={{ color: 'var(--col-text-muted)' }}>{event.cam_id}</span>
      {event.zone_name && <span style={{ color: 'var(--col-text-muted)' }}>{event.zone_name}</span>}
      {event.entity_label && <span style={{ fontWeight: 500 }}>{event.entity_label}</span>}
      <span style={{ color: 'var(--col-text-muted)', fontFamily: 'monospace', fontSize: 12, flexShrink: 0 }}>{time}</span>
    </div>
  )
}