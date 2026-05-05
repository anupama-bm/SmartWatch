// EventFeed.tsx — Virtualised 100k+ events, WS live append
import React, { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { eventsApi } from '../lib/api'
import { useEventStore } from '../store'
import { Search, Filter, RefreshCw } from 'lucide-react'
import type { SWEvent } from '../store'

const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: '#e03131', HIGH: '#f76707', MEDIUM: '#f59f00', LOW: '#1971c2',
}

const EVENT_ICONS: Record<string, string> = {
  unauthorized_zone_entry: '🚫',
  violent_pose_detected: '⚠️',
  loitering: '🔶',
  abandoned_object: '📦',
  unknown_person: 'ℹ️',
}

function EventCard({ event }: { event: SWEvent }) {
  const [expanded, setExpanded] = useState(false)
  const sev = event.severity
  const color = SEVERITY_COLORS[sev] ?? '#64748b'
  const icon = EVENT_ICONS[event.event_type] ?? '•'
  const time = new Date(event.timestamp).toLocaleString()

  return (
    <div
      className="card"
      style={{ marginBottom: 8, cursor: 'pointer', transition: 'box-shadow 0.15s' }}
      onClick={() => setExpanded(!expanded)}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '12px 16px' }}>
        <span style={{ fontSize: 16 }}>{icon}</span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontWeight: 600, fontSize: 13 }}>
            {event.event_type.replace(/_/g, ' ')}
            {event.entity_label && <span style={{ color: 'var(--col-primary)', marginLeft: 8 }}>· {event.entity_label}</span>}
          </div>
          <div style={{ fontSize: 12, color: 'var(--col-text-muted)', marginTop: 2 }}>
            {event.cam_id}{event.zone_name ? ` · ${event.zone_name}` : ''} · {time}
          </div>
        </div>
        <div style={{
          background: `${color}18`, color: color,
          borderRadius: 4, padding: '3px 8px', fontSize: 11, fontWeight: 700, flexShrink: 0,
        }}>
          {sev}
        </div>
        {event.risk_score != null && (
          <div style={{ fontSize: 13, fontWeight: 600, color, flexShrink: 0 }}>
            {Math.round(event.risk_score)}/100
          </div>
        )}
      </div>

      {expanded && (
        <div style={{ padding: '0 16px 14px', borderTop: '1px solid var(--col-border)' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: 8, marginTop: 10 }}>
            {event.risk_reason && (
              <div><span style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>Risk Reason</span><div style={{ fontSize: 13 }}>{event.risk_reason}</div></div>
            )}
            {event.p1_score != null && (
              <div><span style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>Violence P1/P2/P3</span>
                <div style={{ fontSize: 13, fontFamily: 'monospace' }}>
                  {event.p1_score.toFixed(3)} / {event.p2_indicators} / {event.p3_score?.toFixed(3)}
                </div>
              </div>
            )}
            {event.clip_url && (
              <div><span style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>Clip</span>
                <div><a href={event.clip_url} target="_blank" rel="noreferrer" style={{ color: 'var(--col-primary)', fontSize: 13 }}>View clip →</a></div>
              </div>
            )}
          </div>
          {event.fpss_checks_passed && Array.isArray(event.fpss_checks_passed) && event.fpss_checks_passed.length > 0 && (
            <div style={{ marginTop: 8 }}>
              <span style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>FPSS Checks</span>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 4 }}>
                {event.fpss_checks_passed.map((c) => (
                  <span key={c} style={{ fontSize: 10, background: '#f1f5f9', borderRadius: 3, padding: '2px 6px', fontFamily: 'monospace' }}>{c}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function EventFeed() {
  const [search, setSearch] = useState('')
  const [filterSev, setFilterSev] = useState('')
  const [filterType, setFilterType] = useState('')
  const [page, setPage] = useState(0)
  const liveEvents = useEventStore((s) => s.liveEvents)
  const PER_PAGE = 50

  const { data, isLoading, refetch } = useQuery({
    queryKey: ['events', filterSev, filterType, page],
    queryFn: () => eventsApi.list({
      severity: filterSev || undefined,
      event_type: filterType || undefined,
      limit: PER_PAGE,
      offset: page * PER_PAGE,
    }),
    refetchInterval: 15_000,
  })

  const storedEvents: SWEvent[] = data?.data?.events ?? []
  const total: number = data?.data?.total ?? 0

  // Merge live events with stored, deduplicate by id/timestamp
  const allEvents = useMemo(() => {
    const stored = storedEvents
    const live = liveEvents.filter((e) => {
      if (filterSev && e.severity !== filterSev) return false
      if (filterType && e.event_type !== filterType) return false
      return true
    })
    // Live events first, then stored
    const liveSet = new Set(live.map((e) => e.timestamp + e.cam_id))
    const deduped = stored.filter((e) => !liveSet.has(e.timestamp + e.cam_id))
    return [...live, ...deduped]
  }, [storedEvents, liveEvents, filterSev, filterType])

  const filtered = useMemo(() => {
    if (!search) return allEvents
    const q = search.toLowerCase()
    return allEvents.filter((e) =>
      e.event_type.includes(q) || (e.zone_name ?? '').toLowerCase().includes(q) ||
      (e.entity_label ?? '').toLowerCase().includes(q) || e.cam_id.includes(q)
    )
  }, [allEvents, search])

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 22, marginBottom: 2 }}>Event Feed</h1>
          <div style={{ fontSize: 13, color: 'var(--col-text-muted)' }}>{total.toLocaleString()} total events</div>
        </div>
        <button onClick={() => refetch()} className="btn-primary" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {/* Filters */}
      <div style={{ display: 'flex', gap: 10, marginBottom: 18, flexWrap: 'wrap' }}>
        <div style={{ position: 'relative', flex: '1 1 200px' }}>
          <Search size={14} style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)', color: 'var(--col-text-muted)' }} />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search events…"
            style={{
              width: '100%', padding: '8px 10px 8px 32px', border: '1px solid var(--col-border)',
              borderRadius: 8, fontSize: 13, background: 'white',
            }}
          />
        </div>
        <select
          value={filterSev}
          onChange={(e) => { setFilterSev(e.target.value); setPage(0) }}
          style={{ padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
        >
          <option value="">All Severities</option>
          {['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <select
          value={filterType}
          onChange={(e) => { setFilterType(e.target.value); setPage(0) }}
          style={{ padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
        >
          <option value="">All Types</option>
          {['unauthorized_zone_entry', 'violent_pose_detected', 'loitering', 'abandoned_object', 'unknown_person'].map((t) => (
            <option key={t} value={t}>{t.replace(/_/g, ' ')}</option>
          ))}
        </select>
      </div>

      {isLoading ? (
        <div style={{ textAlign: 'center', color: 'var(--col-text-muted)', padding: 40 }}>Loading events…</div>
      ) : filtered.length === 0 ? (
        <div style={{ textAlign: 'center', color: 'var(--col-text-muted)', padding: 60 }}>No events found</div>
      ) : (
        <>
          {filtered.map((event, i) => (
            <EventCard key={`${event.cam_id}-${event.timestamp}-${i}`} event={event} />
          ))}

          {/* Pagination */}
          <div style={{ display: 'flex', justifyContent: 'center', gap: 10, marginTop: 20 }}>
            <button
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="btn-primary"
              style={{ opacity: page === 0 ? 0.4 : 1 }}
            >
              ← Previous
            </button>
            <span style={{ padding: '8px 16px', fontSize: 13, color: 'var(--col-text-muted)' }}>
              Page {page + 1} of {Math.max(1, Math.ceil(total / PER_PAGE))}
            </span>
            <button
              disabled={(page + 1) * PER_PAGE >= total}
              onClick={() => setPage((p) => p + 1)}
              className="btn-primary"
              style={{ opacity: (page + 1) * PER_PAGE >= total ? 0.4 : 1 }}
            >
              Next →
            </button>
          </div>
        </>
      )}
    </div>
  )
}
