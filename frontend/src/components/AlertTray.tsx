// AlertTray.tsx — Non-intrusive sliding alert tray for violence detections
import React, { useEffect, useRef, useState } from 'react'
import { useAlertStore, type Alert } from '../store'
import { X, Camera, Clock } from 'lucide-react'

const SEVERITY_CONFIG = {
  CRITICAL: { bg: '#fff5f5', border: '#fca5a5', accent: '#dc2626', badge: '#fef2f2', badgeText: '#dc2626' },
  HIGH:     { bg: '#fff7ed', border: '#fdba74', accent: '#c2410c', badge: '#fff7ed', badgeText: '#c2410c' },
  MEDIUM:   { bg: '#fefce8', border: '#fde047', accent: '#ca8a04', badge: '#fefce8', badgeText: '#ca8a04' },
  LOW:      { bg: '#eff6ff', border: '#bfdbfe', accent: '#1d4ed8', badge: '#eff6ff', badgeText: '#1d4ed8' },
}

const EVENT_LABELS: Record<string, string> = {
  violent_pose_detected:   'Violence detected',
  unauthorized_zone_entry: 'Unauthorized zone entry',
  loitering:               'Loitering',
  abandoned_object:        'Abandoned object',
  unknown_person:          'Unknown person',
}

// ── Toast ──────────────────────────────────────────────────────────────────
function Toast({ alert, onDone }: { alert: Alert; onDone: () => void }) {
  const [fading, setFading] = useState(false)

  useEffect(() => {
    const t1 = setTimeout(() => setFading(true), 4000)
    const t2 = setTimeout(onDone, 4400)
    return () => { clearTimeout(t1); clearTimeout(t2) }
  }, [onDone])

  return (
    <div style={{
      background: '#ef4444',
      color: 'white',
      borderRadius: 10,
      padding: '10px 16px',
      fontSize: 13,
      fontWeight: 500,
      boxShadow: '0 4px 12px rgba(239,68,68,0.3)',
      maxWidth: 260,
      opacity: fading ? 0 : 1,
      transform: fading ? 'translateY(8px)' : 'translateY(0)',
      transition: 'opacity 0.4s, transform 0.4s',
    }}>
      <div style={{ fontWeight: 600, marginBottom: 2 }}>
        ⚠ {EVENT_LABELS[alert.event_type] ?? alert.event_type}
      </div>
      <div style={{ fontSize: 11, opacity: 0.85 }}>
        {alert.cam_id}{alert.zone_name ? ` · ${alert.zone_name}` : ''} · {new Date(alert.timestamp).toLocaleTimeString()}
      </div>
    </div>
  )
}

// ── Alert card inside tray ─────────────────────────────────────────────────
function AlertCard({ alert, isNew }: { alert: Alert; isNew: boolean }) {
  const dismiss = useAlertStore((s) => s.dismissAlert)
  const cfg = SEVERITY_CONFIG[alert.severity] ?? SEVERITY_CONFIG.LOW

  return (
    <div style={{
      background: cfg.bg,
      border: `1px solid ${cfg.border}`,
      borderRadius: 10,
      padding: '12px 12px 10px',
      position: 'relative',
      animation: isNew ? 'swSlideIn 0.3s ease' : 'none',
    }}>
      <button
        onClick={() => dismiss(alert.id)}
        aria-label="Dismiss"
        style={{
          position: 'absolute', top: 8, right: 8,
          background: 'none', border: 'none', cursor: 'pointer',
          color: '#cbd5e1', padding: '0 2px', lineHeight: 1,
        }}
      >
        <X size={14} />
      </button>

      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8, marginBottom: 6, paddingRight: 16 }}>
        <span style={{ fontWeight: 600, fontSize: 13, color: '#0f172a' }}>
          {EVENT_LABELS[alert.event_type] ?? alert.event_type}
        </span>
        <span style={{
          fontSize: 10, fontWeight: 700, borderRadius: 4, padding: '2px 7px', flexShrink: 0,
          background: cfg.badge, color: cfg.badgeText,
        }}>
          {alert.severity}
        </span>
      </div>

      <div style={{ display: 'flex', gap: 10, fontSize: 12, color: '#64748b', flexWrap: 'wrap' }}>
        <span style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
          <Camera size={11} /> {alert.cam_id}
        </span>
        {alert.zone_name && <span>📍 {alert.zone_name}</span>}
        {alert.entity_label && <span>👤 {alert.entity_label}</span>}
      </div>

      <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 4, display: 'flex', alignItems: 'center', gap: 3 }}>
        <Clock size={10} /> {new Date(alert.timestamp).toLocaleTimeString()}
      </div>
    </div>
  )
}

// ── Main export ────────────────────────────────────────────────────────────
export default function AlertTray() {
  const [open, setOpen]     = useState(false)
  const [toasts, setToasts] = useState<Alert[]>([])
  const seenIds             = useRef<Set<string>>(new Set())

  const alerts     = useAlertStore((s) => s.alerts)
  const clearAlerts = useAlertStore((s) => s.clearAlerts)

  const visible = alerts.filter((a) => !a.dismissed)
  const count   = visible.length

  // Fire a toast for each new alert that arrives while tray is closed
  useEffect(() => {
    if (open) return
    visible.forEach((a) => {
      if (!seenIds.current.has(a.id)) {
        seenIds.current.add(a.id)
        setToasts((prev) => [...prev, a])
      }
    })
  }, [visible, open])

  // Mark all current alerts as seen when tray opens
  const handleOpen = () => {
    visible.forEach((a) => seenIds.current.add(a.id))
    setOpen(true)
  }

  const handleClearAll = () => {
    clearAlerts()
    setOpen(false)
  }

  // New = arrived but tray hasn't been opened since
  const newIds = new Set(
    visible.map((a) => a.id).filter((id) => !seenIds.current.has(id))
  )

  return (
    <>
      <style>{`
        @keyframes swSlideIn {
          from { opacity: 0; transform: translateX(20px); }
          to   { opacity: 1; transform: translateX(0); }
        }
        @keyframes swTabPulse {
          0%, 100% { background: #ef4444; }
          50%       { background: #dc2626; }
        }
      `}</style>

      {/* ── Side tab (hidden when tray open or no alerts) ── */}
      {count > 0 && !open && (
        <button
          onClick={handleOpen}
          aria-label={`${count} active alert${count !== 1 ? 's' : ''} — click to open`}
          style={{
            position: 'fixed', right: 0, top: '50%', transform: 'translateY(-50%)',
            background: '#ef4444', color: 'white', border: 'none', cursor: 'pointer',
            padding: '14px 6px', borderRadius: '8px 0 0 8px',
            display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4,
            zIndex: 150, animation: 'swTabPulse 2s infinite',
          }}
        >
          <span style={{ fontSize: 18, fontWeight: 700, lineHeight: 1, fontFamily: 'Space Grotesk, sans-serif' }}>
            {count}
          </span>
          <span style={{
            writingMode: 'vertical-lr', transform: 'rotate(180deg)',
            fontSize: 9, fontWeight: 700, letterSpacing: 0.5,
          }}>
            ALERTS
          </span>
        </button>
      )}

      {/* ── Backdrop ── */}
      {open && (
        <div
          onClick={() => setOpen(false)}
          style={{ position: 'fixed', inset: 0, zIndex: 149 }}
        />
      )}

      {/* ── Tray panel ── */}
      <div
        role="dialog"
        aria-label="Active alerts"
        style={{
          position: 'fixed', right: 0, top: 0, height: '100vh', width: 320,
          background: 'var(--col-surface, white)',
          borderLeft: '1px solid var(--col-border, #e2e8f0)',
          boxShadow: '-4px 0 24px rgba(0,0,0,0.08)',
          zIndex: 150, display: 'flex', flexDirection: 'column',
          transform: open ? 'translateX(0)' : 'translateX(100%)',
          transition: 'transform 0.25s ease',
        }}
      >
        {/* Header */}
        <div style={{
          padding: '16px 16px 12px',
          borderBottom: '1px solid var(--col-border, #f1f5f9)',
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        }}>
          <div>
            <div style={{ fontFamily: 'Space Grotesk, sans-serif', fontWeight: 600, fontSize: 15, color: 'var(--col-text, #0f172a)' }}>
              Active Alerts
            </div>
            <div style={{ fontSize: 12, color: 'var(--col-text-muted, #94a3b8)', marginTop: 1 }}>
              {count} unresolved
            </div>
          </div>
          <button
            onClick={() => setOpen(false)}
            aria-label="Close"
            style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#94a3b8', padding: 4 }}
          >
            <X size={18} />
          </button>
        </div>

        {/* Alert list */}
        <div style={{ flex: 1, overflowY: 'auto', padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
          {visible.length === 0 ? (
            <div style={{
              display: 'flex', flexDirection: 'column', alignItems: 'center',
              justifyContent: 'center', height: '100%',
              color: 'var(--col-text-muted, #94a3b8)', gap: 8, fontSize: 13,
            }}>
              <span style={{ fontSize: 32 }}>✅</span>
              <span>No active alerts</span>
            </div>
          ) : (
            visible.map((a) => (
              <AlertCard key={a.id} alert={a} isNew={newIds.has(a.id)} />
            ))
          )}
        </div>

        {/* Footer */}
        {visible.length > 0 && (
          <div style={{ padding: '10px 12px', borderTop: '1px solid var(--col-border, #f1f5f9)' }}>
            <button
              onClick={handleClearAll}
              style={{
                width: '100%', padding: '8px',
                background: 'var(--col-surface-2, #f8fafc)',
                border: '1px solid var(--col-border, #e2e8f0)',
                borderRadius: 8, fontSize: 12,
                color: 'var(--col-text-muted, #64748b)',
                cursor: 'pointer', fontFamily: 'inherit',
              }}
            >
              Dismiss all alerts
            </button>
          </div>
        )}
      </div>

      {/* ── Toasts (bottom-right, non-blocking) ── */}
      <div style={{
        position: 'fixed', bottom: 24, right: open ? 344 : 24,
        display: 'flex', flexDirection: 'column', gap: 8,
        zIndex: 200, pointerEvents: 'none',
        transition: 'right 0.25s ease',
      }}>
        {toasts.map((a) => (
          <Toast
            key={a.id}
            alert={a}
            onDone={() => setToasts((prev) => prev.filter((t) => t.id !== a.id))}
          />
        ))}
      </div>
    </>
  )
}