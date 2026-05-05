// AlertBanner.tsx — Real-time sticky alert banners
import React from 'react'
import { useAlertStore, type Alert } from '../store'
import { X, AlertTriangle, Swords, Clock, MapPin, Camera } from 'lucide-react'

const SEVERITY_CONFIG = {
  CRITICAL: { bg: '#fff5f5', border: '#ffc9c9', accent: '#e03131', icon: AlertTriangle },
  HIGH:     { bg: '#fff4e6', border: '#ffd8a8', accent: '#f76707', icon: AlertTriangle },
  MEDIUM:   { bg: '#fff9db', border: '#ffe066', accent: '#f59f00', icon: Clock },
  LOW:      { bg: '#e7f5ff', border: '#a5d8ff', accent: '#1971c2', icon: Clock },
}

const EVENT_LABELS: Record<string, string> = {
  unauthorized_zone_entry: '🚫 Unauthorized Zone Entry',
  violent_pose_detected:   '⚠️ Violence Detected',
  loitering:               '🔶 Loitering',
  abandoned_object:        '📦 Abandoned Object',
  unknown_person:          'ℹ️ Unknown Person',
}

function BannerItem({ alert }: { alert: Alert }) {
  const dismiss = useAlertStore((s) => s.dismissAlert)
  const cfg = SEVERITY_CONFIG[alert.severity] ?? SEVERITY_CONFIG.LOW
  const Icon = alert.event_type === 'violent_pose_detected' ? Swords : cfg.icon

  return (
    <div
      className="alert-banner"
      style={{
        background: cfg.bg,
        border: `1px solid ${cfg.border}`,
        borderLeft: `4px solid ${cfg.accent}`,
        borderRadius: 8,
        padding: '10px 14px',
        display: 'flex',
        alignItems: 'flex-start',
        gap: 10,
        marginBottom: 6,
        boxShadow: '0 2px 8px rgba(0,0,0,0.07)',
        maxWidth: '100%',
      }}
    >
      <Icon size={16} color={cfg.accent} style={{ flexShrink: 0, marginTop: 2 }} />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontWeight: 600, fontSize: 13, color: cfg.accent }}>
          {EVENT_LABELS[alert.event_type] ?? alert.event_type}
        </div>
        <div style={{ fontSize: 12, color: '#475569', marginTop: 2, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
          {alert.cam_id && (
            <span style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
              <Camera size={10} /> {alert.cam_id}
            </span>
          )}
          {alert.zone_name && (
            <span style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
              <MapPin size={10} /> {alert.zone_name}
            </span>
          )}
          {alert.entity_label && <span>👤 {alert.entity_label}</span>}
          {alert.risk_score != null && (
            <span>Risk: <strong>{Math.round(alert.risk_score)}/100</strong></span>
          )}
          {alert.p1_score != null && (
            <span style={{ fontFamily: 'monospace', fontSize: 11 }}>
              P1:{alert.p1_score.toFixed(2)} P2:{alert.p2_indicators} P3:{alert.p3_score?.toFixed(2)}
            </span>
          )}
        </div>
        <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 2 }}>
          {new Date(alert.timestamp).toLocaleTimeString()}
        </div>
      </div>
      <button
        onClick={() => dismiss(alert.id)}
        style={{
          background: 'none', border: 'none', cursor: 'pointer',
          color: '#94a3b8', padding: 2, flexShrink: 0,
        }}
        aria-label="Dismiss alert"
      >
        <X size={14} />
      </button>
    </div>
  )
}

export default function AlertBanner() {
  const alerts = useAlertStore((s) => s.alerts)
  const visible = alerts.filter((a) => !a.dismissed && ['CRITICAL', 'HIGH'].includes(a.severity))

  if (visible.length === 0) return null

  return (
    <div
      role="alert"
      aria-live="assertive"
      style={{
        position: 'sticky',
        top: 0,
        zIndex: 200,
        padding: '8px 24px',
        background: 'rgba(248,250,252,0.95)',
        backdropFilter: 'blur(8px)',
        borderBottom: '1px solid var(--col-border)',
      }}
    >
      {visible.slice(0, 5).map((a) => (
        <BannerItem key={a.id} alert={a} />
      ))}
      {visible.length > 5 && (
        <div style={{ fontSize: 12, color: 'var(--col-text-muted)', textAlign: 'center', paddingTop: 4 }}>
          +{visible.length - 5} more alerts
        </div>
      )}
    </div>
  )
}
