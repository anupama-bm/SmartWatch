// App.tsx — Router, Layout, WebSocket init, Auth wrapper
// SURGICAL ADDITIONS ONLY:
//   - CameraManager page at /cameras (new nav item)
//   - Login gate (intercepted at root, no route change to existing pages)
//   - UserManager embedded in Notifications page
// ALL existing routes, layout, sidebar unchanged
import React, { lazy, Suspense, useState, useEffect } from 'react'
import { BrowserRouter, Routes, Route, NavLink, useLocation } from 'react-router-dom'
import { useWebSocket } from './hooks/useWebSocket'
import { useAlertStore } from './store'
import AlertBanner from './components/AlertBanner'
import {
  Monitor, List, Map, Search, Bell, Shield, GitBranch,
  ClipboardCheck, AlertTriangle, Swords, Settings, BarChart2,
  Eye, Loader2, Camera
} from 'lucide-react'
import LoginPage from './pages/LoginPage'

// ── Lazy-loaded pages (existing, unchanged) ───────────────────────────
const LiveMonitor    = lazy(() => import('./pages/LiveMonitor'))
const EventFeed      = lazy(() => import('./pages/EventFeed'))
const Heatmaps       = lazy(() => import('./pages/Heatmaps'))
const QueryPage      = lazy(() => import('./pages/QueryPage'))
const AlertRules     = lazy(() => import('./pages/AlertRules'))
const Allowlist      = lazy(() => import('./pages/Allowlist'))
const Zones          = lazy(() => import('./pages/Zones'))
const DryRun         = lazy(() => import('./pages/DryRun'))
const Violations     = lazy(() => import('./pages/Violations'))
const ViolenceReview = lazy(() => import('./pages/ViolenceReview'))
const Notifications  = lazy(() => import('./pages/Notifications'))
const StatsPage      = lazy(() => import('./pages/StatsPage'))
// ── New pages (surgical additions) ────────────────────────────────────
const CameraManager  = lazy(() => import('./pages/CameraManager'))

// ── Nav items (existing unchanged + Camera Manager appended) ──────────
const NAV = [
  { path: '/',              icon: Monitor,        label: 'Live Monitor' },
  { path: '/cameras',       icon: Camera,         label: 'Camera Manager' },  // NEW
  { path: '/events',        icon: List,           label: 'Event Feed' },
  { path: '/heatmaps',      icon: Map,            label: 'Heatmaps' },
  { path: '/query',         icon: Search,         label: 'Query' },
  { path: '/rules',         icon: Bell,           label: 'Alert Rules' },
  { path: '/allowlist',     icon: Shield,         label: 'Allowlist' },
  { path: '/zones',         icon: GitBranch,      label: 'Zones' },
  { path: '/dryrun',        icon: ClipboardCheck, label: 'Dry Run' },
  { path: '/violations',    icon: AlertTriangle,  label: 'Violations' },
  { path: '/violence',      icon: Swords,         label: 'Violence' },
  { path: '/notifications', icon: Settings,       label: 'Notifications' },
  { path: '/stats',         icon: BarChart2,      label: 'System Stats' },
]

function Sidebar({ username, onLogout }: { username: string; onLogout: () => void }) {
  const location = useLocation()
  const alerts = useAlertStore((s) => s.alerts)
  const criticalCount = alerts.filter((a) => !a.dismissed && a.severity === 'CRITICAL').length

  return (
    <aside style={{
      width: 'var(--sidebar-w)',
      minHeight: '100vh',
      background: 'var(--col-surface)',
      borderRight: '1px solid var(--col-border)',
      display: 'flex',
      flexDirection: 'column',
      position: 'fixed',
      left: 0, top: 0, bottom: 0,
      zIndex: 100,
    }}>
      {/* Logo — unchanged */}
      <div style={{ padding: '20px 16px 16px', borderBottom: '1px solid var(--col-border)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{
            width: 32, height: 32, borderRadius: 8,
            background: 'var(--col-primary)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}>
            <Eye size={18} color="white" />
          </div>
          <div>
            <div style={{ fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 15, letterSpacing: '-0.02em' }}>SmartWatch</div>
            <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>v2.0 · AI Surveillance</div>
          </div>
        </div>
      </div>

      {/* Nav — same rendering logic */}
      <nav style={{ flex: 1, padding: '8px 8px', overflowY: 'auto' }}>
        {NAV.map(({ path, icon: Icon, label }) => {
          const active = location.pathname === path
          const isCritical = path === '/violations' && criticalCount > 0
          return (
            <NavLink
              key={path}
              to={path}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                padding: '8px 10px',
                borderRadius: 8,
                textDecoration: 'none',
                marginBottom: 2,
                fontSize: 13.5,
                fontWeight: active ? 600 : 400,
                color: active ? 'var(--col-primary)' : 'var(--col-text)',
                background: active ? 'var(--col-primary-light)' : 'transparent',
                transition: 'background 0.15s, color 0.15s',
                position: 'relative',
              }}
              onMouseEnter={(e) => { if (!active) (e.currentTarget as HTMLElement).style.background = 'var(--col-surface-2)' }}
              onMouseLeave={(e) => { if (!active) (e.currentTarget as HTMLElement).style.background = 'transparent' }}
            >
              <Icon size={16} style={{ flexShrink: 0 }} />
              {label}
              {isCritical && (
                <span style={{ marginLeft: 'auto', background: 'var(--col-critical)', color: 'white', borderRadius: 99, fontSize: 11, fontWeight: 700, padding: '1px 6px' }}>
                  {criticalCount}
                </span>
              )}
            </NavLink>
          )
        })}
      </nav>

      {/* Footer with user + logout — only addition */}
      <div style={{ padding: '12px 16px', borderTop: '1px solid var(--col-border)', fontSize: 11, color: 'var(--col-text-muted)' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <span>👤 {username}</span>
          <button
            onClick={onLogout}
            style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: 11, color: 'var(--col-text-muted)', padding: 0 }}
          >
            Sign out
          </button>
        </div>
        <div style={{ marginTop: 3 }}>SmartWatch CSE Major Project</div>
      </div>
    </aside>
  )
}

function WSInitializer() {
  useWebSocket()
  return null
}

function PageLoader() {
  return (
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '60vh' }}>
      <Loader2 size={32} style={{ animation: 'spin 1s linear infinite', color: 'var(--col-primary)' }} />
      <style>{`@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }`}</style>
    </div>
  )
}

function Layout({ username, onLogout, children }: { username: string; onLogout: () => void; children: React.ReactNode }) {
  return (
    <div style={{ display: 'flex' }}>
      <Sidebar username={username} onLogout={onLogout} />
      <main style={{ marginLeft: 'var(--sidebar-w)', flex: 1, minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <AlertBanner />
        <div style={{ flex: 1, padding: '24px' }}>
          {children}
        </div>
      </main>
    </div>
  )
}

// ── Auth session persistence ───────────────────────────────────────────

function getStoredSession(): { token: string; username: string } | null {
  try {
    const raw = sessionStorage.getItem('sw_session')
    return raw ? JSON.parse(raw) : null
  } catch { return null }
}

function storeSession(token: string, username: string) {
  sessionStorage.setItem('sw_session', JSON.stringify({ token, username }))
}

function clearSession() {
  sessionStorage.removeItem('sw_session')
}

// ── Root App ────────────────────────────────────────────────────────────

export default function App() {
  const [session, setSession] = useState<{ token: string; username: string } | null>(getStoredSession)

  const handleLogin = (token: string, username: string) => {
    storeSession(token, username)
    setSession({ token, username })
  }

  const handleLogout = () => {
    clearSession()
    setSession(null)
  }

  // Not logged in — show login page (no router needed)
  if (!session) {
    return <LoginPage onSuccess={handleLogin} />
  }

  return (
    <BrowserRouter>
      <WSInitializer />
      <Layout username={session.username} onLogout={handleLogout}>
        <Suspense fallback={<PageLoader />}>
          <Routes>
            {/* Existing routes — untouched */}
            <Route path="/"              element={<LiveMonitor />} />
            <Route path="/events"        element={<EventFeed />} />
            <Route path="/heatmaps"      element={<Heatmaps />} />
            <Route path="/query"         element={<QueryPage />} />
            <Route path="/rules"         element={<AlertRules />} />
            <Route path="/allowlist"     element={<Allowlist />} />
            <Route path="/zones"         element={<Zones />} />
            <Route path="/dryrun"        element={<DryRun />} />
            <Route path="/violations"    element={<Violations />} />
            <Route path="/violence"      element={<ViolenceReview />} />
            <Route path="/notifications" element={<Notifications />} />
            <Route path="/stats"         element={<StatsPage />} />
            {/* New route */}
            <Route path="/cameras"       element={<CameraManager />} />
          </Routes>
        </Suspense>
      </Layout>
    </BrowserRouter>
  )
}
