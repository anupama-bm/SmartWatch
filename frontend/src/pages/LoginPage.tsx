// LoginPage.tsx — Feature 4: PIN-based authentication
// Minimal, same visual language as the rest of the app
import React, { useState } from 'react'
import { authApi } from '../lib/api'
import { Eye, Lock } from 'lucide-react'

interface Props {
  onSuccess: (token: string, username: string) => void
}

export default function LoginPage({ onSuccess }: Props) {
  const [username, setUsername] = useState('')
  const [pin, setPin] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!username.trim() || pin.length < 6) {
      setError('Enter username and 6-digit PIN')
      return
    }
    setLoading(true)
    setError('')
    try {
      const resp = await authApi.login(username.trim().toLowerCase(), pin)
      const { token } = resp.data
      onSuccess(token, username.trim().toLowerCase())
    } catch (err: unknown) {
      const e = err as Error
      setError(e.message || 'Login failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{
      minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center',
      background: 'var(--col-bg)',
    }}>
      <div className="card" style={{ width: 360, padding: 36 }}>
        {/* Logo — same as sidebar */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 32 }}>
          <div style={{
            width: 40, height: 40, borderRadius: 10,
            background: 'var(--col-primary)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}>
            <Eye size={22} color="white" />
          </div>
          <div>
            <div style={{ fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 18, letterSpacing: '-0.02em' }}>SmartWatch</div>
            <div style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>AI Surveillance · v2.0</div>
          </div>
        </div>

        <h2 style={{ fontSize: 17, marginBottom: 4 }}>Sign in</h2>
        <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 24 }}>
          Enter your username and 6-digit PIN
        </p>

        <form onSubmit={handleSubmit}>
          <div style={{ marginBottom: 14 }}>
            <label style={{ fontSize: 13, fontWeight: 500, display: 'block', marginBottom: 5 }}>Username</label>
            <input
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="operator"
              autoFocus
              autoComplete="username"
              style={{ width: '100%', padding: '9px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 14, outline: 'none', boxSizing: 'border-box' }}
            />
          </div>

          <div style={{ marginBottom: 20 }}>
            <label style={{ fontSize: 13, fontWeight: 500, display: 'block', marginBottom: 5 }}>PIN</label>
            <div style={{ position: 'relative' }}>
              <Lock size={14} color="var(--col-text-muted)" style={{ position: 'absolute', left: 11, top: '50%', transform: 'translateY(-50%)' }} />
              <input
                type="password"
                value={pin}
                onChange={(e) => setPin(e.target.value.replace(/\D/g, '').slice(0, 6))}
                placeholder="••••••"
                inputMode="numeric"
                autoComplete="current-password"
                maxLength={6}
                style={{ width: '100%', padding: '9px 12px 9px 34px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 16, letterSpacing: '0.2em', outline: 'none', boxSizing: 'border-box' }}
              />
            </div>
          </div>

          {error && (
            <div style={{ fontSize: 13, color: 'var(--col-critical)', background: '#fff5f5', border: '1px solid #ffc9c9', borderRadius: 6, padding: '8px 12px', marginBottom: 14 }}>
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="btn-primary"
            style={{ width: '100%', padding: '10px', fontSize: 14 }}
          >
            {loading ? 'Signing in…' : 'Sign In'}
          </button>
        </form>

        <p style={{ fontSize: 11, color: 'var(--col-text-muted)', textAlign: 'center', marginTop: 20 }}>
          PINs are generated on user creation via <code style={{ fontFamily: 'monospace' }}>POST /api/auth/users</code>
        </p>
      </div>
    </div>
  )
}
