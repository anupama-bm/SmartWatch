// DryRun.tsx
import React, { useState } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { systemApi } from '../lib/api'
import { CheckCircle, PlayCircle } from 'lucide-react'

export default function DryRun() {
  const [pin, setPin] = useState('')
  const [goLiveMsg, setGoLiveMsg] = useState('')
  const { data, refetch } = useQuery({ queryKey: ['dryrun'], queryFn: () => systemApi.dryRunStatus(), refetchInterval: 10_000 })
  const status = data?.data ?? {}
  const isLive = status.live_mode === 'true'

  const goLiveMut = useMutation({
    mutationFn: () => systemApi.goLive(pin),
    onSuccess: () => { setGoLiveMsg('System is now LIVE! ✓'); refetch() },
    onError: (e: Error) => setGoLiveMsg(`Error: ${e.message}`),
  })

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Dry-Run Review</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Review would-have-fired alerts before going live. Operator PIN sign-off required.
      </p>
      <div className="card" style={{ padding: 20, marginBottom: 20 }}>
        <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap' }}>
          {[
            { label: 'Dry Run Active', value: status.dry_run_active === 'true' ? 'Yes' : 'No', ok: status.dry_run_active !== 'true' },
            { label: 'Dry Run Completed', value: status.dry_run_completed === 'true' ? 'Yes' : 'No', ok: status.dry_run_completed === 'true' },
            { label: 'Live Mode', value: isLive ? 'LIVE 🟢' : 'Off', ok: isLive },
          ].map(({ label, value, ok }) => (
            <div key={label} style={{ flex: '1 1 140px', textAlign: 'center' }}>
              <div style={{ fontSize: 12, color: 'var(--col-text-muted)', marginBottom: 4 }}>{label}</div>
              <div style={{ fontSize: 18, fontWeight: 700, color: ok ? 'var(--col-success)' : 'var(--col-text)' }}>{value}</div>
            </div>
          ))}
        </div>
      </div>

      {!isLive && (
        <div className="card" style={{ padding: 20 }}>
          <h3 style={{ marginBottom: 12, fontSize: 15 }}>Operator Sign-Off</h3>
          <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 14 }}>
            Enter operator PIN to enable live alerting. Default PIN: 1234
          </p>
          <div style={{ display: 'flex', gap: 10 }}>
            <input
              type="password"
              value={pin}
              onChange={(e) => setPin(e.target.value)}
              placeholder="Operator PIN"
              style={{ padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 14, width: 160 }}
            />
            <button
              onClick={() => goLiveMut.mutate()}
              disabled={!pin || goLiveMut.isPending}
              className="btn-primary"
              style={{ display: 'flex', alignItems: 'center', gap: 6 }}
            >
              <PlayCircle size={15} /> Go Live
            </button>
          </div>
          {goLiveMsg && <div style={{ marginTop: 10, fontSize: 13, color: goLiveMsg.includes('LIVE') ? 'var(--col-success)' : 'var(--col-critical)' }}>{goLiveMsg}</div>}
        </div>
      )}
      {isLive && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: 16, background: '#dcfce7', borderRadius: 10, border: '1px solid #bbf7d0' }}>
          <CheckCircle size={20} color="#16a34a" />
          <span style={{ fontWeight: 600, color: '#15803d' }}>System is live — real-time alerts are active</span>
        </div>
      )}
    </div>
  )
}
