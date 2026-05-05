// AlertRules.tsx
import React, { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { queryApi } from '../lib/api'
import { Plus, Trash2, ToggleLeft, ToggleRight } from 'lucide-react'

export default function AlertRules() {
  const qc = useQueryClient()
  const [text, setText] = useState('')
  const [preview, setPreview] = useState<Record<string, unknown> | null>(null)

  const { data } = useQuery({ queryKey: ['rules'], queryFn: () => queryApi.rules.list() })
  const rules: Array<{ id: number; raw_text: string; entity_type?: string; zone_name?: string; duration_secs?: number; enabled: boolean }> = data?.data?.rules ?? []

  const previewMut = useMutation({
    mutationFn: (t: string) => queryApi.rules.preview(t),
    onSuccess: (r) => setPreview(r.data.parsed),
  })

  const createMut = useMutation({
    mutationFn: (t: string) => queryApi.rules.create(t),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['rules'] }); setText(''); setPreview(null) },
  })

  const toggleMut = useMutation({
    mutationFn: ({ id, enabled }: { id: number; enabled: boolean }) => queryApi.rules.toggle(id, enabled),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['rules'] }),
  })

  const deleteMut = useMutation({
    mutationFn: (id: number) => queryApi.rules.delete(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['rules'] }),
  })

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Alert Rules</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Plain-English rules parsed into executable logic at runtime
      </p>

      <div className="card" style={{ padding: 16, marginBottom: 20 }}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 10 }}>New Rule</div>
        <textarea
          value={text}
          onChange={(e) => { setText(e.target.value); if (e.target.value.length > 10) previewMut.mutate(e.target.value) }}
          placeholder='e.g. "Alert if unknown person in restricted_room for more than 2 minutes after 10pm"'
          rows={3}
          style={{ width: '100%', padding: '10px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13, resize: 'vertical' }}
        />
        {preview && (
          <div style={{ background: 'var(--col-surface-2)', borderRadius: 6, padding: 10, marginTop: 8, fontSize: 12, fontFamily: 'monospace' }}>
            <strong>Parsed: </strong>
            {Object.entries(preview).filter(([, v]) => v != null && v !== text).map(([k, v]) => (
              <span key={k} style={{ marginRight: 10 }}>{k}: <strong>{String(v)}</strong></span>
            ))}
          </div>
        )}
        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 10 }}>
          <button
            onClick={() => createMut.mutate(text)}
            disabled={!text.trim() || createMut.isPending}
            className="btn-primary"
            style={{ display: 'flex', alignItems: 'center', gap: 6 }}
          >
            <Plus size={14} /> Add Rule
          </button>
        </div>
      </div>

      <div className="card" style={{ overflow: 'hidden' }}>
        {rules.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>No rules configured</div>
        ) : rules.map((rule) => (
          <div key={rule.id} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '12px 16px', borderBottom: '1px solid var(--col-border)' }}>
            <button
              onClick={() => toggleMut.mutate({ id: rule.id, enabled: !rule.enabled })}
              style={{ background: 'none', border: 'none', cursor: 'pointer', color: rule.enabled ? '#16a34a' : 'var(--col-text-muted)' }}
            >
              {rule.enabled ? <ToggleRight size={22} /> : <ToggleLeft size={22} />}
            </button>
            <div style={{ flex: 1 }}>
              <div style={{ fontSize: 13, fontWeight: 500 }}>{rule.raw_text}</div>
              <div style={{ fontSize: 11, color: 'var(--col-text-muted)', marginTop: 2 }}>
                {rule.entity_type ? `Entity: ${rule.entity_type}` : ''}
                {rule.zone_name ? ` · Zone: ${rule.zone_name}` : ''}
                {rule.duration_secs ? ` · Duration: ${rule.duration_secs}s` : ''}
              </div>
            </div>
            <button onClick={() => deleteMut.mutate(rule.id)} style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--col-critical)' }}>
              <Trash2 size={15} />
            </button>
          </div>
        ))}
      </div>
    </div>
  )
}
