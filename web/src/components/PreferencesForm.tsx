import { useState, type Dispatch, type FormEvent, type SetStateAction } from 'react'
import type { Meta } from '../api/types'
import { matchOption, type FormState, type TriState } from '../lib/format'

interface Props {
  meta: Meta
  form: FormState
  setForm: Dispatch<SetStateAction<FormState>>
  invalidField: string | null // API field name from a 422, e.g. "location"
  busy: boolean
  formError: string | null
  onSubmit: () => void
  onCancel: () => void
}

const TRI_OPTIONS: { value: TriState; label: string }[] = [
  { value: 'any', label: 'Any' },
  { value: 'yes', label: 'Yes' },
  { value: 'no', label: 'No' },
]

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1)
}

export function PreferencesForm({
  meta,
  form,
  setForm,
  invalidField,
  busy,
  formError,
  onSubmit,
  onCancel,
}: Props) {
  const [cuisineDraft, setCuisineDraft] = useState('')
  const [cuisineHint, setCuisineHint] = useState<string | null>(null)
  const update = <K extends keyof FormState>(key: K, value: FormState[K]) =>
    setForm((prev) => ({ ...prev, [key]: value }))

  const cuisinesFull = form.cuisines.length >= meta.max_cuisines

  function addCuisine(raw: string): boolean {
    const match = matchOption(meta.cuisines, raw)
    if (!match) return false
    setCuisineHint(null)
    setCuisineDraft('')
    setForm((prev) =>
      prev.cuisines.includes(match) || prev.cuisines.length >= meta.max_cuisines
        ? prev
        : { ...prev, cuisines: [...prev.cuisines, match] },
    )
    return true
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault()
    if (!busy) onSubmit() // UI-03, UI-04: one search at a time, only on submit
  }

  const fieldClass = (name: string) => (invalidField === name ? 'field field--invalid' : 'field')

  return (
    <form className="prefs" onSubmit={handleSubmit} noValidate>
      <h2 className="prefs__title">Your preferences</h2>

      <div className={fieldClass('location')}>
        <label htmlFor="location">
          Neighborhood <span className="required">*</span>
        </label>
        <input
          id="location"
          list="location-options"
          value={form.location}
          onChange={(e) => update('location', e.target.value)}
          placeholder="Type to search, e.g. Indiranagar"
          autoComplete="off"
          aria-invalid={invalidField === 'location' || undefined}
          required
        />
        <datalist id="location-options">
          {meta.locations.map((location) => (
            <option key={location} value={location} />
          ))}
        </datalist>
        <p className="hint">Bangalore neighborhoods only.</p>
      </div>

      <fieldset className={fieldClass('budget')}>
        <legend>Budget for two</legend>
        <div className="choices">
          <label className="choice">
            <input
              type="radio"
              name="budget"
              checked={form.budget === null}
              onChange={() => update('budget', null)}
            />
            Any budget
          </label>
          {meta.budgets.map((band) => (
            <label className="choice" key={band.value}>
              <input
                type="radio"
                name="budget"
                checked={form.budget === band.value}
                onChange={() => update('budget', band.value)}
              />
              {capitalize(band.label)}
            </label>
          ))}
        </div>
      </fieldset>

      <div className={fieldClass('cuisines')}>
        <label htmlFor="cuisine-input">
          Cuisines{' '}
          <span className="hint-inline">
            ({form.cuisines.length}/{meta.max_cuisines})
          </span>
        </label>
        {form.cuisines.length > 0 && (
          <ul className="chips" aria-label="Chosen cuisines">
            {form.cuisines.map((cuisine) => (
              <li className="chip" key={cuisine}>
                {cuisine}
                <button
                  type="button"
                  className="chip__remove"
                  aria-label={`Remove ${cuisine}`}
                  onClick={() =>
                    update(
                      'cuisines',
                      form.cuisines.filter((c) => c !== cuisine),
                    )
                  }
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
        <input
          id="cuisine-input"
          list="cuisine-options"
          value={cuisineDraft}
          disabled={cuisinesFull}
          placeholder={cuisinesFull ? 'Maximum reached' : 'Any cuisine (type to add)'}
          autoComplete="off"
          onChange={(e) => {
            setCuisineDraft(e.target.value)
            setCuisineHint(null)
            // Picking from the datalist fills the exact option text: add it at once
            if (meta.cuisines.includes(e.target.value)) addCuisine(e.target.value)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault()
              if (cuisineDraft.trim() && !addCuisine(cuisineDraft)) {
                setCuisineHint('Pick a cuisine from the list.')
              }
            }
          }}
        />
        <datalist id="cuisine-options">
          {meta.cuisines
            .filter((c) => !form.cuisines.includes(c))
            .map((cuisine) => (
              <option key={cuisine} value={cuisine} />
            ))}
        </datalist>
        {cuisineHint && <p className="hint hint--error">{cuisineHint}</p>}
      </div>

      <div className={fieldClass('min_rating')}>
        <label htmlFor="min-rating">
          Minimum rating: <strong>{form.minRating.toFixed(1)}</strong>
        </label>
        <input
          id="min-rating"
          type="range"
          min={0}
          max={5}
          step={0.5}
          value={form.minRating}
          onChange={(e) => update('minRating', Number(e.target.value))}
        />
        <p className="hint">0 includes new restaurants that aren't rated yet.</p>
      </div>

      <div className={fieldClass('additional_preferences')}>
        <label htmlFor="extra">Anything else?</label>
        <textarea
          id="extra"
          rows={3}
          value={form.extra}
          maxLength={meta.max_additional_preferences_chars}
          onChange={(e) => update('extra', e.target.value)}
          placeholder="e.g. family-friendly, quiet, good for groups, rooftop"
        />
        <p className="hint hint--right">
          {form.extra.length}/{meta.max_additional_preferences_chars}
        </p>
      </div>

      <div className="tri-row">
        <TriSelect
          id="online-order"
          label="Online ordering"
          value={form.onlineOrder}
          onChange={(v) => update('onlineOrder', v)}
          invalid={invalidField === 'online_order'}
        />
        <TriSelect
          id="book-table"
          label="Table booking"
          value={form.bookTable}
          onChange={(v) => update('bookTable', v)}
          invalid={invalidField === 'book_table'}
        />
      </div>

      <div className={fieldClass('top_k')}>
        <label htmlFor="top-k">
          Number of results: <strong>{form.topK}</strong>
        </label>
        <input
          id="top-k"
          type="range"
          min={1}
          max={meta.max_top_k}
          step={1}
          value={form.topK}
          onChange={(e) => update('topK', Number(e.target.value))}
        />
      </div>

      {formError && (
        <p className="hint hint--error" role="alert">
          {formError}
        </p>
      )}

      <div className="prefs__actions">
        <button type="submit" className="btn btn--primary" disabled={busy}>
          {busy ? 'Searching…' : 'Find restaurants'}
        </button>
        {busy && (
          <button type="button" className="btn btn--ghost" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </form>
  )
}

interface TriSelectProps {
  id: string
  label: string
  value: TriState
  onChange: (value: TriState) => void
  invalid: boolean
}

function TriSelect({ id, label, value, onChange, invalid }: TriSelectProps) {
  return (
    <div className={invalid ? 'field field--invalid' : 'field'}>
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value as TriState)}>
        {TRI_OPTIONS.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </div>
  )
}
