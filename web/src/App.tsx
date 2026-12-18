import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getMeta, recommend } from './api/client'
import type { Meta, RecommendationResponse, UserPreferences } from './api/types'
import { PreferencesForm } from './components/PreferencesForm'
import { ResultsList } from './components/ResultsList'
import { SearchError } from './components/SearchError'
import { StatusBanner } from './components/StatusBanner'
import { buildRequest, DEFAULT_FORM, type FormState } from './lib/format'

const SLOW_AFTER_MS = 10_000 // UI-02: say "taking longer than usual" after this

type MetaState =
  | { status: 'loading' }
  | { status: 'error'; error: ApiError }
  | { status: 'ready'; meta: Meta }

type SearchState =
  | { status: 'idle' }
  | { status: 'loading'; prefs: UserPreferences; slow: boolean }
  | { status: 'done'; prefs: UserPreferences; data: RecommendationResponse }
  | { status: 'error'; prefs: UserPreferences; error: ApiError }

function toApiError(error: unknown): ApiError {
  return error instanceof ApiError ? error : new ApiError(String(error), 'other')
}

export default function App() {
  const [metaState, setMetaState] = useState<MetaState>({ status: 'loading' })
  const [metaAttempt, setMetaAttempt] = useState(0)
  const [form, setForm] = useState<FormState>(DEFAULT_FORM)
  const [formError, setFormError] = useState<string | null>(null)
  const [search, setSearch] = useState<SearchState>({ status: 'idle' })
  const controllerRef = useRef<AbortController | null>(null)

  // Load dropdown options. UI-01: no empty form when the API is down.
  useEffect(() => {
    const controller = new AbortController()
    getMeta(controller.signal)
      .then((meta) => {
        setMetaState({ status: 'ready', meta })
        setForm((prev) => ({ ...prev, topK: Math.min(prev.topK, meta.max_top_k) }))
      })
      .catch((error: unknown) => {
        const apiError = toApiError(error)
        if (apiError.kind !== 'cancelled') setMetaState({ status: 'error', error: apiError })
      })
    return () => controller.abort()
  }, [metaAttempt])

  // Abort a running search if the page goes away
  useEffect(() => () => controllerRef.current?.abort(), [])

  const runSearch = useCallback(async (current: FormState) => {
    if (!current.location.trim()) {
      setFormError('Choose a neighborhood first.')
      return
    }
    setFormError(null)
    const prefs = buildRequest(current)
    const controller = new AbortController()
    controllerRef.current = controller
    setSearch({ status: 'loading', prefs, slow: false })
    const slowTimer = setTimeout(() => {
      setSearch((s) => (s.status === 'loading' && s.prefs === prefs ? { ...s, slow: true } : s))
    }, SLOW_AFTER_MS)

    try {
      const data = await recommend(prefs, controller.signal)
      setSearch({ status: 'done', prefs, data })
    } catch (error) {
      const apiError = toApiError(error)
      setSearch(
        apiError.kind === 'cancelled'
          ? { status: 'idle' }
          : { status: 'error', prefs, error: apiError },
      )
    } finally {
      clearTimeout(slowTimer)
      if (controllerRef.current === controller) controllerRef.current = null
    }
  }, [])

  /** UI-05: apply a "Did you mean" suggestion to the field it belongs to, then search again. */
  function applySuggestion(error: ApiError, suggestion: string) {
    let next = form
    if (error.field === 'location') {
      next = { ...form, location: suggestion }
    } else if (error.field === 'cuisines') {
      const bad = typeof error.input === 'string' ? error.input.toLocaleLowerCase() : null
      const kept = form.cuisines.filter((c) => c.toLocaleLowerCase() !== bad)
      next = { ...form, cuisines: kept.includes(suggestion) ? kept : [...kept, suggestion] }
    }
    setForm(next)
    void runSearch(next)
  }

  const busy = search.status === 'loading'
  const invalidField =
    search.status === 'error' && search.error.kind === 'invalid' ? search.error.field : null

  return (
    <div className="page">
      <header className="masthead">
        <h1>🍽️ Bangalore Restaurant Finder</h1>
        <p>
          Tell us what you're in the mood for. We filter the Zomato Bangalore listings, then an
          AI ranks the best matches and explains each pick.
        </p>
      </header>

      {metaState.status === 'loading' && (
        <div className="loading" role="status">
          <span className="spinner" aria-hidden="true" /> Loading neighborhoods and cuisines…
        </div>
      )}

      {metaState.status === 'error' && (
        <StatusBanner
          tone="error"
          title="Can't load the search options"
          action={
            <button
              type="button"
              className="btn btn--small"
              onClick={() => {
                setMetaState({ status: 'loading' })
                setMetaAttempt((n) => n + 1)
              }}
            >
              Retry
            </button>
          }
        >
          <p>{metaState.error.message}</p>
        </StatusBanner>
      )}

      {metaState.status === 'ready' && (
        <div className="layout">
          <aside className="sidebar">
            <PreferencesForm
              meta={metaState.meta}
              form={form}
              setForm={setForm}
              invalidField={invalidField}
              busy={busy}
              formError={formError}
              onSubmit={() => void runSearch(form)}
              onCancel={() => controllerRef.current?.abort()}
            />
          </aside>

          <main className="main">
            {search.status === 'idle' && (
              <div className="empty-state">
                <p>
                  Choose a neighborhood and your preferences, then press{' '}
                  <strong>Find restaurants</strong>.
                </p>
              </div>
            )}

            {search.status === 'loading' && (
              <div className="loading" role="status">
                <span className="spinner" aria-hidden="true" />
                {search.slow
                  ? 'Taking longer than usual… the AI can take up to a minute or so.'
                  : 'Finding restaurants and asking the AI to rank them…'}
              </div>
            )}

            {search.status === 'error' && (
              <SearchError
                error={search.error}
                onRetry={() => void runSearch(form)}
                onSuggestion={(s) => applySuggestion(search.error, s)}
              />
            )}

            {search.status === 'done' && <ResultsList data={search.data} prefs={search.prefs} />}
          </main>
        </div>
      )}

      <footer className="footer">
        {(metaState.status === 'ready' && metaState.meta.snapshot_note) ||
          'Zomato Bangalore dataset snapshot.'}{' '}
        Ratings, prices and availability may have changed since. Covers Bangalore only.
      </footer>
    </div>
  )
}
