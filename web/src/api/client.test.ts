import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, errorFromResponse, getMeta, recommend } from './client'
import type { UserPreferences } from './types'

const PREFS: UserPreferences = {
  location: 'Indiranagar',
  budget: null,
  cuisines: [],
  min_rating: 0,
  additional_preferences: '',
  online_order: null,
  book_table: null,
  top_k: 5,
}

function jsonResponse(status: number, body: unknown, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  })
}

describe('errorFromResponse', () => {
  it('maps a 422 with suggestions (UI-05)', () => {
    const error = errorFromResponse(422, new Headers({ 'X-Request-ID': 'abc' }), {
      detail: [
        {
          type: 'invalid_preference',
          loc: ['body', 'location'],
          msg: "Unknown location 'Indranagar'.",
          input: 'Indranagar',
          suggestions: ['Indiranagar'],
        },
      ],
    })
    expect(error.kind).toBe('invalid')
    expect(error.field).toBe('location')
    expect(error.input).toBe('Indranagar')
    expect(error.suggestions).toEqual(['Indiranagar'])
    expect(error.requestId).toBe('abc')
  })

  it('maps a 429 with Retry-After', () => {
    const error = errorFromResponse(429, new Headers({ 'Retry-After': '42' }), {
      detail: 'Too many searches.',
    })
    expect(error.kind).toBe('rate_limited')
    expect(error.retryAfterS).toBe(42)
    expect(error.message).toBe('Too many searches. Try again in 42 seconds.')
  })

  it('maps a 429 without Retry-After', () => {
    const error = errorFromResponse(429, new Headers(), null)
    expect(error.retryAfterS).toBeNull()
    expect(error.message).toBe('Too many searches. Try again shortly.')
  })

  it('maps a 5xx and prefers the body request_id (UI-06)', () => {
    const error = errorFromResponse(500, new Headers({ 'X-Request-ID': 'header-id' }), {
      detail: 'Internal server error.',
      request_id: 'body-id',
    })
    expect(error.kind).toBe('server')
    expect(error.requestId).toBe('body-id')
  })

  it('maps other statuses using a string detail', () => {
    const error = errorFromResponse(413, new Headers(), { detail: 'Request body too large.' })
    expect(error.kind).toBe('other')
    expect(error.message).toBe('Request body too large.')
  })
})

describe('call', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('returns the body on 200 and posts JSON', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, { recommendations: [] }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(recommend(PREFS)).resolves.toEqual({ recommendations: [] })
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('http://localhost:8000/recommendations')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body)).toEqual(PREFS)
  })

  it('throws an ApiError for a non-200', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(503, { detail: 'down' })))
    await expect(getMeta()).rejects.toMatchObject({ kind: 'server', status: 503 })
  })

  it('reports a network failure as unreachable (UI-01)', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    const error = await getMeta().catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).kind).toBe('unreachable')
  })

  it('reports a user cancel as cancelled', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () =>
              reject(new DOMException('Aborted', 'AbortError')),
            )
          }),
      ),
    )
    const controller = new AbortController()
    const pending = recommend(PREFS, controller.signal)
    controller.abort()
    await expect(pending).rejects.toMatchObject({ kind: 'cancelled' })
  })

  it('times out after 200 seconds (UI-02)', async () => {
    vi.useFakeTimers()
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () =>
              reject(new DOMException('Aborted', 'AbortError')),
            )
          }),
      ),
    )
    const pending = recommend(PREFS).catch((e: unknown) => e)
    await vi.advanceTimersByTimeAsync(200_000)
    expect(await pending).toMatchObject({ kind: 'timeout' })
  })
})
