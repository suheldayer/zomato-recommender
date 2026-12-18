// HTTP client for the recommendation API. Ported from ui/api_client.py.
// Edge-case IDs refer to docs/edge-case.md §8.

import type { Meta, RecommendationResponse, UserPreferences } from './types'

// Build-time and public: never put a secret in a VITE_ variable.
export const API_URL: string = (import.meta.env.VITE_API_URL ?? 'http://localhost:8000').replace(
  /\/+$/,
  '',
)

export const META_TIMEOUT_MS = 15_000
// UI-02: worst case is LLM_TIMEOUT_S × (LLM_MAX_RETRIES + 1), kept below UI_TIMEOUT_S = 200 s.
export const RECOMMEND_TIMEOUT_MS = 200_000

export type ApiErrorKind =
  | 'unreachable'
  | 'timeout'
  | 'cancelled'
  | 'invalid'
  | 'rate_limited'
  | 'server'
  | 'other'

/** Anything that stops the UI from getting an answer, with a message for the user. */
export class ApiError extends Error {
  kind: ApiErrorKind
  status: number | null
  field: string | null // for "invalid": which input was wrong
  input: unknown // for "invalid": the value the API rejected
  suggestions: string[]
  requestId: string | null
  retryAfterS: number | null // for "rate_limited"

  constructor(
    message: string,
    kind: ApiErrorKind,
    extra: Partial<
      Pick<ApiError, 'status' | 'field' | 'input' | 'suggestions' | 'requestId' | 'retryAfterS'>
    > = {},
  ) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.status = extra.status ?? null
    this.field = extra.field ?? null
    this.input = extra.input
    this.suggestions = extra.suggestions ?? []
    this.requestId = extra.requestId ?? null
    this.retryAfterS = extra.retryAfterS ?? null
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Turn a non-200 answer into an ApiError (same rules as ui/api_client.py). */
export function errorFromResponse(status: number, headers: Headers, body: unknown): ApiError {
  const requestId = headers.get('X-Request-ID')
  const detail = isRecord(body) ? body.detail : undefined

  if (status === 422 && Array.isArray(detail) && detail.length > 0) {
    // UI-05
    const first = isRecord(detail[0]) ? detail[0] : {}
    const loc = Array.isArray(first.loc) ? first.loc : []
    return new ApiError(
      typeof first.msg === 'string' && first.msg
        ? first.msg
        : "Some of the preferences aren't valid.",
      'invalid',
      {
        status,
        field: loc.length > 0 ? String(loc[loc.length - 1]) : null,
        input: first.input,
        suggestions: Array.isArray(first.suggestions) ? first.suggestions.map(String) : [],
        requestId,
      },
    )
  }
  if (status === 429) {
    // Rate limit (deployment-plan.md §8.3)
    const wait = headers.get('Retry-After') ?? ''
    const seconds = /^\d+$/.test(wait) ? Number(wait) : null
    const message =
      seconds === null
        ? 'Too many searches. Try again shortly.'
        : `Too many searches. Try again in ${seconds} seconds.`
    return new ApiError(message, 'rate_limited', { status, requestId, retryAfterS: seconds })
  }
  if (status >= 500) {
    // UI-06
    const bodyId = isRecord(body) && typeof body.request_id === 'string' ? body.request_id : null
    return new ApiError('Something went wrong on the server.', 'server', {
      status,
      requestId: bodyId ?? requestId,
    })
  }
  const text =
    typeof detail === 'string' && detail ? detail : `The API answered with status ${status}.`
  return new ApiError(text, 'other', { status, requestId })
}

async function call<T>(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<T> {
  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  const onCancel = () => controller.abort()
  signal?.addEventListener('abort', onCancel)

  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, signal: controller.signal })
  } catch (error) {
    if (timedOut) {
      throw new ApiError(
        `The API didn't answer within ${Math.round(timeoutMs / 1000)} seconds.`,
        'timeout',
      )
    }
    if (signal?.aborted) throw new ApiError('Search cancelled.', 'cancelled')
    // UI-01: network failure, DNS, CORS rejection or the server is down
    throw new ApiError(`Can't reach the recommendation server at ${API_URL}.`, 'unreachable', {
      input: error,
    })
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', onCancel)
  }

  let body: unknown = null
  try {
    body = await response.json()
  } catch {
    body = null
  }
  if (response.status !== 200) throw errorFromResponse(response.status, response.headers, body)
  return body as T
}

export function getMeta(signal?: AbortSignal): Promise<Meta> {
  return call<Meta>('/meta', { method: 'GET' }, META_TIMEOUT_MS, signal)
}

export function recommend(
  prefs: UserPreferences,
  signal?: AbortSignal,
): Promise<RecommendationResponse> {
  return call<RecommendationResponse>(
    '/recommendations',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(prefs),
    },
    RECOMMEND_TIMEOUT_MS,
    signal,
  )
}
