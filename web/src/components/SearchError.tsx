import type { ApiError } from '../api/client'
import { StatusBanner } from './StatusBanner'

const FIELD_NAMES: Record<string, string> = {
  location: 'Neighborhood',
  cuisines: 'Cuisines',
  budget: 'Budget',
  min_rating: 'Minimum rating',
  additional_preferences: 'Anything else?',
  top_k: 'Number of results',
}

interface Props {
  error: ApiError
  onRetry: () => void
  onSuggestion: (suggestion: string) => void
}

export function SearchError({ error, onRetry, onSuggestion }: Props) {
  const retry = (
    <button type="button" className="btn btn--small" onClick={onRetry}>
      Try again
    </button>
  )

  switch (error.kind) {
    case 'invalid': {
      // UI-05: say which field, and offer the API's suggestions as buttons
      const field = error.field ? (FIELD_NAMES[error.field] ?? error.field) : null
      return (
        <StatusBanner tone="error" title={field ? `Check "${field}"` : 'Check your preferences'}>
          <p>{error.message}</p>
          {error.suggestions.length > 0 && (
            <div className="suggestions">
              <span>Did you mean:</span>
              {error.suggestions.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  className="btn btn--small btn--suggestion"
                  onClick={() => onSuggestion(suggestion)}
                >
                  {suggestion}
                </button>
              ))}
            </div>
          )}
        </StatusBanner>
      )
    }
    case 'server':
      // UI-06: friendly message plus the reference for the logs
      return (
        <StatusBanner tone="error" title="Something went wrong on our side." action={retry}>
          <p>
            Please try again.
            {error.requestId && (
              <>
                {' '}
                Reference: <code>{error.requestId}</code>
              </>
            )}
          </p>
        </StatusBanner>
      )
    case 'rate_limited':
      return (
        <StatusBanner tone="warning" title="Slow down a little">
          <p>{error.message}</p>
        </StatusBanner>
      )
    case 'unreachable':
      return (
        <StatusBanner tone="error" title="Can't reach the server" action={retry}>
          <p>{error.message} Check your connection, or try again in a moment.</p>
        </StatusBanner>
      )
    case 'timeout':
      return (
        <StatusBanner tone="error" title="That took too long" action={retry}>
          <p>{error.message} The AI may be busy; please try again.</p>
        </StatusBanner>
      )
    default:
      return (
        <StatusBanner tone="error" action={retry}>
          <p>{error.message}</p>
        </StatusBanner>
      )
  }
}
