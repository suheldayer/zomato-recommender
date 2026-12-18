import type { RecommendationResponse, UserPreferences } from '../api/types'
import { emptyTips, fallbackNote } from '../lib/format'
import { RecommendationCard } from './RecommendationCard'
import { StatusBanner } from './StatusBanner'

interface Props {
  data: RecommendationResponse
  prefs: UserPreferences // the request that produced `data`
}

export function ResultsList({ data, prefs }: Props) {
  const recs = data.recommendations
  const note = fallbackNote(data.fallback_reason)

  const details = [`${data.candidate_count} candidates considered`]
  if (data.model) details.push(`ranked by ${data.model}`)
  if (data.cached) details.push('served from cache')

  return (
    <section className="results" aria-live="polite">
      {data.relaxations.length > 0 && (
        // UI-12
        <StatusBanner tone="warning" title="We loosened some filters to find enough matches:">
          <ul>
            {data.relaxations.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ul>
        </StatusBanner>
      )}

      {recs.length === 0 ? (
        // UI-10: tips follow the filters actually chosen
        <StatusBanner
          tone="info"
          title="No restaurants match these preferences, even after widening the search."
        >
          <p>Ideas:</p>
          <ul>
            {emptyTips(prefs).map((tip) => (
              <li key={tip}>{tip}</li>
            ))}
          </ul>
        </StatusBanner>
      ) : (
        <>
          <h2 className="results__title">
            Top {recs.length} for {prefs.location}
          </h2>
          {data.message && <StatusBanner tone="info">{data.message}</StatusBanner>}
          {note && <StatusBanner tone="info">{note}</StatusBanner>}
          {data.summary && (
            // UI-20
            <div className="summary">
              <p className="summary__title">✨ AI summary</p>
              <p>{data.summary}</p>
            </div>
          )}
          <div className="cards">
            {recs.map((rec) => (
              <RecommendationCard key={rec.restaurant_id} rec={rec} />
            ))}
          </div>
          <p className="results__details">{details.join(' · ')}</p>
        </>
      )}
    </section>
  )
}
