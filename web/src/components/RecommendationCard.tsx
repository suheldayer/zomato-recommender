import type { Recommendation } from '../api/types'
import { cardSubtitle, costText, ratingText, safeUrl, sourceLabel } from '../lib/format'

// All dataset and LLM text is rendered as React text, which escapes it (SEC-03).
// Never use dangerouslySetInnerHTML here.
export function RecommendationCard({ rec }: { rec: Recommendation }) {
  const url = safeUrl(rec.url)
  const subtitle = cardSubtitle(rec)

  return (
    <article className="card">
      <header className="card__head">
        <h3 className="card__title">
          <span className="card__rank">{rec.rank}.</span> {rec.name}
        </h3>
        <span className={rec.ai_generated ? 'badge badge--ai' : 'badge badge--plain'}>
          {rec.ai_generated ? '✨ ' : '📊 '}
          {sourceLabel(rec.ai_generated)}
        </span>
      </header>

      {subtitle && <p className="card__subtitle">{subtitle}</p>}

      {rec.cuisines.length > 0 && (
        <ul className="tags" aria-label="Cuisines">
          {rec.cuisines.map((cuisine) => (
            <li className="tag" key={cuisine}>
              {cuisine}
            </li>
          ))}
        </ul>
      )}

      <div className="card__facts">
        <span>{ratingText(rec.rating, rec.votes, rec.is_new)}</span>
        <span>{costText(rec.cost_for_two)}</span>
      </div>

      <p className="card__explanation">{rec.explanation}</p>

      {url && (
        <a className="btn btn--link" href={url} target="_blank" rel="noopener noreferrer">
          View on Zomato ↗
        </a>
      )}
    </article>
  )
}
