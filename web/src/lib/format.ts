// Display helpers. Pure functions, ported from ui/view.py and recommender/formatting.py.
// Edge-case IDs refer to docs/edge-case.md §8.

import type { BudgetValue, Recommendation, UserPreferences } from '../api/types'

/** '₹1,200', '₹1,20,000': Indian digit grouping (UI-14, UI-17). */
export function formatInr(amount: number): string {
  const value = Math.round(amount)
  return `${value < 0 ? '-' : ''}₹${Math.abs(value).toLocaleString('en-IN')}`
}

/** '1,520 votes', '1 vote' (UI-18). */
export function votesText(votes: number): string {
  return `${votes.toLocaleString('en-IN')} ${votes === 1 ? 'vote' : 'votes'}`
}

/** '★ 4.3 · 1,520 votes', or a plain note when there's no rating (UI-13). */
export function ratingText(rating: number | null, votes: number, isNew: boolean): string {
  if (rating === null) return isNew ? 'New, not yet rated' : 'No rating yet'
  return `★ ${rating.toFixed(1)} · ${votesText(votes)}`
}

/** '₹1,200 for two' (UI-14). */
export function costText(costForTwo: number | null): string {
  return costForTwo === null ? 'Cost not listed' : `${formatInr(costForTwo)} for two`
}

/** Card label, so mixed AI and fallback cards are told apart (UI-21). */
export function sourceLabel(aiGenerated: boolean): string {
  return aiGenerated ? 'AI-generated' : 'Ranked by rating'
}

export function cardSubtitle(rec: Pick<Recommendation, 'rest_type' | 'location'>): string {
  return [rec.rest_type, rec.location].filter(Boolean).join(' · ')
}

/** Only https links are rendered (UI-31); the API sends Zomato links only. */
export function safeUrl(url: string | null): string | null {
  if (!url) return null
  try {
    return new URL(url).protocol === 'https:' ? url : null
  } catch {
    return null
  }
}

const FALLBACK_NOTES: Record<string, string> = {
  no_credentials: 'AI explanations are switched off (no API credentials are set up).',
  auth: 'AI explanations are switched off (the API key was rejected).',
  timeout: 'The AI took too long to answer.',
  rate_limited: 'The AI service is busy right now.',
  call_limit: 'The AI usage limit for now has been reached.',
}

/** Why there are no AI explanations, in plain words. */
export function fallbackNote(reason: string | null): string | null {
  if (!reason) return null
  const why = FALLBACK_NOTES[reason] ?? "The AI couldn't answer this time."
  return `${why} Results are ranked by rating and votes instead.`
}

/** Ideas to get results when nothing matches (UI-10). */
export function emptyTips(prefs: UserPreferences): string[] {
  const tips = ['Try a nearby or larger neighborhood.']
  if (prefs.min_rating > 0) tips.push('Lower the minimum rating.')
  if (prefs.budget) tips.push("Choose 'Any budget' or a wider band.")
  if (prefs.cuisines.length > 0) tips.push('Remove a cuisine, or pick a more common one.')
  if (prefs.online_order !== null || prefs.book_table !== null) {
    tips.push("Set online ordering and table booking back to 'Any'.")
  }
  if (prefs.additional_preferences) {
    tips.push("Remove words like 'cafe' or 'buffet' from the extra preferences.")
  }
  return tips
}

// --- Form state ------------------------------------------------------------------------

export type TriState = 'any' | 'yes' | 'no'

export interface FormState {
  location: string
  budget: BudgetValue | null
  cuisines: string[]
  minRating: number
  extra: string
  onlineOrder: TriState
  bookTable: TriState
  topK: number
}

export const DEFAULT_FORM: FormState = {
  location: '',
  budget: null,
  cuisines: [],
  minRating: 3.5,
  extra: '',
  onlineOrder: 'any',
  bookTable: 'any',
  topK: 5,
}

function triToBool(value: TriState): boolean | null {
  return value === 'any' ? null : value === 'yes'
}

/** The POST /recommendations body. 'any' is sent as null ("don't care"). */
export function buildRequest(form: FormState): UserPreferences {
  return {
    location: form.location.trim(),
    budget: form.budget,
    cuisines: form.cuisines,
    min_rating: form.minRating,
    additional_preferences: form.extra.trim(),
    online_order: triToBool(form.onlineOrder),
    book_table: triToBool(form.bookTable),
    top_k: form.topK,
  }
}

/** Case-insensitive lookup of `value` in `options`; returns the canonical spelling. */
export function matchOption(options: string[], value: string): string | null {
  const wanted = value.trim().toLocaleLowerCase()
  if (!wanted) return null
  return options.find((option) => option.toLocaleLowerCase() === wanted) ?? null
}
