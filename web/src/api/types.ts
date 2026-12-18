// Mirrors the API's Pydantic models (api/main.py, recommender/models.py).
// Keep these in step when the backend models change.

export type BudgetValue = 'low' | 'medium' | 'high'

export interface BudgetOption {
  value: BudgetValue
  label: string // e.g. "medium (₹501–₹1,500)"
  min_cost: number | null
  max_cost: number | null
}

/** GET /meta */
export interface Meta {
  locations: string[]
  cuisines: string[]
  rest_types: string[]
  budgets: BudgetOption[]
  max_top_k: number
  max_cuisines: number
  max_additional_preferences_chars: number
  snapshot_note: string | null
  dataset_version: string | null
}

/** POST /recommendations body. `null` means "don't care". */
export interface UserPreferences {
  location: string
  budget: BudgetValue | null
  cuisines: string[]
  min_rating: number
  additional_preferences: string
  online_order: boolean | null
  book_table: boolean | null
  top_k: number
}

export interface Recommendation {
  rank: number
  restaurant_id: string
  name: string
  cuisines: string[]
  rating: number | null // null: not rated yet (see is_new)
  is_new: boolean
  votes: number
  cost_for_two: number | null // ₹ for two
  location: string
  rest_type: string | null
  url: string | null
  explanation: string // written by the LLM, or a template when ai_generated is false
  ai_generated: boolean
  preference_match: string[]
}

/** POST /recommendations answer */
export interface RecommendationResponse {
  recommendations: Recommendation[]
  summary: string | null
  relaxations: string[]
  message: string | null
  candidate_count: number
  model: string | null
  fallback_reason: string | null
  prompt_version: string | null
  cached: boolean
}
