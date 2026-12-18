import { describe, expect, it } from 'vitest'
import {
  buildRequest,
  costText,
  DEFAULT_FORM,
  emptyTips,
  fallbackNote,
  formatInr,
  matchOption,
  ratingText,
  safeUrl,
  sourceLabel,
} from './format'

describe('formatInr', () => {
  it('uses Indian digit grouping', () => {
    expect(formatInr(800)).toBe('₹800')
    expect(formatInr(1200)).toBe('₹1,200')
    expect(formatInr(120000)).toBe('₹1,20,000')
    expect(formatInr(12345678)).toBe('₹1,23,45,678')
  })
})

describe('ratingText', () => {
  it('shows stars and votes', () => {
    expect(ratingText(4.25, 1520, false)).toBe('★ 4.3 · 1,520 votes')
    expect(ratingText(4, 1, false)).toBe('★ 4.0 · 1 vote')
  })
  it('explains a missing rating', () => {
    expect(ratingText(null, 0, true)).toBe('New, not yet rated')
    expect(ratingText(null, 0, false)).toBe('No rating yet')
  })
})

describe('card text', () => {
  it('formats cost and source', () => {
    expect(costText(1200)).toBe('₹1,200 for two')
    expect(costText(null)).toBe('Cost not listed')
    expect(sourceLabel(true)).toBe('AI-generated')
    expect(sourceLabel(false)).toBe('Ranked by rating')
  })
})

describe('safeUrl', () => {
  it('keeps https links only', () => {
    expect(safeUrl('https://www.zomato.com/bangalore/x')).toBe('https://www.zomato.com/bangalore/x')
    expect(safeUrl('http://example.com')).toBeNull()
    expect(safeUrl('javascript:alert(1)')).toBeNull()
    expect(safeUrl('not a url')).toBeNull()
    expect(safeUrl(null)).toBeNull()
  })
})

describe('fallbackNote', () => {
  it('explains known and unknown reasons', () => {
    expect(fallbackNote(null)).toBeNull()
    expect(fallbackNote('timeout')).toContain('took too long')
    expect(fallbackNote('something_new')).toContain("couldn't answer")
  })
})

describe('buildRequest', () => {
  it("sends 'any' as null and trims text", () => {
    const body = buildRequest({
      ...DEFAULT_FORM,
      location: '  Indiranagar ',
      extra: ' rooftop ',
      onlineOrder: 'yes',
      bookTable: 'no',
    })
    expect(body).toEqual({
      location: 'Indiranagar',
      budget: null,
      cuisines: [],
      min_rating: 3.5,
      additional_preferences: 'rooftop',
      online_order: true,
      book_table: false,
      top_k: 5,
    })
    expect(buildRequest(DEFAULT_FORM).online_order).toBeNull()
  })
})

describe('emptyTips', () => {
  it('follows the chosen filters', () => {
    const base = buildRequest({ ...DEFAULT_FORM, location: 'BTM', minRating: 0 })
    expect(emptyTips(base)).toHaveLength(1)
    const strict = buildRequest({
      ...DEFAULT_FORM,
      location: 'BTM',
      budget: 'low',
      cuisines: ['Thai'],
      onlineOrder: 'yes',
      extra: 'buffet',
    })
    expect(emptyTips(strict)).toHaveLength(6)
  })
})

describe('matchOption', () => {
  it('matches case-insensitively and returns the canonical spelling', () => {
    expect(matchOption(['North Indian', 'Thai'], 'north indian')).toBe('North Indian')
    expect(matchOption(['Thai'], 'Thia')).toBeNull()
    expect(matchOption(['Thai'], '  ')).toBeNull()
  })
})
