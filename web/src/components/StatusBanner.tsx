import type { ReactNode } from 'react'

export type BannerTone = 'info' | 'warning' | 'error'

interface Props {
  tone: BannerTone
  title?: string
  children?: ReactNode
  action?: ReactNode
}

const ICONS: Record<BannerTone, string> = { info: 'ℹ️', warning: '⚠️', error: '⛔' }

/** Relaxations, fallback notes, errors and the rate-limit notice. */
export function StatusBanner({ tone, title, children, action }: Props) {
  return (
    <div className={`banner banner--${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      <span className="banner__icon" aria-hidden="true">
        {ICONS[tone]}
      </span>
      <div className="banner__body">
        {title && <p className="banner__title">{title}</p>}
        {children}
        {action && <div className="banner__action">{action}</div>}
      </div>
    </div>
  )
}
