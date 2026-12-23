const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 })
const compactUsd = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  notation: "compact",
  maximumFractionDigits: 2,
})
const num = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 })

export const fmt = {
  usd: (v: number) => usd.format(v),
  usdCompact: (v: number) => compactUsd.format(v),
  num: (v: number) => num.format(v),
  pct: (v: number, digits = 1) => `${v.toFixed(digits)}%`,
  /** a 0-1 share as a percentage */
  share: (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`,
  signed: (v: number, f: (n: number) => string) => (v > 0 ? "+" : v < 0 ? "−" : "") + f(Math.abs(v)),
}

/** 'HYD -road-> MAA -sea-> DAR' -> [{hub:'HYD'}, {mode:'road'}, {hub:'MAA'}, ...] */
export function routeParts(label: string): { hub?: string; mode?: string }[] {
  return label.split(" ").map((p, i) => (i % 2 === 0 ? { hub: p } : { mode: p.replace(/^-|->$/g, "") }))
}
