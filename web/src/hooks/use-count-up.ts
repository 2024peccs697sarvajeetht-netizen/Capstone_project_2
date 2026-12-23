import { useEffect, useState } from "react"

/** Counts from 0 up to `target` over `ms` when the target arrives; respects reduced-motion settings. */
export function useCountUp(target: number | undefined, ms = 1200): number {
  const [v, setV] = useState(0)
  useEffect(() => {
    if (target === undefined) return
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setV(target)
      return
    }
    let raf = 0
    const t0 = performance.now()
    const tick = (t: number) => {
      const k = Math.min(1, (t - t0) / ms)
      setV(target * (1 - Math.pow(1 - k, 3)))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [target, ms])
  return v
}
