import { useEffect, useRef } from "react"

import { ScrollArea } from "@/components/ui/scroll-area"

/** Streaming log lines (e.g. retraining output), kept scrolled to the newest line. */
export function LiveLog({ lines, empty = "Nothing yet." }: { lines: string[]; empty?: string }) {
  const content = useRef<HTMLPreElement>(null)
  // Scroll only the log's own viewport. scrollIntoView would scroll the whole page to the log on first render.
  useEffect(() => {
    if (!lines.length) return
    const viewport = content.current?.closest<HTMLElement>("[data-slot=scroll-area-viewport]")
    if (viewport) viewport.scrollTop = viewport.scrollHeight
  }, [lines.length])
  return (
    <ScrollArea className="h-64 rounded-lg border bg-muted/40">
      <pre ref={content} className="p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap">
        {lines.length ? lines.join("\n") : <span className="text-muted-foreground">{empty}</span>}
      </pre>
    </ScrollArea>
  )
}
