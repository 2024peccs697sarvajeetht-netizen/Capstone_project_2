// Shared layout classes for the one-page site, so every section is laid out and titled the same way.
export const section = {
  wrap: "scroll-mt-16 border-b py-16 md:py-24",
  inner: "mx-auto flex max-w-6xl flex-col gap-8 px-4 md:px-6",
  eyebrow: "text-sm font-medium text-muted-foreground",
  title: "font-heading text-3xl font-semibold tracking-tight text-balance md:text-4xl",
  lead: "max-w-3xl text-base text-pretty text-muted-foreground md:text-lg",
}

export const NAV = [
  { id: "problem", label: "Problem" },
  { id: "how", label: "How it works" },
  { id: "risk", label: "Risk check" },
  { id: "planner", label: "Planner" },
  { id: "disruption", label: "Disruption" },
  { id: "results", label: "Results" },
  { id: "data", label: "Data & team" },
] as const
