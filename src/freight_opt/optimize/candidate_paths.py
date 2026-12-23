"""Candidate routes for one origin -> destination pair.

A route is a list of legs, e.g. HYD -road-> MAA -sea-> DAR -road-> LUN.
We list every simple route up to `max_legs` legs, then keep the k cheapest, the k fastest and the
lowest-CO2 one. The solver then picks one route per shipment from this short list.
Owner: Member 2 (Network & optimization).
"""
from dataclasses import dataclass, field

import networkx as nx

from freight_opt.config import load_config


@dataclass
class Route:
    legs: list            # [(from_hub, to_hub, mode), ...]
    days: float
    usd_per_kg: float
    co2_kg_per_kg: float
    leg_start_days: list = field(default_factory=list)   # days after departure when each leg starts

    @property
    def modes(self) -> list:
        return [m for _, _, m in self.legs]

    @property
    def label(self) -> str:
        parts = [self.legs[0][0]]
        for _, to, mode in self.legs:
            parts.append(f"-{mode}-> {to}")
        return " ".join(parts)

    @property
    def main_mode(self) -> str:
        """The long-haul mode: air beats sea beats rail beats road, whichever the route contains."""
        for m in ("air", "sea", "rail", "road"):
            if m in self.modes:
                return m
        return "road"


def _sensible(modes: list) -> bool:
    long_haul = [i for i, m in enumerate(modes) if m in ("air", "sea")]
    if len(long_haul) != 1:
        return False
    i = long_haul[0]
    return i <= 1 and len(modes) - i - 1 <= 1


def route_from_edges(graph: nx.MultiDiGraph, edge_path) -> Route:
    transfer = load_config()["modes"]["transfer"]
    days = usd = co2 = 0.0
    starts, legs, prev_mode = [], [], None
    for u, v, mode in edge_path:
        e = graph.edges[u, v, mode]
        if prev_mode is not None and mode != prev_mode:  # switching mode at a hub costs time and money
            days += transfer["days"]
            usd += transfer["usd_per_kg"]
        starts.append(days)
        days += e["base_days"]
        usd += e["usd_per_kg"]
        co2 += e["co2_kg_per_kg"]
        legs.append((u, v, mode))
        prev_mode = mode
    return Route(legs, days, usd, co2, starts)


def candidate_routes(graph: nx.MultiDiGraph, origin: str, destination: str,
                     k: int | None = None, max_legs: int | None = None) -> list[Route]:
    opt = load_config()["optimizer"]
    k = k or opt["k_paths"]
    max_legs = max_legs or opt["max_legs"]
    if origin not in graph or destination not in graph:
        return []
    routes = [route_from_edges(graph, p)
              for p in nx.all_simple_edge_paths(graph, origin, destination, cutoff=max_legs)]
    # Realistic shapes only: one long-haul leg (air or sea) with at most one road/rail leg on each side.
    # This drops zig-zags like Mumbai -road-> Hyderabad -road-> Chennai -sea-> ... when Mumbai has a port.
    sensible = [r for r in routes if _sensible(r.modes)]
    routes = sensible or routes  # pairs with no such route (e.g. purely domestic) keep everything
    if not routes:
        return []

    keep = {}
    for r in sorted(routes, key=lambda r: r.usd_per_kg)[:k]:
        keep[r.label] = r
    for r in sorted(routes, key=lambda r: r.days)[:k]:
        keep[r.label] = r
    best_co2 = min(routes, key=lambda r: r.co2_kg_per_kg)
    keep[best_co2.label] = best_co2
    # make sure each long-haul mode that exists is represented by its cheapest route
    for mode in ("air", "sea"):
        with_mode = [r for r in routes if r.main_mode == mode]
        if with_mode:
            r = min(with_mode, key=lambda r: r.usd_per_kg)
            keep[r.label] = r
    return list(keep.values())
