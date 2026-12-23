"""Build data/processed/nodes.csv and edges.csv (the multimodal network).

Run:  uv run python scripts/build_network.py
Owner: Member 2 (Network & optimization).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freight_opt.config import path  # noqa: E402
from freight_opt.network.build_graph import build_edges, build_nodes  # noqa: E402
from freight_opt.network.geometry import build_geometry  # noqa: E402


def main() -> None:
    out = path("processed")
    nodes = build_nodes()
    nodes.to_csv(out / "nodes.csv", index=False)
    print(f"nodes.csv  {len(nodes)} hubs")

    edges = build_edges(nodes)
    edges.to_csv(out / "edges.csv", index=False)
    print(f"edges.csv  {len(edges)} lanes")
    print(edges.groupby("mode").agg(lanes=("mode", "size"), median_km=("distance_km", "median"),
                                    median_days=("base_days", "median"),
                                    median_usd_per_kg=("usd_per_kg", "median")).round(2))
    geometry = build_geometry(nodes, edges)
    (out / "edge_geometry.json").write_text(json.dumps(geometry))
    print(f"edge_geometry.json  {len(geometry)} lanes, {sum(len(v) for v in geometry.values()):,} map points")
    print("road distance source:", edges.loc[edges["mode"] == "road", "distance_source"].value_counts().to_dict())


if __name__ == "__main__":
    main()
