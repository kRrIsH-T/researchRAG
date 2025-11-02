from __future__ import annotations

from pathlib import Path

from pyvis.network import Network

from src.graph.graph_builder import KnowledgeGraph

_NODE_COLORS = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
    "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
]


def get_physics_options() -> dict:
    return {
        "physics": {
            "enabled": True,
            "barnesHut": {
                "gravitationalConstant": -8000,
                "springLength": 120,
                "springConstant": 0.04,
                "damping": 0.09,
            },
            "stabilization": {"iterations": 150},
        }
    }


def export_to_html(
    kg: KnowledgeGraph,
    arxiv_id: str,
    output_path: Path | None = None,
    height: str = "800px",
    bgcolor: str = "#1a1a2e",
) -> str:
    sub = kg.get_subgraph(arxiv_id)
    g = sub.get_graph()

    net = Network(height=height, width="100%", bgcolor=bgcolor, font_color="#ffffff", directed=True)
    net.set_options(str(get_physics_options()).replace("'", '"'))

    # Assign colors per paper
    paper_set = set()
    for _, data in g.nodes(data=True):
        paper_set.update(data.get("papers", set()))
    paper_colors = {pid: _NODE_COLORS[i % len(_NODE_COLORS)] for i, pid in enumerate(sorted(paper_set))}

    max_degree = max((g.degree(n) for n in g.nodes), default=1)

    for node, data in g.nodes(data=True):
        papers = data.get("papers", set())
        color = paper_colors.get(next(iter(papers), ""), "#888888")
        degree = g.degree(node)
        size = 10 + 30 * (degree / max(max_degree, 1))
        net.add_node(node, label=node, color=color, size=size, title=f"Papers: {', '.join(sorted(papers))}")

    for src, dst, edata in g.edges(data=True):
        net.add_edge(
            src,
            dst,
            label=edata.get("predicate", ""),
            width=1 + edata.get("weight", 1),
            title=f"weight: {edata.get('weight', 1)}",
        )

    html = net.generate_html(name=f"graph_{arxiv_id}")

    if output_path:
        Path(output_path).write_text(html, encoding="utf-8")

    return html


def export_graph_to_html(
    kg: KnowledgeGraph,
    output_path: Path | None = None,
    height: str = "800px",
    bgcolor: str = "#1a1a2e",
    name: str = "graph",
) -> str:
    """Render the full KnowledgeGraph (all papers) to HTML.

    Unlike export_to_html, this does not filter to a single paper — useful when
    several papers are combined into one cross-paper concept graph.
    """
    g = kg.get_graph()

    net = Network(height=height, width="100%", bgcolor=bgcolor, font_color="#ffffff", directed=True)
    net.set_options(str(get_physics_options()).replace("'", '"'))

    paper_set = set()
    for _, data in g.nodes(data=True):
        paper_set.update(data.get("papers", set()))
    paper_colors = {pid: _NODE_COLORS[i % len(_NODE_COLORS)] for i, pid in enumerate(sorted(paper_set))}

    max_degree = max((g.degree(n) for n in g.nodes), default=1)

    for node, data in g.nodes(data=True):
        papers = data.get("papers", set())
        color = paper_colors.get(next(iter(papers), ""), "#888888")
        degree = g.degree(node)
        size = 10 + 30 * (degree / max(max_degree, 1))
        net.add_node(node, label=node, color=color, size=size, title=f"Papers: {', '.join(sorted(papers))}")

    for src, dst, edata in g.edges(data=True):
        net.add_edge(
            src,
            dst,
            label=edata.get("predicate", ""),
            width=1 + edata.get("weight", 1),
            title=f"weight: {edata.get('weight', 1)}",
        )

    html = net.generate_html(name=f"{name}.html")

    if output_path:
        Path(output_path).write_text(html, encoding="utf-8")

    return html
