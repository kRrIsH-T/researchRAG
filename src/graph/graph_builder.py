from __future__ import annotations

import networkx as nx

from src.graph.concept_extractor import Triple


class KnowledgeGraph:
    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()

    def add_triples(self, triples: list[Triple]) -> None:
        for t in triples:
            # Nodes
            for node in (t.subject, t.obj):
                if node not in self._graph:
                    self._graph.add_node(node, label=node, papers=set())
                self._graph.nodes[node]["papers"].add(t.arxiv_id)

            # Edge (accumulate weight and chunk provenance)
            if self._graph.has_edge(t.subject, t.obj):
                edge = self._graph[t.subject][t.obj]
                edge["weight"] += 1
                edge["chunk_ids"].append(t.chunk_id)
            else:
                self._graph.add_edge(
                    t.subject,
                    t.obj,
                    predicate=t.predicate,
                    weight=1,
                    chunk_ids=[t.chunk_id],
                )

    def get_subgraph(self, arxiv_id: str) -> "KnowledgeGraph":
        nodes = [
            n for n, data in self._graph.nodes(data=True)
            if arxiv_id in data.get("papers", set())
        ]
        sub = KnowledgeGraph()
        sub._graph = self._graph.subgraph(nodes).copy()
        return sub

    def get_graph(self) -> nx.DiGraph:
        return self._graph

    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    def edge_count(self) -> int:
        return self._graph.number_of_edges()
