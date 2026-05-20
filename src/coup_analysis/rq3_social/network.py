"""Network analysis — weighted directed graphs of agent interactions."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from coup_analysis.utils.helpers import setup_logging

logger = setup_logging(__name__)


def build_interaction_graph(
    interactions: pd.DataFrame, interaction_type: str | None = None
) -> nx.DiGraph:
    """Build a weighted directed graph from interaction records.

    Parameters
    ----------
    interactions : pd.DataFrame
        Interaction-level DataFrame with columns: actor, target,
        interaction_type.
    interaction_type : str, optional
        If provided, filter to this type only (e.g., "challenge").

    Returns
    -------
    nx.DiGraph
        Nodes are agents, edges weighted by interaction count.
    """
    df = interactions.copy()
    if interaction_type:
        df = df[df["interaction_type"] == interaction_type]

    if df.empty:
        logger.warning("No interactions of type '%s' found.", interaction_type)
        return nx.DiGraph()

    G = nx.DiGraph()

    for (actor, target), count in df.groupby(["actor", "target"]).size().items():
        G.add_edge(actor, target, weight=count)

    logger.info(
        "Interaction graph (%s): %d nodes, %d edges",
        interaction_type or "all",
        G.number_of_nodes(),
        G.number_of_edges(),
    )
    return G


def build_all_subgraphs(interactions: pd.DataFrame) -> dict[str, nx.DiGraph]:
    """Build separate directed sub-graphs per interaction type.

    Returns a dict mapping interaction type → DiGraph.
    """
    types = interactions["interaction_type"].unique()
    subgraphs: dict[str, nx.DiGraph] = {}
    for itype in types:
        subgraphs[str(itype)] = build_interaction_graph(interactions, interaction_type=itype)
    return subgraphs


def compute_node_metrics(G: nx.DiGraph) -> pd.DataFrame:
    """Compute node-level centrality metrics for a directed graph.

    Returns a DataFrame with columns: node, in_degree, out_degree,
    betweenness_centrality, closeness_centrality.
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    nodes = sorted(G.nodes())
    bc = nx.betweenness_centrality(G)
    cc = nx.closeness_centrality(G)

    rows = []
    for node in nodes:
        rows.append(
            {
                "node": node,
                "in_degree": G.in_degree(node),
                "out_degree": G.out_degree(node),
                "in_degree_weighted": G.in_degree(node, weight="weight"),
                "out_degree_weighted": G.out_degree(node, weight="weight"),
                "betweenness_centrality": round(bc.get(node, 0.0), 4),
                "closeness_centrality": round(cc.get(node, 0.0), 4),
            }
        )

    df = pd.DataFrame(rows).sort_values("node").reset_index(drop=True)
    logger.info("Node metrics computed for %d nodes", len(df))
    return df