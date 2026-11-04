"""Draw TSP instances and tours with networkx and matplotlib."""
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def tour_graph(points, tour):
    """Directed networkx graph: one node per city (at its position), one edge per leg of the
    closed tour (none if the tour is empty). Edge attribute 'length' is the Euclidean leg length."""
    G = nx.DiGraph()
    for city, (x, y) in enumerate(points):
        G.add_node(city, pos=(float(x), float(y)))
    legs = zip(tour, list(tour[1:]) + [tour[0]]) if len(tour) else []
    for a, b in legs:
        G.add_edge(int(a), int(b), length=float(np.linalg.norm(points[a] - points[b])))
    return G


def plot_tour(points, tour, ax=None, title=None, color="tab:blue", show_lengths=False):
    """Draw cities and the closed tour on `ax`. The start city (0) is drawn in orange.

    tour is a sequence of city indices starting at 0, or None to draw the cities only
    (for example when the bits do not decode to a valid tour).
    """
    ax = ax or plt.gca()
    points = np.asarray(points)
    G = tour_graph(points, [] if tour is None else tour)
    pos = nx.get_node_attributes(G, "pos")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=["tab:orange"] + [color] * (len(points) - 1),
                           node_size=420)
    nx.draw_networkx_labels(G, pos, ax=ax, font_color="white", font_size=10)
    if tour is not None:
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=color, width=2, arrows=True,
                               arrowstyle="-|>", arrowsize=16, node_size=420,
                               connectionstyle="arc3,rad=0.08")
        if show_lengths:
            labels = {e: f"{d['length']:.2f}" for e, d in G.edges.items()}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_size=8,
                                         label_pos=0.35)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.axis("off")
    if title is not None:
        ax.set_title(title)
    return G
