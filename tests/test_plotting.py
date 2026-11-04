import matplotlib

matplotlib.use("Agg")                      # draw without a display
import matplotlib.pyplot as plt
import numpy as np

from nqs import qubo
from nqs.plotting import plot_tour, tour_graph


def test_tour_graph_has_one_edge_per_leg_and_the_right_total_length():
    points, D = qubo.random_instance(5, 0)
    tour, length = qubo.brute_force_tour(D)
    G = tour_graph(points, tour)
    assert G.number_of_nodes() == 5
    assert G.number_of_edges() == 5
    assert all(G.in_degree(c) == 1 and G.out_degree(c) == 1 for c in G)       # a single cycle
    assert np.isclose(sum(d["length"] for *_, d in G.edges(data=True)), length)


def test_plot_tour_draws_a_tour_and_the_no_tour_case():
    points, D = qubo.random_instance(4, 1)
    tour, _ = qubo.brute_force_tour(D)
    fig, axes = plt.subplots(1, 2)
    G = plot_tour(points, tour, axes[0], title="tour", show_lengths=True)
    assert G.number_of_edges() == 4
    G_none = plot_tour(points, None, axes[1], title="invalid")
    assert G_none.number_of_edges() == 0 and G_none.number_of_nodes() == 4
    plt.close(fig)
