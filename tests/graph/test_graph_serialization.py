import numpy as np
from energnn.graph.graph import Graph
from energnn.graph.backend import NumpyBackend
from energnn.graph.hyper_edge_set import HyperEdgeSet


def test_graph_json_npz_roundtrip(tmp_path):
    backend = NumpyBackend()
    hes = HyperEdgeSet.from_dict(
        port_dict={"source": np.array([0, 1]), "target": np.array([1, 0])},
        feature_dict={"weight": np.array([1.5, 2.5])},
        backend=backend,
    )
    graph = Graph.from_dict(
        hyper_edge_set_dict={"edge": hes},
        n_addresses=2,
        backend=backend,
    )

    path = tmp_path / "graph.json"
    graph.to_file(path)
    loaded = Graph.from_file(path)

    assert path.exists()
    assert path.with_suffix(".npz").exists()
    assert loaded.hyper_edge_sets["edge"].feature_names == hes.feature_names
    np.testing.assert_array_equal(
        loaded.non_fictitious_addresses, graph.non_fictitious_addresses
    )

    for name, original in graph.hyper_edge_sets.items():
        restored = loaded.hyper_edge_sets[name]
        np.testing.assert_array_equal(original.feature_array, restored.feature_array)

        for port in original.port_dict:
            np.testing.assert_array_equal(
                original.port_dict[port], restored.port_dict[port]
            )