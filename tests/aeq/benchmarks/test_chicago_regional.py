"""Chicago Regional TNTP validation."""

import numpy as np
import pytest

from .conftest import (
    METHODS,
    make_assignment,
    run_validation,
)

MODEL_STUB = "ChicagoRegional"
SET_COUNTS = (0, 1, 4, 8, 16)
LINKS_PER_SET = (1, 4, 16)


@pytest.fixture(scope="module")
def model_stub():
    return MODEL_STUB


@pytest.fixture(scope="module")
def model_folder(tntp_root):
    return tntp_root / "chicago-regional"


def chicago_select_links(graph, set_count, links_per_set=1):
    # Sample distinct compact links with a fixed seed. Larger cases reuse the smaller cases' links.
    links = graph.graph.loc[graph.graph["__compressed_id__"] < graph.compact_num_links]
    links = links.drop_duplicates("__compressed_id__")

    candidates = list(links[["link_id", "direction"]].itertuples(index=False, name=None))
    sample = np.random.default_rng(902).choice(
        len(candidates), size=(max(SET_COUNTS), max(LINKS_PER_SET)), replace=False
    )

    return {
        f"set_{set_id}": [candidates[index] for index in indices]
        for set_id, indices in enumerate(sample[:set_count, :links_per_set], start=1)
    }


@pytest.mark.parametrize("algorithm", METHODS)
@pytest.mark.parametrize("set_count", [0, 4], ids=["no-select-link", "4-select-link-sets"])
def test_chicago_regional(benchmark, tntp_graph, tntp_matrix, tntp_reference, algorithm, model_stub, set_count):
    select_links = chicago_select_links(tntp_graph, set_count) if set_count else None
    run_validation(
        benchmark,
        tntp_graph,
        tntp_matrix,
        tntp_reference,
        model_stub,
        algorithm,
        select_links=select_links,
    )


@pytest.mark.parametrize(
    ("set_count", "links_per_set"),
    [pytest.param(count, 1, id=f"{count}-sets") for count in SET_COUNTS]
    + [pytest.param(4, size, id=f"4-sets-{size}-links-each") for size in LINKS_PER_SET if size > 1],
)
def test_chicago_regional_select_link_scaling(benchmark, tntp_graph, tntp_matrix, set_count, links_per_set):
    select_links = chicago_select_links(tntp_graph, set_count, links_per_set) if set_count else None

    def run_assignment():
        assignment = make_assignment(tntp_graph, tntp_matrix, "bfw", select_links=select_links)
        assignment.execute()

    benchmark(run_assignment)
