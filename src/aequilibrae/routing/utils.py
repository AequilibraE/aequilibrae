import numpy as np
import pandas as pd

from aequilibrae.routing.cython.turns import turn_table


def list_turns(
    links: pd.DataFrame,
    turn_restrictions: pd.DataFrame | None = None,
    *,
    lonlat: pd.DataFrame | None = None,
    allow_uturns: bool = False,
) -> pd.DataFrame:
    """List every turn between directed links that is not prohibited.

    Turn restrictions follow the ``turn_restrictions`` table: a missing or infinite ``penalty`` bans
    ``from_node -> via_node -> to_node``. Modes are not filtered, so pass links and restrictions for one mode.
    U-turns (``from_node == to_node``) are only listed with ``allow_uturns`` or a finite penalty, as in routing.

    With ``lonlat`` (``lon`` and ``lat`` indexed by node, as in ``Network``), ``turn_angle`` holds the planar angle
    between the straight lines of both links, left turns positive, and ``turn_type`` classifies it.
    """
    direction = links["direction"].to_numpy()
    ab, ba = direction >= 0, direction <= 0
    a_node = links["a_node"].to_numpy(dtype=np.int64)
    b_node = links["b_node"].to_numpy(dtype=np.int64)
    link_id = links["link_id"].to_numpy(dtype=np.int64)

    arcs = ab.sum() + ba.sum()
    codes, nodes = pd.factorize(np.concatenate([a_node[ab], b_node[ba], b_node[ab], a_node[ba]]))
    codes = codes.astype(np.int64, copy=False)
    tails, heads = codes[:arcs], codes[arcs:]
    index = pd.Index(nodes)

    headings = np.empty(0)
    if lonlat is not None:
        x, y = lonlat.reindex(nodes)[["lon", "lat"]].to_numpy(dtype=np.float64).T
        headings = np.degrees(np.arctan2(y[heads] - y[tails], x[heads] - x[tails]))

    if turn_restrictions is None:
        turn_restrictions = pd.DataFrame(columns=["from_node", "via_node", "to_node", "penalty"])

    columns = turn_table(
        tails,
        heads,
        np.concatenate([link_id[ab], link_id[ba]]),
        np.repeat(np.array([1, -1], dtype=np.int8), [ab.sum(), ba.sum()]),
        nodes.astype(np.int64, copy=False),
        *(
            index.get_indexer(turn_restrictions[column].to_numpy()).astype(np.int64, copy=False)
            for column in ("from_node", "via_node", "to_node")
        ),
        (~np.isfinite(turn_restrictions["penalty"].to_numpy(dtype=np.float64, na_value=np.nan))).astype(np.uint8),
        headings,
        allow_uturns,
    )
    names = ["from_link_id", "from_direction", "to_link_id", "to_direction", "from_node", "via_node", "to_node"]
    turns = pd.DataFrame(dict(zip([*names, "turn_angle"][: len(columns)], columns, strict=True)))

    if lonlat is not None:
        angle = turns["turn_angle"].to_numpy()
        conditions = [np.isnan(angle), np.abs(angle) >= 150.0, angle > 30.0, angle < -30.0]
        turn_type = np.select(conditions, [-1, 3, 1, 2], default=0)
        turns["turn_type"] = pd.Categorical.from_codes(turn_type, ["through", "left", "right", "u_turn"])
    return turns
