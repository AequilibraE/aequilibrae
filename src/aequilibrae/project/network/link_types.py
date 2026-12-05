from string import ascii_letters
from typing import Any

from aequilibrae.project.project_table import _SELECT_ONE_SQL, NonSpatialProjectTable
from aequilibrae.utils.db_utils import NestedTransactionManager


class LinkTypes(NonSpatialProjectTable):
    """
    Access to the API resources to manipulate the link_types table in the network.

    Examples
    --------
    ```python
    >>> project = create_example(project_path)

    >>> link_types = project.tables.link_types

    # We can get a link type as an immutable record
    >>> default_type = link_types.get('y')

    # or by name
    >>> default_type = link_types.get_by_name('default')

    # and write changes explicitly
    >>> link_types.update('y', description='My own new description', lanes=3)

    # Creating a new link type is a single insert
    >>> link_types.insert(link_type_id='a', link_type='Arterial', lanes=3, lane_capacity=1100)
    'a'

    # Coordinate several writes with the project transaction
    >>> with project.transaction():
    ...     for lt in link_types:
    ...         link_types.update(lt.link_type_id, beta=1)

    >>> project.close()

    ```
    """

    name = "link_types"
    key = "link_type_id"
    record_name = "LinkTypeRecord"

    def __init__(self, connection: NestedTransactionManager) -> None:
        super().__init__(connection)
        self._select_by_name_sql = _SELECT_ONE_SQL.format(table=self.name, key="link_type", columns="*")

    def get_by_name(self, link_type: str) -> Any:
        """Get a link-type record by its descriptive name.

        Parameters
        ----------
        link_type : str
            Descriptive link-type name.

        Returns
        -------
        link type : Any
            Generated frozen link-type record.
        """
        self._refresh_record_type()
        row = self._connection._connection.execute(self._select_by_name_sql, [link_type]).fetchone()
        if row is None:
            raise ValueError(f"Link type {link_type} does not exist in the model")
        return self._build_record(row)

    def available_ids(self, full_list: list[str] | None = None) -> list[str]:
        """
        Get a list of IDs that are not used in the provided list.

        Parameters
        ----------
        full_list : list[str], optional
            Full list of IDs, defaults to ``string.ascii_letters``

        Returns
        -------
        unused : list[str]
            Sub set of IDs that are not used..
        """

        if full_list is None:
            full_list = list(ascii_letters)

        if len(full_list) == 0:
            return []

        values = ",".join("(?)" for _ in full_list)

        return [
            row[0]
            for row in self._connection._connection.execute(
                self._non_existant_id_sql.format(values=values), full_list
            ).fetchall()
        ]
