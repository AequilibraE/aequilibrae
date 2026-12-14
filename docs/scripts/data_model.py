"""Write the data model pages under docs/concepts/project/data-model from the SQL table specifications."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from aequilibrae import Project
from aequilibrae.project.database_connection import database_connection

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "src" / "aequilibrae" / "project" / "database_specification"
OUT = ROOT / "docs" / "concepts" / "project" / "data-model"

CONVENTIONS = """## Conventions

A few conventions have been adopted in the definition of the data model:

- Geometry field is always called **geometry**
- Projection is 4326 (WGS84)
- Tables are all in all lower case

"""

PAGES = {
    "network": (
        "Project database data model",
        "The structure of the tables in `project_database.sqlite`.",
        """The data model presented in this page pertains only to the structure of AequilibraE's
`project_database.sqlite` and general information about the usefulness of specific fields, especially on the
interdependency between tables. The role of each table is discussed in [Project database](../project-database.qmd).

"""
        + CONVENTIONS,
    ),
    "results": (
        "Results database data model",
        "The structure of the metadata table in `results_database.sqlite`.",
        """The data model presented in this page describes the metadata table in `results_database.sqlite`. The same
database stores the result data tables referenced by its `table_name` column.

""",
    ),
    "transit": (
        "Public transport data model",
        "The structure of the tables in `public_transport.sqlite`.",
        """AequilibraE's transit module has been updated in version 0.9.0 and more details on the
**public_transport.sqlite** are discussed on a nearly *per-table* basis below. We recommend understanding the role
of each table before setting an AequilibraE model you intend to use.

Create the public transport database with `project.scenario.create_transit_database()` if it does not already exist,
then access its gateway through `project.transit`. Creating the database can take a little while.

The data model presented in this page pertains only to the structure of AequilibraE's `public_transport` database and
general information about the usefulness of specific fields, especially on the interdependency between tables. Please
notice that some tables are homonyms to the ones existing in the **project_database.sqlite**, but their contents are
related to the public transport graph building and assignment processes.

"""
        + CONVENTIONS,
    ),
}


def table_section(conn, folder, table):
    sql = (SPEC / folder / "tables" / f"{table}.sql").read_text().splitlines()
    description = "\n".join(line[3:].strip() for line in sql if line.startswith("--@"))
    code = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in sql if not line.lstrip().startswith("--"))).strip()

    rows, has_pk = [], False
    for _, name, dtype, notnull, default, pk in conn.execute(f"pragma table_info({table})").fetchall():
        key = " (PK)" if pk else ""
        has_pk = has_pk or bool(pk)
        default = f"`{default}`" if default is not None else ""
        rows.append(f"| `{name}`{key} | {dtype} | {'NO' if notnull else 'YES'} | {default} |")

    return (
        f"## {table} {{#{table}}}\n\n{description}\n\n"
        "| Field | Type | NULL allowed | Default value |\n|:--|:--|:--|:--|\n" + "\n".join(rows) + "\n\n"
        + ("PK: primary key.\n\n" if has_pk else "")
        + f'::: {{.callout-note collapse="true" title="SQL"}}\n```sql\n{code}\n```\n:::\n\n'
    )


with TemporaryDirectory() as tmp:
    project = Project.create(Path(tmp) / "project")
    project.scenario.create_transit_database()
    project.results_connection  # creates results_database.sqlite
    OUT.mkdir(parents=True, exist_ok=True)

    for folder, (title, description, intro) in PAGES.items():
        conn = database_connection(db_type=folder, project_path=str(project.project_base_path))
        tables = (SPEC / folder / "tables" / "table_list.txt").read_text().split()
        text = f'---\ntitle: "{title}"\ndescription: "{description}"\n---\n\n{intro}'
        text += "".join(table_section(conn, folder, t) for t in sorted(tables) if t != "migrations")
        (OUT / f"{folder}.qmd").write_text(text.rstrip() + "\n", encoding="utf-8")
        conn.close()
    project.close()
