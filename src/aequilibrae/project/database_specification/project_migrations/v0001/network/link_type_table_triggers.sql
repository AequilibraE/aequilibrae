-- Prevents changing a link_type used by a link
CREATE TRIGGER aequilibrae_link_type_keep_if_in_use_updating BEFORE UPDATE OF link_type ON "link_types"
WHEN
    EXISTS (SELECT 1 FROM links WHERE old.link_type = link_type)
BEGIN
    SELECT RAISE(ABORT, 'Link_type is in use on your network. Cannot change it');
END;

--#
-- Prevents removing a link_type used by a link
CREATE TRIGGER aequilibrae_link_type_keep_if_in_use_deleting BEFORE DELETE ON "link_types"
WHEN
    EXISTS (SELECT 1 FROM links WHERE old.link_type = link_type)
BEGIN
    SELECT RAISE(ABORT, 'Link_type is in use on your network. Cannot change it');
END;

--#
-- Ensures an altered link references an existing link_type
CREATE TRIGGER aequilibrae_link_type_on_links_update BEFORE UPDATE OF 'link_type' ON links
WHEN
    NOT EXISTS (SELECT 1 FROM link_types WHERE new.link_type = link_type)
BEGIN
    SELECT RAISE(ABORT, 'Link_type need to exist in the link_types table in order to be used');
END;

--#
-- Ensures an added link references an existing link_type
CREATE TRIGGER aequilibrae_link_type_on_links_insert BEFORE INSERT ON links
WHEN
    NOT EXISTS (SELECT 1 FROM link_types WHERE new.link_type = link_type)
BEGIN
    SELECT RAISE(ABORT, 'Link_type need to exist in the link_types table in order to be used');
END;

--#
-- Keeps the list of link_types at a node up-to-date when we change the a_node for a link
CREATE TRIGGER aequilibrae_link_type_on_nodes_table_update_links_a_node AFTER UPDATE of a_node ON links
BEGIN
    UPDATE nodes
        SET link_types = (SELECT GROUP_CONCAT(link_type_id, '')
                          FROM link_types
                          WHERE instr((SELECT GROUP_CONCAT(link_types.link_type_id, '')
                                       FROM links
                                       INNER JOIN link_types ON links.link_type=link_types.link_type
                                       WHERE (links.a_node = new.a_node) OR (links.b_node = new.a_node)
                                       ), link_type_id) > 0)
        WHERE nodes.node_id=new.a_node;

    UPDATE nodes
        SET link_types = (SELECT GROUP_CONCAT(link_type_id, '')
                          FROM link_types
                          WHERE instr((SELECT GROUP_CONCAT(link_types.link_type_id, '')
                                       FROM links
                                       INNER JOIN link_types ON links.link_type=link_types.link_type
                                       WHERE (links.a_node = old.a_node) OR (links.b_node = old.a_node)
                                       ), link_type_id) > 0)
        WHERE nodes.node_id=old.a_node AND old.a_node IS NOT new.a_node;
END;

--#
-- Keeps the list of link_types at a node up-to-date when we change the b_node for a link
CREATE TRIGGER aequilibrae_link_type_on_nodes_table_update_links_b_node AFTER UPDATE of b_node ON links
BEGIN
UPDATE nodes
    SET link_types = (SELECT GROUP_CONCAT(link_type_id, '')
                      FROM link_types
                      WHERE instr((SELECT GROUP_CONCAT(link_types.link_type_id, '')
                                   FROM links
                                   INNER JOIN link_types ON links.link_type=link_types.link_type
                                   WHERE (links.a_node = new.b_node) OR (links.b_node = new.b_node)
                                   ), link_type_id) > 0)
    WHERE nodes.node_id=new.b_node;

UPDATE nodes
    SET link_types = (SELECT GROUP_CONCAT(link_type_id, '')
                      FROM link_types WHERE instr((SELECT GROUP_CONCAT(link_types.link_type_id, '')
                                                   FROM links
                                                   INNER JOIN link_types ON links.link_type=link_types.link_type
                                                   WHERE (links.a_node = old.b_node) OR (links.b_node = old.b_node)
                                                   ), link_type_id) > 0)
    WHERE nodes.node_id=old.b_node AND old.b_node IS NOT new.b_node;
END;
