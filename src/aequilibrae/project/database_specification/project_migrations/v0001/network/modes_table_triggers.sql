-- Prevents changing a mode used by a link
CREATE TRIGGER aequilibrae_mode_keep_if_in_use_updating BEFORE UPDATE OF mode_id ON "modes"
WHEN
    exists (select 1 from links where instr(modes, old.mode_id) > 0)
BEGIN
    SELECT RAISE(ABORT, 'Mode in use on your network. Cannot change it');
END;

--#
-- Prevents removing a mode used by a link
CREATE TRIGGER aequilibrae_mode_keep_if_in_use_deleting BEFORE DELETE ON "modes"
WHEN
    exists (select 1 from links where instr(modes, old.mode_id) > 0)
BEGIN
    SELECT RAISE(ABORT, 'Mode in use on your network. Cannot change it');
END;

--#
-- Keeps the list of modes at a node up-to-date when we change the links' a_node
CREATE TRIGGER aequilibrae_modes_on_nodes_table_update_a_node after update of a_node on links
begin

-- We update the modes for the node ID that just received a new link starting at it
update nodes
    set modes = (select GROUP_CONCAT(mode_id, '') from modes
                 where instr((select GROUP_CONCAT(modes, '')
                 from links
                 where (links.a_node = new.a_node) or (links.b_node = new.a_node)), mode_id) > 0)
    where nodes.node_id=new.a_node;

-- We update the modes for the node ID that just LOST a link starting in it, if it changed
update nodes
    set modes = (select GROUP_CONCAT(mode_id, '') from modes
                 where instr((select GROUP_CONCAT(modes, '')
                 from links
                 where (links.a_node = old.a_node) or (links.b_node = old.a_node)), mode_id) > 0)
    where nodes.node_id=old.a_node and old.a_node is not new.a_node;
end;

--#
-- Keeps the list of modes at a node up-to-date when we change the links' b_node
CREATE TRIGGER aequilibrae_modes_on_nodes_table_update_b_node after update of b_node on links
begin

-- We update the modes for the node ID that just received a new link ending in it
update nodes
    set modes = (select GROUP_CONCAT(mode_id, '') from modes
                 where instr((select GROUP_CONCAT(modes, '')
                 from links
                 where (links.a_node = new.b_node) or (links.b_node = new.b_node)), mode_id) > 0)
    where nodes.node_id=new.b_node;

-- We update the modes for the node ID that just LOST a link ending in it, if it changed
update nodes
    set modes = (select GROUP_CONCAT(mode_id, '') from modes
                where instr((select GROUP_CONCAT(modes, '')
                             from links
                             where (links.a_node = old.b_node)
                             or (links.b_node = old.b_node)), mode_id) > 0)
    where nodes.node_id=old.b_node and old.b_node is not new.b_node;
end;
