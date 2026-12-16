-- we use a before ordering here, as it is the only way to guarantee this will run before the node_id update trigger.
-- when inserting a link endpoint to empty space, create a new node
create trigger aequilibrae_new_link_a_node before insert on links
  when not exists (
    select 1
    from nodes
    where nodes.node_id = new.a_node
    and nodes.geometry = StartPoint(new.geometry))
  and not exists (
    select 1
    from nodes
    where nodes.geometry = StartPoint(new.geometry)
    and nodes.ROWID in (
      select ROWID from SpatialIndex where f_table_name = 'nodes' and
      search_frame = StartPoint(new.geometry)))
  BEGIN
    INSERT INTO nodes (node_id, geometry)
    VALUES ((SELECT coalesce(max(node_id) + 1,1) from nodes),
            StartPoint(new.geometry));
  END;

--#
create trigger aequilibrae_new_link_b_node before insert on links
  when not exists (
    select 1
    from nodes
    where nodes.node_id = new.b_node
    and nodes.geometry = EndPoint(new.geometry))
  and not exists (
    select 1
    from nodes
    where nodes.geometry = EndPoint(new.geometry)
    and nodes.ROWID in (
      select ROWID from SpatialIndex where f_table_name = 'nodes' and
      search_frame = EndPoint(new.geometry)))
  BEGIN
    INSERT INTO nodes (node_id, geometry)
    VALUES ((SELECT coalesce(max(node_id) + 1,1) from nodes),
            EndPoint(new.geometry));
  END;

--#
-- we use a before ordering here, as it is the only way to guarantee this will run before the node_id update trigger.
-- when moving a link endpoint to empty space, create a new node
create trigger aequilibrae_update_link_a_node before update of geometry on links
  when not exists (
    select 1
    from nodes
    where nodes.node_id = new.a_node
    and nodes.geometry = StartPoint(new.geometry))
  and not exists (
    select 1
    from nodes
    where nodes.geometry = StartPoint(new.geometry)
    and nodes.ROWID in (
      select ROWID from SpatialIndex where f_table_name = 'nodes' and
      search_frame = StartPoint(new.geometry)))
  BEGIN
    INSERT INTO nodes (node_id, geometry)
    VALUES ((SELECT coalesce(max(node_id) + 1,1) from nodes),
            StartPoint(new.geometry));
  END;

--#
create trigger aequilibrae_update_link_b_node before update of geometry on links
  when not exists (
    select 1
    from nodes
    where nodes.node_id = new.b_node
    and nodes.geometry = EndPoint(new.geometry))
  and not exists (
    select 1
    from nodes
    where nodes.geometry = EndPoint(new.geometry)
    and nodes.ROWID in (
      select ROWID from SpatialIndex where f_table_name = 'nodes' and
      search_frame = EndPoint(new.geometry)))
  BEGIN
    INSERT INTO nodes (node_id, geometry)
    VALUES ((SELECT coalesce(max(node_id) + 1,1) from nodes),
            EndPoint(new.geometry));
  END;

--#
-- Sets a_node, b_node and distance AFTER creating a link. Node modes and link types are
-- refreshed by the triggers on a_node and b_node updates.
create trigger aequilibrae_new_link after insert on links
  begin
    update links
    set a_node = coalesce(
          (select node_id
           from nodes
           where nodes.node_id = new.a_node
           and nodes.geometry = StartPoint(new.geometry)),
          (select node_id
           from nodes
           where nodes.geometry = StartPoint(new.geometry)
           and nodes.rowid in (
             select rowid from SpatialIndex where f_table_name = 'nodes' and
             search_frame = StartPoint(new.geometry)))),
        b_node = coalesce(
          (select node_id
           from nodes
           where nodes.node_id = new.b_node
           and nodes.geometry = EndPoint(new.geometry)),
          (select node_id
           from nodes
           where nodes.geometry = EndPoint(new.geometry)
           and nodes.rowid in (
             select rowid from SpatialIndex where f_table_name = 'nodes' and
             search_frame = EndPoint(new.geometry)))),
        distance = GeodesicLength(new.geometry)
    where links.rowid = new.rowid;

    update links set
        link_id=(select max(link_id)+1 from links)
    where rowid=NEW.rowid and new.link_id is null;
  end;

--#
create trigger aequilibrae_updated_link_geometry after update of geometry on links
  begin
  -- Update a/b_node AFTER moving a link.
  -- Note that if this TRIGGER is triggered by a node move, then the SpatialIndex may be out of date.
  -- This is why the current a_node/b_node are tried first.
    update links
    set a_node = coalesce(
          (select node_id
           from nodes
           where nodes.node_id = new.a_node
           and nodes.geometry = StartPoint(new.geometry)),
          (select node_id
           from nodes
           where nodes.geometry = StartPoint(new.geometry)
           and nodes.rowid in (
             select rowid from SpatialIndex where f_table_name = 'nodes' and
             search_frame = StartPoint(new.geometry)))),
        b_node = coalesce(
          (select node_id
           from nodes
           where nodes.node_id = new.b_node
           and nodes.geometry = EndPoint(new.geometry)),
          (select node_id
           from nodes
           where nodes.geometry = EndPoint(new.geometry)
           and nodes.rowid in (
             select rowid from SpatialIndex where f_table_name = 'nodes' and
             search_frame = EndPoint(new.geometry)))),
        distance = GeodesicLength(new.geometry)
    where links.rowid = new.rowid;

    -- now delete nodes which no-longer have attached links
    -- limit search to nodes which were attached to this link. Centroids are kept, as in link deletion.
    delete from nodes
    where node_id in (old.a_node, old.b_node)
    and is_centroid != 1
    and not exists (select 1 from links where links.a_node = nodes.node_id)
    and not exists (select 1 from links where links.b_node = nodes.node_id);
  end;

--#
create trigger aequilibrae_deleted_link after delete on links
  begin
-- delete lonely node AFTER link deleted
    delete from nodes
    where node_id in (old.a_node, old.b_node)
    and is_centroid != 1
    and not exists (select 1 from links where links.a_node = nodes.node_id)
    and not exists (select 1 from links where links.b_node = nodes.node_id);

    -- We update the modes and link types for the node ID that just lost a link starting in it
    update nodes
    set modes = (select GROUP_CONCAT(mode_id, '')
                 from modes
                 where instr((select GROUP_CONCAT(modes, '')
                              from links
                              where (links.a_node = old.a_node) or (links.b_node = old.a_node))
                             , mode_id) > 0),
        link_types = (select GROUP_CONCAT(link_type_id, '')
                      from link_types
                      where instr((select GROUP_CONCAT(link_types.link_type_id, '')
                                   from links
                                   inner join link_types on links.link_type = link_types.link_type
                                   where (links.a_node = old.a_node) or (links.b_node = old.a_node))
                                  , link_type_id) > 0)
    where nodes.node_id=old.a_node;

    -- We update the modes and link types for the node ID that just lost a link ending in it
    update nodes
    set modes = (select GROUP_CONCAT(mode_id, '')
                 from modes
                 where instr((select GROUP_CONCAT(modes, '')
                              from links
                              where (links.a_node = old.b_node) or (links.b_node = old.b_node))
                             , mode_id) > 0),
        link_types = (select GROUP_CONCAT(link_type_id, '')
                      from link_types
                      where instr((select GROUP_CONCAT(link_types.link_type_id, '')
                                   from links
                                   inner join link_types on links.link_type = link_types.link_type
                                   where (links.a_node = old.b_node) or (links.b_node = old.b_node))
                                  , link_type_id) > 0)
    where nodes.node_id=old.b_node;
    end;

--#
-- you may NOT CREATE a node on top of another node.
create trigger aequilibrae_no_duplicate_node before insert on nodes
  when exists (
    SELECT 1
    FROM nodes
    WHERE nodes.node_id != new.node_id
    AND nodes.geometry = new.geometry AND
    nodes.ROWID IN (
      SELECT ROWID FROM SpatialIndex WHERE f_table_name = 'nodes' AND
      search_frame = new.geometry))
  BEGIN
    -- todo: change this to perform a cannibalisation instead.
    SELECT raise(ABORT, 'Cannot create on-top of other node');
  END;

--#
-- don't delete a node, unless no attached links
create trigger aequilibrae_dont_delete_node before delete on nodes
  when exists (SELECT 1 FROM links WHERE a_node = old.node_id)
    or exists (SELECT 1 FROM links WHERE b_node = old.node_id)
  BEGIN
    SELECT raise(ABORT, 'Node cannot be deleted, it still has attached links.');
  END;
