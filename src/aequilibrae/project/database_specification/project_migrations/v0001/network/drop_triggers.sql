-- Remove retired names and both prefixed and unprefixed forms of the triggers
-- replaced by schema 1. Leave unrelated triggers alone.

-- Retired node editing triggers
DROP TRIGGER IF EXISTS cannibalise_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_cannibalise_node;
--#
DROP TRIGGER IF EXISTS cannibalise_node_abort_when_centroid;
--#
DROP TRIGGER IF EXISTS aequilibrae_cannibalise_node_abort_when_centroid;
--#
DROP TRIGGER IF EXISTS cannibalize_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_cannibalize_node;
--#

-- Link types
DROP TRIGGER IF EXISTS link_type_keep_if_in_use_updating;
--#
DROP TRIGGER IF EXISTS aequilibrae_link_type_keep_if_in_use_updating;
--#
DROP TRIGGER IF EXISTS link_type_keep_if_in_use_deleting;
--#
DROP TRIGGER IF EXISTS aequilibrae_link_type_keep_if_in_use_deleting;
--#
DROP TRIGGER IF EXISTS link_type_on_links_update;
--#
DROP TRIGGER IF EXISTS aequilibrae_link_type_on_links_update;
--#
DROP TRIGGER IF EXISTS link_type_on_links_insert;
--#
DROP TRIGGER IF EXISTS aequilibrae_link_type_on_links_insert;
--#
DROP TRIGGER IF EXISTS link_type_on_nodes_table_update_links_a_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_link_type_on_nodes_table_update_links_a_node;
--#
DROP TRIGGER IF EXISTS link_type_on_nodes_table_update_links_b_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_link_type_on_nodes_table_update_links_b_node;
--#

-- Modes
DROP TRIGGER IF EXISTS mode_keep_if_in_use_updating;
--#
DROP TRIGGER IF EXISTS aequilibrae_mode_keep_if_in_use_updating;
--#
DROP TRIGGER IF EXISTS mode_keep_if_in_use_deleting;
--#
DROP TRIGGER IF EXISTS aequilibrae_mode_keep_if_in_use_deleting;
--#
DROP TRIGGER IF EXISTS modes_on_nodes_table_update_a_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_modes_on_nodes_table_update_a_node;
--#
DROP TRIGGER IF EXISTS modes_on_nodes_table_update_b_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_modes_on_nodes_table_update_b_node;
--#

-- Network editing
DROP TRIGGER IF EXISTS new_link_a_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_new_link_a_node;
--#
DROP TRIGGER IF EXISTS new_link_b_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_new_link_b_node;
--#
DROP TRIGGER IF EXISTS update_link_a_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_update_link_a_node;
--#
DROP TRIGGER IF EXISTS update_link_b_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_update_link_b_node;
--#
DROP TRIGGER IF EXISTS new_link;
--#
DROP TRIGGER IF EXISTS aequilibrae_new_link;
--#
DROP TRIGGER IF EXISTS updated_link_geometry;
--#
DROP TRIGGER IF EXISTS aequilibrae_updated_link_geometry;
--#
DROP TRIGGER IF EXISTS deleted_link;
--#
DROP TRIGGER IF EXISTS aequilibrae_deleted_link;
--#
DROP TRIGGER IF EXISTS no_duplicate_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_no_duplicate_node;
--#
DROP TRIGGER IF EXISTS dont_delete_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_dont_delete_node;
--#

-- Turn restrictions
DROP TRIGGER IF EXISTS turn_restrictions_node_consistency_insert;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_node_consistency_insert;
--#
DROP TRIGGER IF EXISTS mode_keep_if_in_use_on_turn_restrictions_updating;
--#
DROP TRIGGER IF EXISTS aequilibrae_mode_keep_if_in_use_on_turn_restrictions_updating;
--#
DROP TRIGGER IF EXISTS mode_keep_if_in_use_on_turn_restrictions_deleting;
--#
DROP TRIGGER IF EXISTS aequilibrae_mode_keep_if_in_use_on_turn_restrictions_deleting;
--#
DROP TRIGGER IF EXISTS turn_restrictions_node_consistency_update;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_node_consistency_update;
--#
DROP TRIGGER IF EXISTS turn_restrictions_set_geometry_insert;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_set_geometry_insert;
--#
DROP TRIGGER IF EXISTS turn_restrictions_set_geometry_update;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_set_geometry_update;
--#
DROP TRIGGER IF EXISTS turn_restrictions_update_geometry_on_node_move;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_update_geometry_on_node_move;
--#
DROP TRIGGER IF EXISTS turn_restrictions_keep_referenced_node;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_keep_referenced_node;
--#
DROP TRIGGER IF EXISTS turn_restrictions_modes_insert;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_modes_insert;
--#
DROP TRIGGER IF EXISTS turn_restrictions_modes_update;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_modes_update;
--#
DROP TRIGGER IF EXISTS turn_restrictions_no_overlap_insert;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_no_overlap_insert;
--#
DROP TRIGGER IF EXISTS turn_restrictions_no_overlap_update;
--#
DROP TRIGGER IF EXISTS aequilibrae_turn_restrictions_no_overlap_update;
