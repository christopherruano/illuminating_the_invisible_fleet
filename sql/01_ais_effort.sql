-- Daily MMSI-level AIS fishing effort with vessel attributes.
-- Creates a VIEW that queries GFW data on-demand (no storage cost)
-- Joins mmsi_daily_10_v3 (effort) with fishing_vessels_v3 (vessel registry)
-- Data: 2012-2024, 0.1° grid, ~617M rows
-- Required config keys: project_id, query.staging_dataset, query.staging_tables.ais_effort,
-- inputs.ais_effort_daily_table, inputs.ais_vessels_table

-- Drop existing view/table to allow recreation
DROP VIEW IF EXISTS `{project_id}.{staging_dataset}.{ais_effort_table}`;
DROP TABLE IF EXISTS `{project_id}.{staging_dataset}.{ais_effort_table}`;

-- Create VIEW that queries GFW data on-demand (no storage cost)
CREATE VIEW `{project_id}.{staging_dataset}.{ais_effort_table}` AS
SELECT
  -- Spatiotemporal from effort table
  effort.date,
  effort.cell_ll_lat,
  effort.cell_ll_lon,
  effort.mmsi,
  effort.fishing_hours,
  effort.hours AS total_hours,
  -- Vessel attributes from registry
  vessels.flag_gfw AS flag,
  vessels.vessel_class_gfw AS geartype,
  vessels.length_m_gfw AS length_m,
  vessels.tonnage_gt_gfw AS tonnage_gt,
  vessels.engine_power_kw_gfw AS engine_power_kw
FROM `{ais_effort_daily_table}` AS effort
LEFT JOIN `{ais_vessels_table}` AS vessels
  ON effort.mmsi = vessels.mmsi
  AND EXTRACT(YEAR FROM effort.date) = vessels.year
WHERE effort.date >= '2012-01-01'
  AND effort.date <= '2024-12-31';
