-- Aggregate VMS fishing effort to EEZ x month.
-- Required config keys: project_id, query.staging_dataset, query.staging_tables.vms_effort,
-- inputs.vms_effort_table, inputs.eez_table
CREATE OR REPLACE TABLE `{project_id}.{staging_dataset}.{vms_effort_table}`
PARTITION BY DATE_TRUNC(activity_month, MONTH)
CLUSTER BY eez_id AS
WITH vms AS (
  SELECT
    DATE_TRUNC(activity_date, MONTH) AS activity_month,
    lat,
    lon,
    effort_hours,
    vessel_id
  FROM `{vms_effort_table_input}`
  WHERE effort_hours IS NOT NULL
),
joined AS (
  SELECT
    eez.eez_id,
    vms.activity_month,
    SUM(vms.effort_hours) AS vms_effort_hours,
    COUNT(DISTINCT vms.vessel_id) AS vms_vessel_count
  FROM vms
  JOIN `{eez_table}` AS eez
    ON ST_CONTAINS(eez.geom, ST_GEOGPOINT(vms.lon, vms.lat))
  GROUP BY eez_id, activity_month
)
SELECT
  eez_id,
  EXTRACT(YEAR FROM activity_month) AS year,
  EXTRACT(MONTH FROM activity_month) AS month,
  vms_effort_hours,
  vms_vessel_count
FROM joined;
