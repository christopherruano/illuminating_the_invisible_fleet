-- Combine SAR, VIIRS, and optical detections into dark effort equivalents.
-- Required config keys: project_id, query.staging_dataset, query.staging_tables.dark_effort,
-- inputs.sar_detections_table, inputs.viirs_detections_table, inputs.optical_detections_table, inputs.eez_table
CREATE OR REPLACE TABLE `{project_id}.{staging_dataset}.{dark_effort_table}`
PARTITION BY DATE_TRUNC(activity_month, MONTH)
CLUSTER BY eez_id AS
WITH sar AS (
  SELECT
    DATE_TRUNC(detection_date, MONTH) AS activity_month,
    lat,
    lon,
    estimated_effort_hours AS sar_effort_hours
  FROM `{sar_detections_table}`
  WHERE estimated_effort_hours IS NOT NULL
),
viirs AS (
  SELECT
    DATE_TRUNC(detection_date, MONTH) AS activity_month,
    lat,
    lon,
    estimated_effort_hours AS viirs_effort_hours
  FROM `{viirs_detections_table}`
  WHERE estimated_effort_hours IS NOT NULL
),
optical AS (
  SELECT
    DATE_TRUNC(detection_date, MONTH) AS activity_month,
    lat,
    lon,
    estimated_effort_hours AS optical_effort_hours
  FROM `{optical_detections_table}`
  WHERE estimated_effort_hours IS NOT NULL
),
combined AS (
  SELECT activity_month, lat, lon, sar_effort_hours, 0 AS viirs_effort_hours, 0 AS optical_effort_hours FROM sar
  UNION ALL
  SELECT activity_month, lat, lon, 0, viirs_effort_hours, 0 FROM viirs
  UNION ALL
  SELECT activity_month, lat, lon, 0, 0, optical_effort_hours FROM optical
),
joined AS (
  SELECT
    eez.eez_id,
    combined.activity_month,
    SUM(combined.sar_effort_hours) AS sar_effort_hours,
    SUM(combined.viirs_effort_hours) AS viirs_effort_hours,
    SUM(combined.optical_effort_hours) AS optical_effort_hours
  FROM combined
  JOIN `{eez_table}` AS eez
    ON ST_CONTAINS(eez.geom, ST_GEOGPOINT(combined.lon, combined.lat))
  GROUP BY eez_id, activity_month
)
SELECT
  eez_id,
  EXTRACT(YEAR FROM activity_month) AS year,
  EXTRACT(MONTH FROM activity_month) AS month,
  sar_effort_hours,
  viirs_effort_hours,
  optical_effort_hours,
  (sar_effort_hours + viirs_effort_hours + optical_effort_hours) AS dark_effort_equiv_hours
FROM joined;
