-- Build the final EEZ x month panel with suspected IUU metrics.
-- Required config keys: project_id, query.dataset, query.output_table, query.staging_dataset, staging tables.
CREATE OR REPLACE TABLE `{project_id}.{dataset}.{output_table}`
PARTITION BY DATE_TRUNC(activity_month, MONTH)
CLUSTER BY eez_id AS
WITH base AS (
  SELECT
    eez_id,
    year,
    month,
    DATE(year, month, 1) AS activity_month
  FROM `{project_id}.{staging_dataset}.{ais_effort_table}`
  UNION DISTINCT
  SELECT eez_id, year, month, DATE(year, month, 1)
  FROM `{project_id}.{staging_dataset}.{vms_effort_table}`
  UNION DISTINCT
  SELECT eez_id, year, month, DATE(year, month, 1)
  FROM `{project_id}.{staging_dataset}.{dark_effort_table}`
),
joined AS (
  SELECT
    base.eez_id,
    base.year,
    base.month,
    base.activity_month,
    ais.ais_effort_hours,
    vms.vms_effort_hours,
    dark.dark_effort_equiv_hours,
    dark.sar_effort_hours,
    dark.viirs_effort_hours,
    dark.optical_effort_hours,
    vms.vms_vessel_count
  FROM base
  LEFT JOIN `{project_id}.{staging_dataset}.{ais_effort_table}` AS ais
    USING (eez_id, year, month)
  LEFT JOIN `{project_id}.{staging_dataset}.{vms_effort_table}` AS vms
    USING (eez_id, year, month)
  LEFT JOIN `{project_id}.{staging_dataset}.{dark_effort_table}` AS dark
    USING (eez_id, year, month)
),
metrics AS (
  SELECT
    eez_id,
    year,
    month,
    activity_month,
    ais_effort_hours,
    vms_effort_hours,
    dark_effort_equiv_hours,
    sar_effort_hours,
    viirs_effort_hours,
    optical_effort_hours,
    vms_vessel_count,
    GREATEST(0, IFNULL(dark_effort_equiv_hours, 0)
      - IFNULL(ais_effort_hours, 0)
      - IFNULL(vms_effort_hours, 0)) AS suspected_iuu_effort_hours,
    SAFE_DIVIDE(
      GREATEST(0, IFNULL(dark_effort_equiv_hours, 0)
        - IFNULL(ais_effort_hours, 0)
        - IFNULL(vms_effort_hours, 0)),
      NULLIF(IFNULL(dark_effort_equiv_hours, 0), 0)
    ) AS suspected_iuu_share
  FROM joined
),
classified AS (
  SELECT
    *,
    CASE
      WHEN vms_effort_hours IS NOT NULL THEN 'A'
      WHEN ais_effort_hours IS NOT NULL AND dark_effort_equiv_hours IS NOT NULL THEN 'B'
      ELSE 'C'
    END AS confidence_tier,
    IF(suspected_iuu_share >= 0.5 AND suspected_iuu_effort_hours >= 10, 1, 0) AS hotspot_flag,
    ARRAY(
      SELECT note FROM UNNEST([
        IF(vms_effort_hours IS NULL, 'no_vms', NULL),
        IF(ais_effort_hours IS NULL, 'no_ais', NULL),
        IF(dark_effort_equiv_hours IS NULL, 'no_dark', NULL)
      ]) AS note
      WHERE note IS NOT NULL
    ) AS notes
  FROM metrics
)
SELECT
  eez_id,
  year,
  month,
  ais_effort_hours,
  vms_effort_hours,
  dark_effort_equiv_hours,
  sar_effort_hours,
  viirs_effort_hours,
  optical_effort_hours,
  suspected_iuu_effort_hours,
  suspected_iuu_share,
  confidence_tier,
  hotspot_flag,
  notes
FROM classified;
