-- QA checks for panel table.
-- Required config keys: project_id, query.dataset, query.output_table, qa.min_year, qa.max_year, qa.max_null_share
WITH panel AS (
  SELECT *
  FROM `{project_id}.{dataset}.{output_table}`
),
null_rates AS (
  SELECT
    COUNTIF(ais_effort_hours IS NULL) / COUNT(1) AS ais_null_share,
    COUNTIF(dark_effort_equiv_hours IS NULL) / COUNT(1) AS dark_null_share,
    COUNTIF(confidence_tier IS NULL) / COUNT(1) AS tier_null_share
  FROM panel
),
year_bounds AS (
  SELECT
    MIN(year) AS min_year,
    MAX(year) AS max_year
  FROM panel
),
summary AS (
  SELECT
    (SELECT ais_null_share FROM null_rates) AS ais_null_share,
    (SELECT dark_null_share FROM null_rates) AS dark_null_share,
    (SELECT tier_null_share FROM null_rates) AS tier_null_share,
    (SELECT min_year FROM year_bounds) AS min_year,
    (SELECT max_year FROM year_bounds) AS max_year
)
SELECT * FROM summary;
