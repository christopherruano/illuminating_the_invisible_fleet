"""Orchestrate the Global Suspected IUU Hotspots pipeline in BigQuery."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import yaml
from google.cloud import bigquery


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def render_sql(sql_text: str, context: Dict[str, Any]) -> str:
    return sql_text.format(**context)


def run_queries(config: Dict[str, Any]) -> None:
    project_id = config["project_id"]
    location = config.get("location", "US")
    query_cfg = config["query"]

    context = {
        "project_id": project_id,
        "dataset": query_cfg["dataset"],
        "staging_dataset": query_cfg["staging_dataset"],
        "output_table": query_cfg["output_table"],
        "ais_effort_table": query_cfg["staging_tables"]["ais_effort"],
        "vms_effort_table": query_cfg["staging_tables"]["vms_effort"],
        "dark_effort_table": query_cfg["staging_tables"]["dark_effort"],
        # Daily MMSI-level effort and vessel registry tables
        "ais_effort_daily_table": query_cfg["inputs"]["ais_effort_daily_table"],
        "ais_vessels_table": query_cfg["inputs"]["ais_vessels_table"],
        "vms_effort_table_input": query_cfg["inputs"]["vms_effort_table"],
        "sar_detections_table": query_cfg["inputs"]["sar_detections_table"],
        "viirs_detections_table": query_cfg["inputs"]["viirs_detections_table"],
        "optical_detections_table": query_cfg["inputs"]["optical_detections_table"],
        "eez_table": query_cfg["inputs"]["eez_table"],
        "min_year": query_cfg["qa"]["min_year"],
        "max_year": query_cfg["qa"]["max_year"],
        "max_null_share": query_cfg["qa"]["max_null_share"],
    }

    sql_dir = Path(query_cfg["sql_dir"])
    ordered_sql = query_cfg["ordered_sql"]

    client = bigquery.Client(project=project_id, location=location)

    for sql_file in ordered_sql:
        sql_path = sql_dir / sql_file
        logging.info("Running %s", sql_path)
        sql_text = sql_path.read_text(encoding="utf-8")

        sql_text = (
            sql_text
            .replace("{ais_effort_table}", context["ais_effort_table"])
            .replace("{vms_effort_table}", context["vms_effort_table"])
            .replace("{dark_effort_table}", context["dark_effort_table"])
            .replace("{dataset}", context["dataset"])
            .replace("{staging_dataset}", context["staging_dataset"])
            .replace("{output_table}", context["output_table"])
            .replace("{project_id}", context["project_id"])
            # Daily MMSI-level tables
            .replace("{ais_effort_daily_table}", context["ais_effort_daily_table"])
            .replace("{ais_vessels_table}", context["ais_vessels_table"])
            .replace("{vms_effort_table_input}", context["vms_effort_table_input"])
            .replace("{sar_detections_table}", context["sar_detections_table"])
            .replace("{viirs_detections_table}", context["viirs_detections_table"])
            .replace("{optical_detections_table}", context["optical_detections_table"])
            .replace("{eez_table}", context["eez_table"])
            .replace("{min_year}", str(context["min_year"]))
            .replace("{max_year}", str(context["max_year"]))
            .replace("{max_null_share}", str(context["max_null_share"]))
        )

        job = client.query(sql_text)
        result = job.result()
        row_count = getattr(result, "total_rows", None)
        logging.info("Finished %s (rows: %s)", sql_file, row_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the IUU hotspots pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to the pipeline config YAML.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    logging.basicConfig(level=config.get("logging", {}).get("level", "INFO"))

    run_queries(config)


if __name__ == "__main__":
    main()
