"""
Structured data retrieval tool — query local JSON/CSV knowledge sources.

Supports filtering, searching, and aggregating data from local files,
providing the agent with access to structured knowledge bases.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console

from app.models.tool_models import ToolDefinition, ToolResponse
from app.tools.base import BaseTool

console = Console()

# Default data directory relative to project root
DATA_DIR = Path(__file__).parent.parent.parent / "data"


class StructuredDataTool(BaseTool):
    """
    Query structured data from local JSON and CSV knowledge sources.

    Supports:
    - Listing available data sources
    - Full retrieval of a data source
    - Filtered queries by field/value
    - Text search across all fields
    - Basic aggregations (count, sum, average, min, max)
    """

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self._data_dir = Path(data_dir) if data_dir else DATA_DIR
        self._cache: dict[str, pd.DataFrame] = {}

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="structured_data",
            description=(
                "Query structured data from local knowledge sources (JSON/CSV files). "
                "Available datasets include company metrics, product catalogs, and benchmark data. "
                "Supports filtering by field, text search, and basic aggregations "
                "(count, sum, average, min, max)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_sources", "query", "search", "aggregate"],
                        "description": "Action to perform",
                    },
                    "source": {
                        "type": "string",
                        "description": "Data source filename (e.g., 'company_metrics.json')",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Key-value pairs to filter records (e.g., {'department': 'Engineering'})",
                    },
                    "search_term": {
                        "type": "string",
                        "description": "Text to search across all fields",
                    },
                    "aggregation": {
                        "type": "object",
                        "description": "Aggregation config: {'function': 'sum|average|count|min|max', 'field': 'column_name'}",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max records to return (default: 20)",
                        "default": 20,
                    },
                },
                "required": ["action"],
            },
            examples=[
                "List available data sources",
                "Show all products in the Electronics category",
                "What is the average revenue across departments?",
                "Search for records containing 'machine learning'",
                "Get total employee count from company metrics",
            ],
        )

    def _load_source(self, filename: str) -> pd.DataFrame:
        """Load a data source into a DataFrame, with caching."""
        if filename in self._cache:
            return self._cache[filename]

        filepath = self._data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Data source not found: {filename}")

        ext = filepath.suffix.lower()
        if ext == ".json":
            with open(filepath) as f:
                data = json.load(f)
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                # Handle nested JSON — try to find the main data array
                for key, value in data.items():
                    if isinstance(value, list) and len(value) > 0:
                        df = pd.DataFrame(value)
                        break
                else:
                    df = pd.DataFrame([data])
            else:
                raise ValueError(f"Unsupported JSON structure in {filename}")
        elif ext == ".csv":
            df = pd.DataFrame(pd.read_csv(filepath))
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        self._cache[filename] = df
        return df

    def _list_sources(self) -> list[dict[str, Any]]:
        """List all available data sources in the data directory."""
        sources = []
        if not self._data_dir.exists():
            return sources

        for f in sorted(self._data_dir.iterdir()):
            if f.suffix.lower() in (".json", ".csv"):
                size_kb = f.stat().st_size / 1024
                try:
                    df = self._load_source(f.name)
                    sources.append({
                        "filename": f.name,
                        "format": f.suffix.lower().lstrip("."),
                        "size_kb": round(size_kb, 1),
                        "rows": len(df),
                        "columns": list(df.columns),
                    })
                except Exception:
                    sources.append({
                        "filename": f.name,
                        "format": f.suffix.lower().lstrip("."),
                        "size_kb": round(size_kb, 1),
                        "error": "Could not parse file",
                    })
        return sources

    def _execute(self, inputs: dict[str, Any]) -> ToolResponse:
        action = inputs.get("action", "")
        source = inputs.get("source", "")
        filters = inputs.get("filters", {})
        search_term = inputs.get("search_term", "")
        aggregation = inputs.get("aggregation", {})
        limit = inputs.get("limit", 20)

        try:
            # --- List Sources ---
            if action == "list_sources":
                sources = self._list_sources()
                if not sources:
                    return ToolResponse(
                        status="partial",
                        tool_name="structured_data",
                        inputs=inputs,
                        outputs="No data sources found in the data directory.",
                        confidence=1.0,
                    )
                formatted = "Available data sources:\n\n"
                for s in sources:
                    if "error" in s:
                        formatted += f"- **{s['filename']}** ({s['format']}, {s['size_kb']}KB) — ⚠ {s['error']}\n"
                    else:
                        formatted += (
                            f"- **{s['filename']}** ({s['format']}, {s['size_kb']}KB)\n"
                            f"  Rows: {s['rows']}, Columns: {', '.join(s['columns'])}\n"
                        )
                return ToolResponse(
                    status="success",
                    tool_name="structured_data",
                    inputs=inputs,
                    outputs=formatted,
                    confidence=1.0,
                    metadata={"source_count": len(sources)},
                )

            # All other actions require a source
            if not source:
                return ToolResponse(
                    status="error",
                    tool_name="structured_data",
                    inputs=inputs,
                    confidence=0.0,
                    error="'source' parameter is required for query/search/aggregate actions",
                )

            df = self._load_source(source)

            # --- Apply Filters ---
            if filters:
                for key, value in filters.items():
                    if key in df.columns:
                        df = df[df[key].astype(str).str.lower() == str(value).lower()]

            # --- Search ---
            if action == "search" and search_term:
                mask = df.apply(
                    lambda row: row.astype(str).str.contains(
                        search_term, case=False, na=False
                    ).any(),
                    axis=1,
                )
                df = df[mask]

            # --- Aggregate ---
            if action == "aggregate" and aggregation:
                func = aggregation.get("function", "count")
                field = aggregation.get("field", "")

                if func == "count":
                    result = len(df)
                elif field and field in df.columns:
                    numeric_col = pd.to_numeric(df[field], errors="coerce").dropna()
                    if func == "sum":
                        result = float(numeric_col.sum())
                    elif func == "average":
                        result = float(numeric_col.mean())
                    elif func == "min":
                        result = float(numeric_col.min())
                    elif func == "max":
                        result = float(numeric_col.max())
                    else:
                        return ToolResponse(
                            status="error",
                            tool_name="structured_data",
                            inputs=inputs,
                            confidence=0.0,
                            error=f"Unknown aggregation function: {func}",
                        )
                else:
                    return ToolResponse(
                        status="error",
                        tool_name="structured_data",
                        inputs=inputs,
                        confidence=0.0,
                        error=f"Field '{field}' not found. Available: {list(df.columns)}",
                    )

                return ToolResponse(
                    status="success",
                    tool_name="structured_data",
                    inputs=inputs,
                    outputs=f"Aggregation result ({func} of '{field}'): {result}",
                    confidence=1.0,
                    metadata={"aggregation_function": func, "field": field, "result": result},
                )

            # --- Query (return records) ---
            limited_df = df.head(limit)
            records = limited_df.to_dict(orient="records")
            total = len(df)

            formatted = f"Query results from **{source}** ({total} total records"
            if total > limit:
                formatted += f", showing first {limit}"
            formatted += "):\n\n"
            formatted += limited_df.to_markdown(index=False)

            return ToolResponse(
                status="success",
                tool_name="structured_data",
                inputs=inputs,
                outputs=formatted,
                confidence=1.0,
                metadata={
                    "source": source,
                    "total_records": total,
                    "returned_records": len(records),
                    "columns": list(df.columns),
                },
            )

        except FileNotFoundError as e:
            return ToolResponse(
                status="error",
                tool_name="structured_data",
                inputs=inputs,
                confidence=0.0,
                error=str(e),
            )
        except Exception as e:
            return ToolResponse(
                status="error",
                tool_name="structured_data",
                inputs=inputs,
                confidence=0.0,
                error=f"Data query failed: {e}",
            )
