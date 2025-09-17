"""Run the agent pipeline on the first N rows of a CSV dataset."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import pandas as pd

from .agent_pipeline import (
    AgentPipeline,
    AgentPipelineSettings,
    LANGUAGE_PROMPTS,
    build_instruction_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CSV_PATH = PROJECT_ROOT / "CSV" / "train311.csv"
OUTPUT_DIR = BASE_DIR / "generated" / "agent_runs"


def _save_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            json.dump(record, fh, ensure_ascii=False)
            fh.write("\n")


def main(limit: int = 3, language: str = "en") -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        raise ValueError(f"CSV file {CSV_PATH} is empty")

    openai_key = os.getenv("OPENAI_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not openai_key or not tavily_key:
        raise ValueError("Both OPENAI_API_KEY and TAVILY_API_KEY environment variables are required")

    settings = AgentPipelineSettings(
        language=language,
        input_column="脚本" if "脚本" in df.columns else df.columns[0],
        output_column="train_raw",
        batch_size=max(1, min(10, limit)),
        max_workers=4,
        max_concurrent_requests=4,
        requests_per_minute=600,
        request_timeout=59.0,
        model_name="gpt-4.1-mini",
        temperature=0.2,
        tavily_max_results=5,
    )

    pipeline = AgentPipeline(
        openai_api_key=openai_key,
        tavily_api_key=tavily_key,
        settings=settings,
    )

    processed_df, stats = pipeline.run(
        df,
        row_limit=limit,
        use_tqdm=True,
    )

    print(
        f"Processed {stats['processed']} rows with {len(stats['errors'])} errors "
        f"using input column '{stats['input_column']}'."
    )

    records = build_instruction_dataset(
        processed_df,
        script_column=settings.input_column or stats["input_column"],
        raw_column=settings.output_column,
        language=language,
    )

    if not records:
        raise RuntimeError("Agent pipeline produced no valid records")

    suffix = f"head{limit}_{language}"
    output_path = OUTPUT_DIR / f"train311_{suffix}.jsonl"
    _save_jsonl(records, output_path)
    print(f"Saved JSONL to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run agent pipeline on sample rows.")
    parser.add_argument("--limit", type=int, default=3, help="Number of rows to process (default: 3)")
    parser.add_argument("--language", choices=sorted(LANGUAGE_PROMPTS.keys()), default="en")
    args = parser.parse_args()

    main(limit=args.limit, language=args.language)
