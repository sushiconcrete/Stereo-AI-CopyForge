"""Data synthesis utilities for Stereo AI CopyForge.

This module converts CSV datasets into instruction-tuning JSON/JSONL
records, supporting both Chinese and English prompt variants.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

# Mapping between language codes and column names we should treat as the
# assistant (model) response. We try these in order for convenience.
DEFAULT_RESPONSE_COLUMNS = [
    "assistant",
    "response",
    "output",
    "script",
    "Script",
    "脚本",
]


class _SafeFormatDict(dict):
    """Return empty strings for missing keys during template formatting."""

    def __missing__(self, key: str) -> str:  # type: ignore[override]
        return ""


@dataclass
class PromptVariant:
    """Configuration for a single language variant."""

    language: str
    system_prompt: str
    user_template: str
    response_column_candidates: List[str] = field(
        default_factory=lambda: DEFAULT_RESPONSE_COLUMNS.copy()
    )

    def render_user_prompt(self, row: Dict[str, Any]) -> str:
        """Fill the user prompt template with row values."""
        return self.user_template.format_map(_SafeFormatDict(row))


PROMPT_VARIANTS: Dict[str, PromptVariant] = {
    "zh": PromptVariant(
        language="zh",
        system_prompt="你是一个专业的爆款短视频脚本创作助手，擅长创作引人入胜的营销号文案。",
        user_template="请以营销号风格创作一段适合短视频的中文脚本，要求结构紧凑、生动有记忆点。",
        response_column_candidates=["脚本", "assistant", "response", "script"],
    ),
    "en": PromptVariant(
        language="en",
        system_prompt="You are an expert viral short-form copywriter who crafts catchy, high-conversion social media scripts.",
        user_template="Write an English short-form marketing script with a viral hook, emotional arc, and clear call to action.",
        response_column_candidates=["script", "Script", "assistant", "response", "output", "脚本"],
    ),
}


@dataclass
class SynthesisConfig:
    """Top-level synthesis configuration."""

    csv_path: Path
    output_path: Path
    language: str = "zh"
    output_format: str = "jsonl"  # or "json"
    limit_rows: Optional[int] = None
    ensure_ascii: bool = False


class Synthesizer:
    """Convert CSV rows into instruction-tuning datasets."""

    def __init__(self, variant: PromptVariant) -> None:
        self.variant = variant

    @classmethod
    def from_language(cls, language: str) -> "Synthesizer":
        if language not in PROMPT_VARIANTS:
            supported = ", ".join(sorted(PROMPT_VARIANTS))
            raise ValueError(f"Unsupported language '{language}'. Supported: {supported}")
        return cls(PROMPT_VARIANTS[language])

    def load_csv(self, csv_path: Path) -> pd.DataFrame:
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if df.empty:
            raise ValueError(f"CSV file {csv_path} is empty")
        return df

    def _resolve_response_column(self, df: pd.DataFrame) -> str:
        for column in self.variant.response_column_candidates:
            if column in df.columns:
                return column
        # Fallback to the first column if nothing matches.
        return df.columns[0]

    def build_record(self, row: pd.Series, response_column: str) -> Dict[str, Any]:
        row_dict = {key: ("" if pd.isna(value) else value) for key, value in row.to_dict().items()}
        assistant_response = str(row_dict.get(response_column, "")).strip()
        if not assistant_response:
            raise ValueError(
                f"Row index {row.name} is missing a response in column '{response_column}'."
            )
        messages = [
            {"role": "system", "content": self.variant.system_prompt},
            {"role": "user", "content": self.variant.render_user_prompt(row_dict)},
            {"role": "assistant", "content": assistant_response},
        ]
        return {"language": self.variant.language, "messages": messages}

    def generate_records(
        self,
        df: pd.DataFrame,
        limit_rows: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        response_column = self._resolve_response_column(df)
        working_df = df.head(limit_rows) if limit_rows else df
        return [self.build_record(row, response_column) for _, row in working_df.iterrows()]

    def save_records(
        self,
        records: Iterable[Dict[str, Any]],
        output_path: Path,
        output_format: str = "jsonl",
        ensure_ascii: bool = False,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_format == "jsonl":
            with output_path.open("w", encoding="utf-8") as fh:
                for record in records:
                    json.dump(record, fh, ensure_ascii=ensure_ascii)
                    fh.write("\n")
        elif output_format == "json":
            with output_path.open("w", encoding="utf-8") as fh:
                json.dump(list(records), fh, ensure_ascii=ensure_ascii, indent=2)
        else:
            raise ValueError("output_format must be 'jsonl' or 'json'")
        return output_path

    def run(self, config: SynthesisConfig) -> Path:
        df = self.load_csv(config.csv_path)
        records = self.generate_records(df, limit_rows=config.limit_rows)
        return self.save_records(
            records=records,
            output_path=config.output_path,
            output_format=config.output_format,
            ensure_ascii=config.ensure_ascii,
        )


def synthesize(
    csv_path: Path,
    output_path: Path,
    language: str = "zh",
    output_format: str = "jsonl",
    limit_rows: Optional[int] = None,
    ensure_ascii: bool = False,
) -> Path:
    """Convenience function for one-off synthesis runs."""
    config = SynthesisConfig(
        csv_path=csv_path,
        output_path=output_path,
        language=language,
        output_format=output_format,
        limit_rows=limit_rows,
        ensure_ascii=ensure_ascii,
    )
    synthesizer = Synthesizer.from_language(language)
    return synthesizer.run(config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert CSV datasets into JSON/JSONL instruction data.")
    parser.add_argument("csv", type=Path, help="Path to the input CSV file")
    parser.add_argument("output", type=Path, help="Desired output file path (JSON or JSONL)")
    parser.add_argument("--language", choices=sorted(PROMPT_VARIANTS.keys()), default="zh")
    parser.add_argument("--format", choices=["json", "jsonl"], default="jsonl")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for sampling")
    parser.add_argument(
        "--ensure-ascii",
        action="store_true",
        help="Escape non-ASCII characters when serialising JSON.",
    )
    args = parser.parse_args()

    synthesize(
        csv_path=args.csv,
        output_path=args.output,
        language=args.language,
        output_format=args.format,
        limit_rows=args.limit,
        ensure_ascii=args.ensure_ascii,
    )
    print(f"Saved {args.format.upper()} dataset to {args.output}")
