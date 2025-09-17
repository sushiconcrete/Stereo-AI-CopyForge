"""Stereo AI CopyForge agent pipeline for marketing-script dataset synthesis."""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()
import pandas as pd
from threading import Lock, Semaphore

try:  # Optional dependency guard for progress bar usage
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore

try:
    from langchain_openai import ChatOpenAI
    from langchain_community.tools.tavily_search import TavilySearchResults
    from langgraph.prebuilt import create_react_agent
except ImportError as exc:  # pragma: no cover - surfaced when dependencies missing
    raise ImportError(
        "Agent pipeline requires langchain_openai, langchain_community, and langgraph packages."
    ) from exc


LANGUAGE_PROMPTS: Dict[str, str] = {
    "zh": """
**输入**  
一段的抖音营销号文案。
**要求**
1. 必须使用搜索工具搜索其宣传对象。
2. 直接输出标签及其内容，禁止多余文字、空行、解释和前后缀。  
3. 严格使用以下标签包裹每一段落；标签内不得嵌套其他标签。  

<CORE_EVENT>
基于搜索结果和原文案，用中立语气还原完整核心事件及其背景，不要有其他任何前缀，直接给我事件。
</CORE_EVENT>

<KEY_DETAILS>
- 关键细节1（若为产品类内容则写产品特性）  
- 关键细节2  
- 关键细节3  
</KEY_DETAILS>

<PROMO_PURPOSE>
分析文案特征，还原其可能的创作指令：

必选参数
- 风格(如有产品出现则必须包含产品推广型)：对比反差型 / 励志成功型 / 娱乐明星型 / 情感故事型 / 揭秘爆料型 / 社会现象型 / 争议冲突型 / 产品推广型 / 颜值时尚型 / 历史纪实型

可选参数（根据文案特征选择性输出。最少0个，最多3个）：
- 字数：50-100字 / 100-200字 / 200-300字
- 目标受众：针对[潜在人群特征]
- 立场与角度: [宣传方向]

输出示例：
"写一个[风格1][（可选）和风格2]的文案。
- [可选参数内容1]
...
"

不要有中括号，输出示例不严格要求格式，要根据文案特征选择性输出。可选参数内容为bullet point(s)。
</PROMO_PURPOSE>
""".strip(),
    "en": """
**INPUT**  
A short-form marketing script in English.
**REQUIREMENTS**
1. You must use the search tool to investigate the subject being promoted.
2. Return only the tags and their content. No extra narration, blank lines, or prefixes/suffixes.  
3. Wrap each section with the exact tags below. Do not nest tags.  

<CORE_EVENT>
Based on search results and the original copy, neutrally restate the core event and context. Output only the event without any prefacing text.
</CORE_EVENT>

<KEY_DETAILS>
- Key detail 1 (use product features if applicable)  
- Key detail 2  
- Key detail 3  
</KEY_DETAILS>

<PROMO_PURPOSE>
Analyse the copy's characteristics and reconstruct the likely creative brief:

Required parameter
- Style (include "Product promotion" if a product appears): Contrast / Inspirational / Celebrity / Emotional story / Investigative / Social trends / Controversial / Product promotion / Beauty & fashion / Historical

Optional parameters (0-3 as appropriate):
- Length: 50-100 words / 100-200 words / 200-300 words
- Target audience: aimed at [audience traits]
- Point of view: [narrative stance]

Example:
"Write a [Style1][ (Optional) and Style2] piece.
- [Optional parameter 1]
...
"

Do not output brackets in the final result. The example is guidance only; choose optional parameters based on the copy's traits. Bullet points are acceptable.
</PROMO_PURPOSE>
""".strip(),
}

DEFAULT_SCRIPT_COLUMNS: List[str] = ["脚本", "script", "Script", "content", "generated_content"]


@dataclass
class AgentPipelineSettings:
    """Configuration for the agent processing pipeline."""

    language: str = "en"
    input_column: Optional[str] = None
    input_column_candidates: List[str] = field(default_factory=lambda: DEFAULT_SCRIPT_COLUMNS.copy())
    output_column: str = "train_raw"
    batch_size: int = 30
    max_workers: int = 16
    max_concurrent_requests: int = 16
    requests_per_minute: int = 1000
    request_timeout: float = 59.0
    model_name: str = "gpt-4.1-mini"
    tavily_max_results: int = 5
    temperature: float = 0.2

    def validate(self) -> None:
        if self.language not in LANGUAGE_PROMPTS:
            supported = ", ".join(sorted(LANGUAGE_PROMPTS))
            raise ValueError(f"Unsupported language '{self.language}'. Supported values: {supported}")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if self.max_concurrent_requests <= 0:
            raise ValueError("max_concurrent_requests must be positive")
        if self.requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")


class _RateLimiter:
    """Simple RPM-aware rate limiter with concurrency control."""

    def __init__(self, requests_per_minute: int, max_concurrent: int) -> None:
        self.interval = 60.0 / requests_per_minute
        self.semaphore = Semaphore(max_concurrent)
        self._lock = Lock()
        self._last_request = 0.0

    @contextmanager
    def slot(self) -> Iterable[None]:
        self.semaphore.acquire()
        try:
            with self._lock:
                now = time.time()
                delay = self.interval - (now - self._last_request)
                if delay > 0:
                    time.sleep(delay)
                self._last_request = time.time()
            yield
        finally:
            self.semaphore.release()


class AgentPipeline:
    """Concurrent agent invocations with rate limiting and DataFrame persistence."""

    def __init__(
        self,
        *,
        openai_api_key: Optional[str],
        tavily_api_key: Optional[str],
        settings: AgentPipelineSettings,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.model_kwargs = model_kwargs or {}

        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")

        if not self.openai_api_key:
            raise ValueError("OpenAI API key is required for agent pipeline")
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        if tavily_api_key:
            os.environ["TAVILY_API_KEY"] = tavily_api_key

        self._agent = self._build_agent()
        self._rate_limiter = _RateLimiter(
            requests_per_minute=self.settings.requests_per_minute,
            max_concurrent=self.settings.max_concurrent_requests,
        )

    def _build_agent(self):
        prompt = LANGUAGE_PROMPTS[self.settings.language]
        llm = ChatOpenAI(
            model=self.settings.model_name,
            temperature=self.settings.temperature,
            openai_api_key=self.openai_api_key,
            **self.model_kwargs,
        )
        tavily_tool = TavilySearchResults(
            max_results=self.settings.tavily_max_results,
            api_key=self.tavily_api_key,
        )
        return create_react_agent(
            model=llm,
            tools=[tavily_tool],
            name="marketing_analysis_agent",
            prompt=prompt,
        )

    def _resolve_input_column(self, df: pd.DataFrame) -> str:
        if self.settings.input_column and self.settings.input_column in df.columns:
            return self.settings.input_column
        for column in self.settings.input_column_candidates:
            if column in df.columns:
                return column
        raise ValueError(
            "Unable to resolve input column. Provide settings.input_column or ensure one of "
            f"{self.settings.input_column_candidates} exists."
        )

    def _extract_content(self, result: Any) -> str:
        if result is None:
            return ""
        content = getattr(result, "content", result)
        if isinstance(content, list):  # langgraph may return list of dict chunks
            return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if isinstance(content, dict):
            # LangGraph React agents return a dict with a "messages" stack. The
            # final assistant turn is the last message with non-empty content.
            output = content.get("output") or content.get("content")
            if output:
                return str(output)
            messages = content.get("messages")
            if isinstance(messages, list):
                for message in reversed(messages):
                    message_content = getattr(message, "content", None)
                    if message_content:
                        return str(message_content)
            return ""
        return str(content)

    def _process_script(self, index: int, script: str) -> Tuple[int, Optional[str], Optional[str]]:
        if not isinstance(script, str) or not script.strip():
            return index, None, "Empty script"
        with self._rate_limiter.slot():
            try:
                # The compiled LangGraph agent expects a full message list so it can
                # reason through tool calls and return the final answer. Supplying an
                # "input" string alone triggers a fallback path that ignores the
                # source script. Passing the user script as the conversation keeps the
                # agent grounded in the actual content.
                agent_payload = {"messages": [{"role": "user", "content": script}]}
                result = self._agent.invoke(agent_payload)
            except Exception as exc:  # pragma: no cover - network errors
                return index, None, str(exc)
        return index, self._extract_content(result), None

    def run(
        self,
        df: pd.DataFrame,
        *,
        row_limit: Optional[int] = None,
        save_path: Optional[str] = None,
        use_tqdm: bool = True,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Process the DataFrame and return mutated copy plus run statistics."""

        working_df = df.copy()
        input_column = self._resolve_input_column(working_df)
        output_column = self.settings.output_column
        if output_column not in working_df.columns:
            working_df[output_column] = None

        if row_limit is not None and row_limit > 0:
            candidate_indices = list(working_df.index)[:row_limit]
        else:
            candidate_indices = list(working_df.index)

        rows_to_process = [
            idx
            for idx in candidate_indices
            if not pd.isna(working_df.at[idx, input_column])
            and str(working_df.at[idx, input_column]).strip()
        ]

        total_rows = len(rows_to_process)
        if total_rows == 0:
            return working_df, {"processed": 0, "errors": [], "input_column": input_column}

        batch_size = self.settings.batch_size
        num_batches = (total_rows + batch_size - 1) // batch_size

        stats_errors: List[int] = []
        processed_count = 0

        for batch_num in range(num_batches):
            start = batch_num * batch_size
            end = min((batch_num + 1) * batch_size, total_rows)
            batch_rows = rows_to_process[start:end]

            futures = {}
            with ThreadPoolExecutor(max_workers=self.settings.max_workers) as executor:
                for idx in batch_rows:
                    script_content = str(working_df.at[idx, input_column])
                    future = executor.submit(self._process_script, idx, script_content)
                    futures[future] = idx

                progress_bar = None
                if use_tqdm and tqdm is not None:
                    progress_bar = tqdm(total=len(batch_rows), desc=f"Batch {batch_num + 1}/{num_batches}")

                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        i, result, error = future.result(timeout=self.settings.request_timeout)
                    except TimeoutError:
                        error = f"Timeout: request exceeded {self.settings.request_timeout} seconds"
                        result = None
                        i = idx
                    if error:
                        working_df.at[i, output_column] = f"ERROR: {error}"
                        stats_errors.append(i)
                        status = "error"
                    else:
                        working_df.at[i, output_column] = result
                        status = "ok"
                        processed_count += 1

                    if progress_bar is not None:
                        progress_bar.update(1)
                        progress_bar.set_postfix({"row": i + 1, "status": status})

                    if progress_callback:
                        progress_callback({
                            "row_index": i,
                            "status": status,
                            "result": result,
                            "error": error,
                            "batch": batch_num + 1,
                            "batch_rows": len(batch_rows),
                            "total_rows": total_rows,
                        })

                if progress_bar is not None:
                    progress_bar.close()

            if save_path:
                working_df.to_pickle(save_path)

        stats = {
            "processed": processed_count,
            "errors": stats_errors,
            "total_rows": total_rows,
            "batches": num_batches,
            "input_column": input_column,
            "output_column": output_column,
        }
        return working_df, stats


def parse_synthetic_data(data_string: str) -> Dict[str, str]:
    """Extract tagged sections from agent output."""

    cleaned_string = data_string.replace("\\n", "\n")

    def _extract(pattern: str) -> str:
        match = re.search(pattern, cleaned_string, re.DOTALL)
        return match.group(1).strip() if match else ""

    return {
        "core_event": _extract(r"<CORE_EVENT>(.*?)</CORE_EVENT>"),
        "key_details": _extract(r"<KEY_DETAILS>(.*?)</KEY_DETAILS>"),
        "promo_purpose": _extract(r"<PROMO_PURPOSE>(.*?)</PROMO_PURPOSE>"),
    }


_FORMAT_CONFIG = {
    "zh": {
        "system": "你是专业营销号创作者，擅长根据指令和背景信息，用营销号语气风格创作文案。",
        "user_template": (
            "<指令开始>\n{promo}\n<指令结束>\n\n<背景信息开始>\n核心事件：\n{core}\n\n关键细节：\n{details}\n<背景信息结束>"
        ),
    },
    "en": {
        "system": "You are a professional short-form marketing copywriter who turns briefs and context into engaging scripts.",
        "user_template": (
            "<INSTRUCTION_START>\n{promo}\n<INSTRUCTION_END>\n\n<CONTEXT_START>\nCore event:\n{core}\n\nKey details:\n{details}\n<CONTEXT_END>"
        ),
    },
}


def format_instruction_first_openai(
    core_event: str,
    key_details: str,
    promo_purpose: str,
    generated_content: str,
    *,
    language: str = "zh",
) -> Dict[str, Any]:
    """Convert parsed agent output into instruction-first chat format."""

    config = _FORMAT_CONFIG.get(language, _FORMAT_CONFIG["zh"])
    user_content = config["user_template"].format(
        promo=promo_purpose.strip(),
        core=core_event.strip(),
        details=key_details.strip(),
    )
    return {
        "messages": [
            {"role": "system", "content": config["system"]},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": generated_content.strip()},
        ]
    }


def build_instruction_dataset(
    df: pd.DataFrame,
    *,
    script_column: str,
    raw_column: str,
    language: str = "zh",
    skip_errors: bool = True,
) -> List[Dict[str, Any]]:
    """Convert DataFrame rows into instruction-first records."""

    records: List[Dict[str, Any]] = []
    for idx in df.index:
        raw_value = df.at[idx, raw_column] if raw_column in df.columns else None
        if not isinstance(raw_value, str) or not raw_value.strip():
            continue
        if skip_errors and raw_value.startswith("ERROR:"):
            continue

        script_value = df.at[idx, script_column] if script_column in df.columns else ""
        if not isinstance(script_value, str) or not script_value.strip():
            continue

        parsed = parse_synthetic_data(raw_value)
        record = format_instruction_first_openai(
            core_event=parsed["core_event"],
            key_details=parsed["key_details"],
            promo_purpose=parsed["promo_purpose"],
            generated_content=script_value,
            language=language,
        )
        records.append(record)

    return records


__all__ = [
    "AgentPipeline",
    "AgentPipelineSettings",
    "LANGUAGE_PROMPTS",
    "parse_synthetic_data",
    "format_instruction_first_openai",
    "build_instruction_dataset",
]
