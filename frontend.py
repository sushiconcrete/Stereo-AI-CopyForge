"""Streamlit frontend for Stereo AI CopyForge."""
from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st

try:  # Prefer package-relative import when available
    from .agent_pipeline import (
        AgentPipeline,
        AgentPipelineSettings,
        LANGUAGE_PROMPTS,
        build_instruction_dataset,
    )
except ImportError:  # pragma: no cover - allows `python frontend.py`
    import sys

    PACKAGE_DIR = Path(__file__).resolve().parent
    if str(PACKAGE_DIR) not in sys.path:
        sys.path.insert(0, str(PACKAGE_DIR))
    from agent_pipeline import (  # type: ignore
        AgentPipeline,
        AgentPipelineSettings,
        LANGUAGE_PROMPTS,
        build_instruction_dataset,
    )


OUTPUT_DIR = Path(__file__).resolve().parent / "generated" / "agent_runs"

PRODUCT_NAME_EN = "Stereo AI CopyForge"
PRODUCT_TAGLINE_EN = (
    "A ReAct agent–driven data synthesis pipeline that converts marketing scripts "
    "into structured datasets for tone-mimicking and instruction-following fine-tuning "
    "(currently OpenAI-only)."
)
PRODUCT_NAME_ZH = "Stereo AI CopyForge"
PRODUCT_TAGLINE_ZH = (
    "基于 ReAct 代理的数据合成流水线，将营销脚本文案加工为可用于语气模仿"
    "与指令跟随微调的结构化数据集（目前仅支持 OpenAI 模型）。"
)

UI_TEXTS = {
    "en": {
        "page_title": f"{PRODUCT_NAME_EN} — Copywriting Dataset Studio",
        "title": PRODUCT_NAME_EN,
        "tagline": PRODUCT_TAGLINE_EN,
        "sidebar_header": "Connection setup",
        "sidebar_openai_label": "OpenAI API Key",
        "sidebar_tavily_label": "Tavily API Key",
        "sidebar_caption": "Keys stay in this session and are never uploaded.",
        "subheader": "Agent-generated structured JSONL",
        "file_uploader": "Upload a CSV containing script content",
        "agent_language_label": "Agent prompt language",
        "script_column_label": "Select script column",
        "output_column_label": "Column to store raw agent output",
        "limit_label": "Max rows to process (0 = all)",
        "batch_label": "Batch size",
        "workers_label": "Max worker threads",
        "rpm_label": "Requests per minute",
        "timeout_label": "Request timeout (seconds)",
        "model_label": "OpenAI model name",
        "temperature_label": "Model temperature",
        "tavily_results_label": "Tavily results per search",
        "output_filename_label": "Output JSONL filename",
        "run_button": "Run agent",
        "spinner": "Running agent… please wait.",
        "success_run": "Processing complete: {processed} rows processed, {failed} failed.",
        "fail_indices": "Failed row indices: {indices}",
        "records_error": "No valid records were generated. Please review the agent output.",
        "records_header": "Sample instruction record",
        "save_success": "JSONL saved to: {path}",
        "upload_success": "Loaded {rows} rows.",
        "upload_fail": "Failed to read CSV: {error}",
        "missing_openai": "Please enter the OpenAI API key in the sidebar.",
        "missing_tavily": "Please enter the Tavily API key in the sidebar.",
        "download_label": "Download JSONL",
        "upload_prompt": "Upload a CSV to configure and run the agent.",
        "footer_note": "Enter valid OpenAI and Tavily API keys in the sidebar before running.",
    },
    "zh": {
        "page_title": f"{PRODUCT_NAME_ZH} — 营销脚本数据合成工作台",
        "title": PRODUCT_NAME_ZH,
        "tagline": PRODUCT_TAGLINE_ZH,
        "sidebar_header": "连接配置",
        "sidebar_openai_label": "OpenAI API Key",
        "sidebar_tavily_label": "Tavily API Key",
        "sidebar_caption": "密钥仅保存在当前会话状态中，不会被上传。",
        "subheader": "代理生成结构化 JSONL",
        "file_uploader": "上传包含脚本文案的 CSV",
        "agent_language_label": "选择代理提示语言",
        "script_column_label": "选择脚本列",
        "output_column_label": "存储代理原始输出的列名",
        "limit_label": "最大处理行数（0 表示全部）",
        "batch_label": "批处理大小",
        "workers_label": "最大并发线程数",
        "rpm_label": "每分钟最大请求数",
        "timeout_label": "单请求超时时长（秒）",
        "model_label": "OpenAI 模型名称",
        "temperature_label": "模型温度",
        "tavily_results_label": "Tavily 搜索结果条数",
        "output_filename_label": "输出 JSONL 文件名",
        "run_button": "运行代理",
        "spinner": "代理生成中，请稍候…",
        "success_run": "处理完成：共处理 {processed} 条记录，失败 {failed} 条。",
        "fail_indices": "失败行索引：{indices}",
        "records_error": "未生成有效记录，请检查代理输出。",
        "records_header": "样例指令数据",
        "save_success": "JSONL 已保存至：{path}",
        "upload_success": "成功载入 {rows} 行数据。",
        "upload_fail": "读取 CSV 失败：{error}",
        "missing_openai": "请在侧边栏输入 OpenAI API Key。",
        "missing_tavily": "请在侧边栏输入 Tavily API Key。",
        "download_label": "下载 JSONL",
        "upload_prompt": "请上传 CSV 文件以配置并运行代理。",
        "footer_note": "运行前请确保已在侧边栏输入有效的 OpenAI 与 Tavily API Key。",
    },
}

LANGUAGE_LABELS = {
    "en": {"en": "English", "zh": "Chinese"},
    "zh": {"en": "英文", "zh": "中文"},
}

st.set_page_config(
    page_title=UI_TEXTS["en"]["page_title"], page_icon="🧩", layout="wide"
)

if "ui_language" not in st.session_state:
    st.session_state["ui_language"] = "en"


def _store_api_key(session_key: str, value: str) -> None:
    if value:
        os.environ[session_key] = value
        st.session_state[session_key] = value


def _jsonl_bytes(records: List[dict]) -> bytes:
    jsonl_buffer = io.StringIO()
    for record in records:
        json.dump(record, jsonl_buffer, ensure_ascii=False)
        jsonl_buffer.write("\n")
    return jsonl_buffer.getvalue().encode("utf-8")


def _save_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            json.dump(record, fh, ensure_ascii=False)
            fh.write("\n")


with st.sidebar:
    current_lang = st.selectbox(
        "Interface language / 界面语言",
        options=["en", "zh"],
        index=["en", "zh"].index(st.session_state["ui_language"]),
        format_func=lambda lang: "English" if lang == "en" else "中文",
    )
    st.session_state["ui_language"] = current_lang
    ui_sidebar = UI_TEXTS[current_lang]

    st.header(ui_sidebar["sidebar_header"])

    openai_default = st.session_state.get("OPENAI_API_KEY", "")
    tavily_default = st.session_state.get("TAVILY_API_KEY", "")

    openai_key = st.text_input(
        ui_sidebar["sidebar_openai_label"], type="password", value=openai_default
    )
    tavily_key = st.text_input(
        ui_sidebar["sidebar_tavily_label"], type="password", value=tavily_default
    )

    if openai_key != openai_default:
        _store_api_key("OPENAI_API_KEY", openai_key)
    if tavily_key != tavily_default:
        _store_api_key("TAVILY_API_KEY", tavily_key)

    st.caption(ui_sidebar["sidebar_caption"])

ui = UI_TEXTS[st.session_state["ui_language"]]

st.title(ui["title"])
st.markdown(ui["tagline"])

st.subheader(ui["subheader"])

uploaded_file = st.file_uploader(ui["file_uploader"], type=["csv"])

language_options = sorted(LANGUAGE_PROMPTS.keys())
default_index = language_options.index("en") if "en" in language_options else 0
selected_language = st.selectbox(
    ui["agent_language_label"],
    options=language_options,
    index=default_index,
    format_func=lambda lang: LANGUAGE_LABELS[st.session_state["ui_language"]].get(
        lang, lang
    ),
)

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:  # pragma: no cover - surfaced via UI
        st.error(ui["upload_fail"].format(error=exc))
        df = None
    else:
        st.success(ui["upload_success"].format(rows=len(df)))
else:
    df = None

if df is not None:
    columns = list(df.columns)
    default_col = "脚本" if "脚本" in columns else columns[0]

    input_column = st.selectbox(
        ui["script_column_label"],
        options=columns,
        index=columns.index(default_col),
    )
    output_column = st.text_input(ui["output_column_label"], value="train_raw")

    limit_rows = st.number_input(
        ui["limit_label"], min_value=0, value=0, step=1
    )
    batch_size = st.number_input(ui["batch_label"], min_value=1, value=30, step=1)
    max_workers = st.number_input(
        ui["workers_label"], min_value=1, value=16, step=1
    )
    rpm = st.number_input(ui["rpm_label"], min_value=1, value=1000, step=10)
    timeout = st.number_input(
        ui["timeout_label"], min_value=10, value=59, step=1
    )
    model_name = st.text_input(ui["model_label"], value="gpt-4.1-mini")
    temperature = st.slider(
        ui["temperature_label"], min_value=0.0, max_value=1.0, value=0.2, step=0.05
    )
    tavily_results = st.number_input(
        ui["tavily_results_label"], min_value=1, max_value=10, value=5, step=1
    )

    output_filename = st.text_input(
        ui["output_filename_label"],
        value=f"agent_{selected_language}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl",
    )

    run_button = st.button(ui["run_button"], type="primary")

    if run_button:
        openai_key = st.session_state.get("OPENAI_API_KEY", "")
        tavily_key = st.session_state.get("TAVILY_API_KEY", "")

        if not openai_key:
            st.error(ui["missing_openai"])
        elif not tavily_key:
            st.error(ui["missing_tavily"])
        else:
            settings = AgentPipelineSettings(
                language=selected_language,
                input_column=input_column,
                output_column=output_column,
                batch_size=int(batch_size),
                max_workers=int(max_workers),
                max_concurrent_requests=int(max_workers),
                requests_per_minute=int(rpm),
                request_timeout=float(timeout),
                model_name=model_name,
                temperature=float(temperature),
                tavily_max_results=int(tavily_results),
            )

            pipeline = AgentPipeline(
                openai_api_key=openai_key,
                tavily_api_key=tavily_key,
                settings=settings,
            )

            limit = int(limit_rows) if limit_rows > 0 else None

            with st.spinner(ui["spinner"]):
                processed_df, stats = pipeline.run(
                    df,
                    row_limit=limit,
                    use_tqdm=False,
                )

            st.success(
                ui["success_run"].format(
                    processed=stats["processed"], failed=len(stats["errors"])
                )
            )

            if stats["errors"]:
                st.warning(
                    ui["fail_indices"].format(indices=stats["errors"][:20])
                )

            records = build_instruction_dataset(
                processed_df,
                script_column=input_column,
                raw_column=output_column,
                language=selected_language,
            )

            if not records:
                st.error(ui["records_error"])
            else:
                st.markdown(f"### {ui['records_header']}")
                st.json(records[0])

                output_path = OUTPUT_DIR / output_filename
                _save_jsonl(records, output_path)
                st.success(ui["save_success"].format(path=output_path))

                st.download_button(
                    label=ui["download_label"],
                    data=_jsonl_bytes(records),
                    file_name=output_filename,
                    mime="application/json",
                )
else:
    st.info(ui["upload_prompt"])


st.markdown("---")
st.caption(ui["footer_note"])
