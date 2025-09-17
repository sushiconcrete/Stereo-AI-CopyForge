# Stereo AI CopyForge

Stereo AI CopyForge is a ReAct agent–driven data synthesis pipeline that converts marketing scripts into structured datasets for tone-mimicking and instruction-following fine-tuning (currently OpenAI-only). It combines OpenAI chat models with Tavily search to extract grounded summaries, key facts, and creative briefs from raw social-media style copy.

## Features
- **Agent pipeline**: LangGraph ReAct agent with Tavily search produces `<CORE_EVENT>`, `<KEY_DETAILS>`, and `<PROMO_PURPOSE>` annotations for each script.
- **Instruction dataset builder**: Converts annotated rows into instruction-first chat records ready for fine-tuning (JSONL or JSON).
- **Streamlit front-end**: "Stereo AI CopyForge" web UI with bilingual (EN/中文) controls for uploading CSVs and exporting structured JSONL.
- **Sampling utilities**: Command line helpers for running the pipeline on small subsets (see `generate_samples.py`).
- **Configurable rate limits**: Threaded execution with RPM throttling, timeouts, and progress reporting.

## Requirements
- Python 3.10+
- OpenAI API access (chat completions)
- Tavily API key

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration
Export the required API keys (or place them in a local `.env` file):

```bash
export OPENAI_API_KEY="sk-..."
export TAVILY_API_KEY="tvly-..."
```

Optional: `python-dotenv` automatically loads `.env` when modules are imported.

## Usage

### Streamlit front-end
```bash
streamlit run frontend.py
```
1. Choose interface language (English/中文) in the sidebar.
2. Provide OpenAI and Tavily keys.
3. Upload a CSV containing a marketing script column (default `脚本`).
4. Adjust batch, RPM, and output filename settings as needed.
5. Click **Run agent** to generate annotated JSONL and download it from the UI.

### Programmatic pipeline
```bash
python generate_samples.py --limit 3 --language zh
```
This loads `CSV/train311.csv`, runs the agent on the first three rows, and saves JSONL into `generated/agent_runs/`.

### Library usage
```python
from agent_pipeline import AgentPipeline, AgentPipelineSettings

settings = AgentPipelineSettings(language="zh", input_column="脚本")
pipeline = AgentPipeline(None, None, settings)
processed_df, stats = pipeline.run(df, row_limit=10)
```

## Repository layout
- `agent_pipeline.py` – core LangGraph pipeline, extraction helpers, and dataset builder.
- `Synthesizer.py` – CSV-to-instruction dataset converter.
- `frontend.py` – Streamlit UI (Stereo AI CopyForge).
- `generate_samples.py` – CLI driver for quick sampling runs.
- `generated/` – sample outputs (ignored by git).

## Development notes
- `.env` is ignored by git; do not commit API keys.
- When adding dependencies, update `requirements.txt` and document usage here.
- Prefer `rg` for searches when working in the repo.

## License
MIT (or update as appropriate).
