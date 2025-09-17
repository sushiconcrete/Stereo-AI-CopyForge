# Stereo AI CopyForge

Stereo AI CopyForge is a ReAct agent–driven pipeline that restructures marketing scripts into instruction datasets for tone mimicry and instruction-following fine-tuning. It currently targets OpenAI chat models and enriches each row with Tavily-grounded context.

## Highlights
- **LangGraph agent**: Produces `<CORE_EVENT>`, `<KEY_DETAILS>`, and `<PROMO_PURPOSE>` blocks using OpenAI + Tavily.
- **Dataset builder**: Converts agent output into instruction-first JSON/JSONL records.
- **Streamlit UI**: Bilingual (EN/中文) front-end for CSV upload, parameter tuning, and JSONL download.
- **Batch controls**: Threaded execution with configurable RPM limits and timeouts.
- **CLI utility**: `generate_samples.py` processes the first *N* rows for quick spot checks.

## Quick start
1. **Install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Provide credentials** (env vars or `.env`)
   ```bash
   export OPENAI_API_KEY="sk-..."
   export TAVILY_API_KEY="tvly-..."
   ```
3. **Launch Streamlit UI**
   ```bash
   streamlit run frontend.py
   ```
   - Choose interface language, supply API keys, upload a CSV (default script column `脚本`), adjust batch/RPM, then run the agent to export JSONL.
4. **Run via CLI**
   ```bash
   python generate_samples.py --limit 3 --language zh
   ```
   Outputs are written to `generated/agent_runs/`.

## Module overview
- `agent_pipeline.py` – LangGraph pipeline, parsing helpers, dataset builder.
- `frontend.py` – Stereo AI CopyForge Streamlit interface.
- `generate_samples.py` – CLI entry for sampling runs.
- `generated/` – sample outputs (git-ignored).

## Notes
- Requires Python ≥3.10, OpenAI API access, and a Tavily API key.
- `.env` is ignored; do not commit secrets.
- Update `requirements.txt` when introducing new dependencies.
- CopyForge does not audit or assume responsibility for the datasets you process—ensure you have rights to any content you submit.

## License
MIT (update as needed).
