# 🔎 EDAgent — Autonomous Data Exploration Agent

**An agent that profiles, cleans, and visualizes any CSV — deciding what to do next
based on what it actually finds, not a fixed pipeline.**

Upload a dataset. The agent inspects it, investigates anything that looks off
(missing values, inconsistent categories, outliers), decides how to clean it,
generates the visualizations it thinks matter, and gives you a findings summary —
then you can ask follow-up questions and it reaches for more tools as needed.

---

## Why this is a genuine agent project, not a disguised script

The distinction that matters here: **the tools are fixed and tested, but the plan
is not.** Every operation (impute, detect outliers, run a normality test, generate
a chart) is a reliable, pre-written Python function — the agent never writes or
executes arbitrary code. What it *does* decide, autonomously, is:
- Which tool to call next, based on what the previous tool's output revealed
- Which imputation strategy fits a column (median for skewed data vs. mean for
  symmetric data — it checks skewness first, then decides)
- Which columns are worth visualizing, and which chart type fits
- When it has gathered enough to stop and summarize

This is a deliberate reliability trade-off: bounded tool-calling agents are far
less likely to fail mid-demo than agents that generate and execute free-form code.
The full reasoning trace (every tool call, its input, and its output) is shown in
the UI, so nothing is a black box.

## Architecture

```
┌─────────────────────┐
│ CSV (upload or        │  Any dataset — a bundled deliberately-messy sample
│ bundled sample)        │  is included so the project works out of the box
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│ src/eda_session.py     │  Stateful session holding the working dataframe.
│                        │  Every method is a tested, bounded operation:
│                        │  profiling, cleaning, stats tests, chart generation.
└──────────┬───────────┘
           │  wrapped as
           ▼
┌─────────────────────┐
│ src/tools.py            │  LangChain StructuredTool objects — each with a
│                        │  clear description telling the agent when to use it
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│ src/agent.py            │  Tool-calling agent (LangChain + Groq Llama 3.3)
│                        │  with a system prompt defining the general EDA
│                        │  approach, without scripting exact steps
└──────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│ app.py (Streamlit)     │  Upload/sample data, run autonomous exploration,
│                        │  see the full tool-call trace + generated charts,
│                        │  ask follow-up questions
└─────────────────────┘
```

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Agent framework | LangChain `create_tool_calling_agent` + `AgentExecutor` | Standard tool-calling pattern, reliable with function-calling-capable models |
| LLM | Groq — Llama 3.3 70B | Free tier, fast inference, solid native function-calling support |
| Tools | Fixed Python functions (pandas/scipy/matplotlib) wrapped as `StructuredTool` | Bounded and reliable — the agent picks the plan, not arbitrary code |
| UI | Streamlit | Fast to build, free hosting, renders the tool-call trace clearly |

## Project structure

```
eda-agent/
├── app.py                          # Streamlit UI
├── requirements.txt
├── .env.example
├── .streamlit/secrets.toml.example
├── data/
│   ├── generate_sample_data.py     # Generates a deliberately messy sample CSV
│   └── sample_messy_sales.csv      # Bundled sample (missing values, outliers,
│                                    # inconsistent casing, duplicates — on purpose)
└── src/
    ├── eda_session.py              # Stateful dataframe + all analysis/cleaning ops
    ├── tools.py                    # LangChain tool wrappers
    └── agent.py                    # Agent executor + system prompt
```

## Running it locally

```bash
git clone https://github.com/workkrishnpatel/eda-agent.git
cd eda-agent
python -m venv venv
venv\Scripts\Activate.ps1          # Windows PowerShell
# source venv/bin/activate          # macOS/Linux

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# 1. (Optional — already included) regenerate the sample dataset
python data/generate_sample_data.py

# 2. Add your free Groq API key
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
notepad .streamlit\secrets.toml
# paste your key, save as plain UTF-8 (not "UTF-8 with BOM")

# 3. Launch the app
streamlit run app.py
```

Get a free Groq API key at **[console.groq.com/keys](https://console.groq.com/keys)**.

## Deploying (Streamlit Community Cloud — free)

1. Push this repo to GitHub (the sample dataset is small and committed, so no data
   prep step is needed at deploy time).
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app → select this
   repo, branch `main`, main file `app.py`.
3. In Advanced settings → Secrets, add:
   ```toml
   GROQ_API_KEY = "your-key-here"
   ```
4. Deploy.

## What to try

- Click **"Use bundled sample dataset"**, then **"Run autonomous exploration"** —
  watch it discover the inconsistent category casing (12 variants → 5 clean
  categories), the skewed price distribution with real outliers, and missing
  values across several columns, entirely on its own.
- Ask a follow-up: *"show me a boxplot of price grouped by category"* or *"is
  customer age normally distributed?"* — the agent reaches for exactly the tool
  that question needs.
- Upload your own CSV and see how the plan adapts to a completely different
  dataset shape.

## Extending this project

- Add a tool for chi-square tests between two categorical columns.
- Add a "download cleaned CSV" button so the agent's cleaning work is exportable.
- Add a tool that fits a quick baseline model (e.g. a single decision tree) and
  reports feature importance, extending this from EDA into light modeling.
- Swap the fixed-tool design for a constrained code-execution sandbox, if you want
  to explore the reliability trade-offs of a more flexible (but riskier) agent.

## License

MIT — free to use, modify, and build on.
