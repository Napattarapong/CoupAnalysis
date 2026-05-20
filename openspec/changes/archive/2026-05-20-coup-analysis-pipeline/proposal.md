## Why

We have a complete dataset of 18 Coup game logs (10 agents, BIBD design) with rich information on agent behavior, chat messages, and game states — but no analysis pipeline to extract insights. Without a structured, reproducible Python pipeline, we cannot answer the research questions about cognitive architecture, personality manifestation, and emergent social behaviors in LLM-driven agents. This change builds the full analysis pipeline to transform raw JSON game logs into publishable statistical results.

## What Changes

- Create a Python project with `pathlib`-based cross-platform architecture
- Implement a JSON data parser to load and validate game logs
- Build analysis modules for three research questions:
  - **RQ1**: Logistic regression modeling of System 1 / System 2 weights on bluff/challenge behavior
  - **RQ2**: BERT-based NLP pipeline to extract Big Five personality scores and correlate with ground-truth prompts
  - **RQ3**: LLM-as-a-Judge annotation pipeline for intent classification and directed-graph network analysis
- Generate descriptive statistics, inferential models, correlation analyses, and visualization outputs
- Produce a final results summary (tables, figures) suitable for publication

## Capabilities

### New Capabilities
- `data-ingestion`: Parse raw JSON game logs into structured pandas DataFrames with turn-level and interaction-level granularity
- `rq1-gameplay-analysis`: Logistic regression models analyzing how System 1/System 2 weights predict bluff, challenge, and action distribution
- `rq2-personality-analysis`: BERT-based NLP extraction of Big Five personality scores with Pearson/Spearman correlation against ground-truth system prompts
- `rq3-social-dynamics`: LLM-as-a-Judge intent classification pipeline and directed-graph network analysis for emergent social behaviors
- `visualization`: Generate publication-quality tables and figures for all three research questions

### Modified Capabilities
*(No existing specs to modify — this is the initial pipeline build.)*

## Impact

- **New code**: Python package under `src/coup_analysis/` with modular subpackages for each RQ
- **Dependencies**: pandas, statsmodels, scikit-learn, transformers (PyTorch), networkx, matplotlib/seaborn, openai (LLM judge)
- **Data**: Reads from `scheduled/` directory (JSON game logs), outputs to `results/` and `figures/`
- **Reproducibility**: Full `requirements.txt`, `pathlib`-based paths, and clear entry points via `run.py` or Makefile