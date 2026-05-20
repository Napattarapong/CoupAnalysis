## Context

We have 18 JSON game logs from a Coup experiment using a Balanced Incomplete Block Design (BIBD) with 10 distinct LLM-powered agents. Each agent has a dual-process cognitive architecture (System 1 / System 2 weights) and assigned Big Five personality traits embedded in their system prompt. The game logs contain structured events (turns, dual-process decisions, actions, challenges, blocks, eliminations) and unstructured chat messages between agents. Currently no analysis pipeline exists — the research proposal (see `proposal.md`) defines three research questions requiring a modular, reproducible Python pipeline.

**Data structure (per game JSON):**
- `game_id`: unique identifier
- `events[]`: chronological game events including:
  - `game_start`, `turn_start` with player status (coins, influence, alive)
  - `dual_process` with `s1_weight`, `s2_weight`, `decision_type`, `chosen_system`, `s1_decision`/`s2_decision`
  - `action_announced` with `was_bluff`, `actual_cards`
  - `challenge`, `influence_lost`, `challenge_result`, `action_resolved`
  - `player_eliminated`, `game_over` with `winner`
- `chat[]`: chat messages with `sender`, `message`, `to`, `turn`, `phase`

**Constraint:** No standalone agent configuration files exist. Agent personality and system prompt parameters must be documented separately or inferred from the `s1_weight` values across games.

## Goals / Non-Goals

**Goals:**
- Build a modular Python package `coup_analysis` under `src/`
- Implement data ingestion that loads 18 JSON game logs into structured pandas DataFrames (turn-level, interaction-level, chat-level)
- Create three analysis modules corresponding to RQ1, RQ2, RQ3
- Generate descriptive statistics, regression models, correlation tables, and publication-quality visualizations
- Use `pathlib` for all path operations ensuring cross-platform reproducibility
- Produce final output to `results/` (tables/csv) and `figures/` (PNG/PDF)

**Non-Goals:**
- Not a web service or API — standalone CLI tool
- Not re-running game simulations — purely analytical
- Not implementing a custom BERT model — will use pre-trained models via HuggingFace
- Not implementing a custom LLM judge — will use OpenAI API or local model via API
- No real-time data processing

## Decisions

| Decision | Choice | Rationale | Alternatives Considered |
|---|---|---|---|
| **Project structure** | `src/coup_analysis/` with subpackages per RQ | Clear separation of concerns; each RQ is independently runnable | Monolithic single script (rejected: poor maintainability) |
| **Data representation** | Parquet files for processed DataFrames, CSV for human-readable exports | Parquet is fast, columnar, preserves dtypes; CSV for peer review | SQLite (rejected: overkill for 600–700 turn records) |
| **Logistic regression** | `statsmodels.Logit` with robust standard errors | Provides summary tables with p-values, AIC, pseudo-R² | scikit-learn LogisticRegression (rejected: no inferential stats) |
| **NLP personality extraction** | HuggingFace `transformers` with `bert-base-personality` or similar fine-tuned model | Pre-trained models available; no need for custom training | Training a new model from scratch (rejected: no labeled data) |
| **LLM judge for RQ3** | Async batch processing via OpenAI API with structured prompt + JSON mode | Fast, reproducible, cost-effective | Using a local model (rejected: inconsistent quality); manual annotation (rejected: not scalable) |
| **Network analysis** | `networkx` with weighted directed edges | Well-documented, integrates with matplotlib for visualization | igraph (rejected: less Pythonic API) |
| **Path handling** | `pathlib.Path` throughout | OS-agnostic, zero configuration per machine | `os.path.join` (rejected: error-prone across platforms) |
| **Configuration** | `config.yaml` in project root | Single source of truth for paths, model names, API keys | Hardcoded paths (rejected: not reproducible) |

## Risks / Trade-offs

| Risk | Mitigation |
|---|---|
| **BERT personality model may not generalize** to short game-chat text | Fallback: use LIWC-style lexicon analysis or prompt-based LLM personality scoring |
| **LLM judge API costs** for 600+ chat turns | Estimate ~150K tokens total (~$0.30 for GPT-4o-mini); cache results locally |
| **Small sample size** (18 games, 10 agents) limits statistical power | Use bootstrap confidence intervals; report effect sizes alongside p-values |
| **No ground-truth personality scores** discoverable in workspace | Document agent `s1_weight` signatures as proxy profiles; reach out to experiment designer for agent config files |
| **Dual-process agreement** (both systems agree) reduces variance in `chosen_system` | Include interaction term `S1 × S2` and agreement dummy in regression; do sub-group analysis on disagreement turns |
