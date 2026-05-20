## 1. Project Setup and Configuration

- [x] 1.1 Create `src/coup_analysis/` package structure with `__init__.py` and subpackages
- [x] 1.2 Create `pyproject.toml` with project metadata and dependencies
- [x] 1.3 Create `requirements.txt` pinned dependencies for reproducibility
- [x] 1.4 Create `config/config.yaml` with paths, model settings, and agent personality ground-truth mapping
- [x] 1.5 Create `config/agent_personalities.csv` with Big Five ground-truth scores for all 10 agents
- [x] 1.6 Create `src/coup_analysis/run.py` entry point with `argparse` for specifying which RQ(s) to run

## 2. Data Ingestion Module

- [x] 2.1 Implement `data_ingestion/loader.py`: discover and load all 18 JSON game files from `scheduled/` using `pathlib`
- [x] 2.2 Implement `data_ingestion/parser.py`: parse `game_start` events
- [x] 2.3 Implement `data_ingestion/parser.py`: parse `turn_start` events
- [x] 2.4 Implement `data_ingestion/parser.py`: parse `dual_process` events
- [x] 2.5 Implement `data_ingestion/parser.py`: parse `action_announced` events
- [x] 2.6 Implement `data_ingestion/parser.py`: parse challenge, block, influence_lost, player_eliminated, game_over
- [x] 2.7 Implement `data_ingestion/parser.py`: extract `chat[]` array
- [x] 2.8 Implement `data_ingestion/build_dataset.py`: turn-level DataFrame
- [x] 2.9 Implement `data_ingestion/build_dataset.py`: interaction-level DataFrame
- [x] 2.10 Implement `data_ingestion/build_dataset.py`: chat-level DataFrame
- [x] 2.11 Add validation: check for correct row counts per game and log warnings
- [x] 2.12 Export processed DataFrames to Parquet and CSV

## 3. RQ1 — Gameplay Behavior Analysis

- [x] 3.1 Implement `rq1_gameplay/descriptive.py`: compute per-agent bluff rate, challenge rate, win rate, survival rate, and action distribution
- [x] 3.2 Implement `rq1_gameplay/descriptive.py`: generate summary table with per-agent descriptive statistics
- [x] 3.3 Implement `rq1_gameplay/regression.py`: fit base logistic regression (was_bluff ~ S1_weight + S2_weight) using `statsmodels.Logit`
- [x] 3.4 Implement `rq1_gameplay/regression.py`: fit challenge logistic regression (did_challenge ~ S1_weight + S2_weight + alive_opponents + actor_coins)
- [x] 3.5 Implement `rq1_gameplay/regression.py`: fit agreement interaction model with `S1_weight * agreed` term
- [x] 3.6 Implement `rq1_gameplay/regression.py`: extract coefficients, standard errors, p-values, pseudo-R², AIC into formatted tables
- [x] 3.7 Implement `rq1_gameplay/regression.py`: run bootstrap confidence intervals for regression coefficients

## 4. RQ2 — Personality Manifestation Analysis

- [x] 4.1 Implement `rq2_personality/ground_truth.py`: load `config/agent_personalities.csv` into DataFrame
- [x] 4.2 Implement `rq2_personality/bert_extractor.py`: aggregate all chat messages per agent into single documents
- [x] 4.3 Implement `rq2_personality/bert_extractor.py`: load pre-trained BERT model from HuggingFace and run inference for Big Five scores
- [x] 4.4 Implement `rq2_personality/bert_extractor.py`: quality check on BERT output (variance threshold, NaN detection)
- [x] 4.5 Implement `rq2_personality/correlation.py`: compute Pearson and Spearman correlation between predicted and ground-truth scores per trait
- [x] 4.6 Implement `rq2_personality/correlation.py`: compute full 10×10 cross-correlation matrix (5 predicted × 5 ground-truth)
- [x] 4.7 Implement `rq2_personality/correlation.py`: generate correlation table with confidence intervals and p-values

## 5. RQ3 — Social Dynamics Analysis

- [x] 5.1 Implement `rq3_social/llm_judge.py`: build structured prompt template for intent classification (Persuasion, Retaliation, Threat, Bluff, Alliance, Neutral)
- [x] 5.2 Implement `rq3_social/llm_judge.py`: implement async batch API caller with rate limiting and caching to `results/llm_judge_cache.json`
- [x] 5.3 Implement `rq3_social/llm_judge.py`: attach intent labels to chat-level DataFrame
- [x] 5.4 Implement `rq3_social/network.py`: build weighted directed graph with `networkx` — separate sub-graphs for challenges, attacks, blocks, chat
- [x] 5.5 Implement `rq3_social/network.py`: compute node-level metrics (in/out degree, betweenness centrality)
- [x] 5.6 Implement `rq3_social/analysis.py`: group comparison — t-test for Extraversion high/low vs persuasion rate
- [x] 5.7 Implement `rq3_social/analysis.py`: group comparison — t-test for Agreeableness high/low vs retaliation rate
- [x] 5.8 Implement `rq3_social/analysis.py`: lag-1 retaliation probability P(target at t+1 | was targeted at t)
- [x] 5.9 Implement `rq3_social/analysis.py`: build metagame retaliation probability matrix

## 6. Visualization Module

- [x] 6.1 Create `visualization/styles.py`: shared matplotlib/seaborn style configuration (fonts, colors, figure size, 300 DPI)
- [x] 6.2 Implement `visualization/plots.py`: bluff rate by agent bar chart — `figures/bluff_rate_by_agent.png`
- [x] 6.3 Implement `visualization/plots.py`: action distribution heatmap (agents × actions) — `figures/action_distribution.png`
- [x] 6.4 Implement `visualization/plots.py`: ROC curves for logistic regression models — `figures/roc_curves.png`
- [x] 6.5 Implement `visualization/plots.py`: personality correlation heatmap — `figures/personality_correlation.png`
- [x] 6.6 Implement `visualization/plots.py`: directed interaction network graph — `figures/interaction_network.png`
- [x] 6.7 Implement `visualization/plots.py`: metagame retaliation probability matrix — `figures/retaliation_matrix.png`
- [x] 6.8 Implement `visualization/tables.py`: export descriptive stats to LaTeX and CSV
- [x] 6.9 Implement `visualization/tables.py`: export regression results to LaTeX
- [x] 6.10 Implement `visualization/tables.py`: export correlation table to LaTeX and CSV

## 7. Report Generation and Integration

- [x] 7.1 Implement `visualization/report.py`: generate `results/report.md` with narrative findings, embedded table summaries, and figure references
- [x] 7.2 Integrate all modules in `run.py` CLI with `--rq1`, `--rq2`, `--rq3`, `--all` flags
- [x] 7.3 Add progress logging throughout pipeline (using `logging` module)
- [x] 7.4 Test end-to-end pipeline on all 18 game files