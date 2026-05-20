# Coup Arena — Complete Analysis Methodology

> *Step-by-step guide from raw game logs to all 17 significant findings*
> *For reproducibility, peer review, and team onboarding*

---

## Table of Contents

1. [Data Sources](#1-data-sources)
2. [Data Ingestion Pipeline](#2-data-ingestion-pipeline)
3. [RQ1: Cognitive Architecture Analysis](#3-rq1-cognitive-architecture-analysis)
4. [RQ2: Personality Detection](#4-rq2-personality-detection)
5. [RQ3: Social Dynamics](#5-rq3-social-dynamics)
6. [RQ4: Condition Comparison](#6-rq4-condition-comparison)
7. [LLM Judge Pipeline](#7-llm-judge-pipeline)
8. [Statistical Methods](#8-statistical-methods)
9. [How to Reproduce Everything](#9-how-to-reproduce-everything)
10. [Finding-by-Finding Provenance](#10-finding-by-finding-provenance)

---

## 1. Data Sources

### 1.1 Raw Game Logs

| Source | Location | Count | Description |
|--------|----------|:-----:|-------------|
| Condition A (Old) | `scheduled/game_*.json` | 18 | Conservative prompts, 1.2% bluff rate |
| Condition B (New) | `newlogs/game_*.json` | 18 | Permissive prompts, 10.9% bluff rate |

### 1.2 Agent Configurations

Each of the 10 agents is defined by three components:

1. **System prompt** — Big Five scores (1–5 scale), behavioral description, cognitive style
2. **S1_WEIGHT** — Probability of System 1 (0.10–0.85)
3. **TEMPERATURE** — LLM sampling temperature (0.5–0.95)

The full agent profiles are documented in:
- `config/agent_personalities.csv` — Big Five ground truth (0–1 normalized)
- Inline in the game JSON logs (under each `game_start` event)

### 1.3 Game Log Schema

Each JSON log contains:

```
game_id           : str  (e.g., "20260519_130609_577497")
memory_enabled    : bool
events[]          : list of game events
  type            : str  (game_start, turn_start, dual_process, action_announced, etc.)
  player          : str
  turn            : int
  s1_weight       : float (0–1)
  s2_weight       : float (inferred as 1-s1_weight)
  agreed          : bool
  chosen_system   : str  ("s1", "s2", "agreed")
  was_bluff       : bool
  action          : str
  target          : str or null
  actual_cards[]  : list of str
  winner          : str
chat[]            : list of chat messages
  sender          : str
  message         : str
  to              : str or null
  turn            : int
  phase           : str  ("pre_action", "pre_challenge", "pre_block")
```

### 1.4 Key Structural Difference

Condition A logs store only `s1_weight`. Condition B stores only `s1_weight`. In both cases, **s2_weight is not stored in the raw JSON** but is inferred during parsing:

```
s2_weight = 1.0 - s1_weight   # when s2_weight is absent
```

This is handled in `src/coup_analysis/data_ingestion/parser.py`, function `parse_dual_process()`.

---

## 2. Data Ingestion Pipeline

### 2.1 Entry Point

```bash
python src/coup_analysis/run.py --data-only
```

### 2.2 Module: `loader.py`

**File:** `src/coup_analysis/data_ingestion/loader.py`

**What it does:**
1. `discover_game_files(data_dir)` — globs `game_*.json` from the specified directory
2. `load_game_file(path)` — reads and parses JSON, skips malformed files with warning
3. `load_all_games(data_dir)` — returns list of parsed game dicts

**Key design decision:** Uses `pathlib.Path` throughout for cross-platform compatibility.

### 2.3 Module: `parser.py`

**File:** `src/coup_analysis/data_ingestion/parser.py`

**Eight parsing functions:**
- `parse_game_meta(game)` — extracts `game_id`, `memory_enabled`
- `parse_game_start(event)` — player names and initial cards
- `parse_turn_start(event)` — active player, per-player status (coins, influence, alive)
- `parse_dual_process(event, turn)` — S1/S2 weights, decisions, agreement status
- `parse_action_announced(event, turn)` — action, target, `was_bluff`, actual cards
- `parse_challenge(event, turn)` — challenger, target, action
- `parse_influence_lost(event, turn)` — which player lost which card
- `parse_chat_messages(game_id, chat_list)` — all chat records

### 2.4 Module: `build_dataset.py`

**File:** `src/coup_analysis/data_ingestion/build_dataset.py`

**Produces three DataFrames:**

#### Turn-level DataFrame
- **File:** `results/data/turns.parquet`
- **Structure:** 1 row per turn per game
- **Columns (68 total):** game_id, turn, active_player, per-player status (coins, influence_count, alive), s1_weight, s2_weight, chosen_system, agreed, action, was_bluff, actual_cards, challenge info, influence lost, winner
- **Key for analysis:** The `was_bluff` column is the dependent variable for RQ1 logistic regression

```
Generation logic:
  for each game:
    for each event:
      if type == "turn_start":    store player status
      if type == "dual_process":  store S1/S2 weights and decisions
      if type == "action_announced":  store action and was_bluff
      if type == "challenge":     store challenger info
      if type == "game_over":     store winner
  flatten into single row per turn
```

#### Interaction-level DataFrame
- **File:** `results/data/interactions.parquet`
- **Columns:** game_id, turn, actor, target, interaction_type, action
- **Types:** challenge, attack (Assassin/Coup/Captain/Steal), chat_directed

#### Chat-level DataFrame
- **File:** `results/data/chat.parquet`
- **Columns:** game_id, turn, phase, sender, recipient, message
- **Size:** 3,331 rows (Old) + 4,211 rows (New) = 7,542 total

### 2.5 Running on Different Data

```bash
# Condition A
python src/coup_analysis/run.py --data-dir scheduled

# Condition B
python src/coup_analysis/run.py --data-dir newlogs

# No export (faster for analysis)
python src/coup_analysis/run.py --data-dir newlogs --no-export
```

---

## 3. RQ1: Cognitive Architecture Analysis

### 3.1 Descriptive Statistics

**Module:** `src/coup_analysis/rq1_gameplay/descriptive.py`

**Function:** `compute_descriptive_stats(turns)`

**Step-by-step:**
1. For each agent in the turn DataFrame:
   - Count actions (rows where `active_player == agent`)
   - Count bluffs (sum of `was_bluff` for that agent's actions)
   - Calculate **bluff rate** = `n_bluffs / n_actions`
   - Calculate **challenge rate** from challenge decision columns
   - Calculate **win rate** from `winner` column
   - Calculate **survival rate** from last-turn alive status
   - Calculate **action distribution** (proportion of each action type)
2. Return DataFrame with all metrics

**Output:** `results/tables/descriptive_stats.csv` and `.tex`

### 3.2 Logistic Regression — Bluff Model

**Module:** `src/coup_analysis/rq1_gameplay/regression.py`

**Function:** `fit_bluff_model(turns)`

**Step-by-step:**
1. **Filter data:** Select rows where `active_player` is not null AND `was_bluff` is not null
2. **Cast types:** Convert `was_bluff` to int (0/1), convert `s1_weight` to numeric
3. **Drop missing:** Remove rows with null S1_weight or was_bluff
4. **Fit model:** `statsmodels.formula.api.logit("was_bluff ~ S1_weight", data)`
5. **Extract:** Coefficients, standard errors, z-values, p-values, pseudo-R², AIC

**Equation (Condition B):**
```
logit(P(bluff)) = -2.80 + 1.49 × S1_weight

Interpretation: A one-unit increase in S1 weight increases the
log-odds of bluffing by 1.49 (OR = 4.41).
```

**Key finding:** Model is significant only with sufficient bluffs (Condition B, p = 0.015). With 8 bluffs (Condition A), p = 0.701.

### 3.3 Bootstrap Confidence Intervals

**Function:** `bootstrap_bluff_coefficients(turns, n_iterations=1000)`

**Step-by-step:**
1. For 1,000 iterations:
   a. Resample data WITH replacement (same size as original)
   b. Fit logistic regression on resampled data
   c. Store coefficients
2. Compute 2.5th and 97.5th percentiles for 95% CI
3. Report mean and CI for each coefficient

**Result (Condition B):**
```
Intercept: mean = -2.82, 95% CI = [-3.49, -2.22]
S1_weight: mean = 1.48, 95% CI = [0.29, 2.65]  ← does NOT cross zero
```

### 3.4 Challenge Model

**Function:** `fit_challenge_model(turns)`

**Step-by-step:**
1. Find rows with challenge decision data
2. Compute `did_challenge` from the chosen system's decision
3. Add control variables: alive_opponents, actor_coins
4. Fit: `logit("did_challenge ~ S1_weight + alive_opponents + actor_coins", data)`

### 3.5 System Disagreement Analysis

**Manual analysis (not in pipeline):**
1. Split turns into `agreed == True` and `agreed == False`
2. Compute bluff rate for each group
3. When disagreed, check `chosen_system` for S1 vs S2 win rate

**Result:**
```
Agreed:     353 turns, bluff rate = 0.28%
Disagreed:  315 turns, bluff rate = 1.90%  (6.8x higher)
S1 chosen:  212/315 (67.3%)
S2 chosen:  103/315 (32.7%)
```

---

## 4. RQ2: Personality Detection

### 4.1 Ground Truth Loading

**Module:** `src/coup_analysis/rq2_personality/ground_truth.py`

**File:** `config/agent_personalities.csv`

**Format:**
```
agent,openness,conscientiousness,extraversion,agreeableness,neuroticism
Blaze,0.5,0.5,1.0,0.0,0.5
...
```

Scores normalized from 1–5 scale to 0–1: `normalized = (raw - 1) / 4`

### 4.2 Method 1: BERT

**Module:** `src/coup_analysis/rq2_personality/bert_extractor.py`

**Step-by-step:**
1. `aggregate_chat_per_agent(chat)` — concatenate all messages per agent
2. Load `Minej/bert-base-personality` from HuggingFace
3. Tokenize each agent's aggregated text (max_length=512)
4. Run inference, apply sigmoid to logits → scores in [0, 1]
5. Quality check: flag if variance < 0.01 for any trait

**Result:** All 5 traits variance < 0.01. Scores clustered tightly around 0.50.

### 4.3 Method 2: Behavioral Proxy

**Module:** `src/coup_analysis/rq2_personality/behavioral_proxy.py`

**Step-by-step:**
1. **Feature extraction** per message:
   - `msg_length` — character count
   - `word_count` — word count
   - `sentiment` — (positive_words - negative_words) / total_sentiment_words
     - Positive word list: good, great, nice, happy, love, safe, peace, friend, trust, etc.
     - Negative word list: bad, worse, terrible, hate, threat, danger, lose, revenge, etc.
   - `first_person_rate` — ("I", "me", "my", "mine", "myself") / word_count
   - `question_rate` — count("?") / word_count
   - `exclamation_rate` — count("!") / word_count
   - `threat_score` — count of threat keywords (remember, regret, revenge, target, destroy, etc.)
   - `cooperation_score` — count of cooperation keywords (ally, alliance, trust, friend, help, etc.)
2. **Aggregation** per agent (mean and std for each feature) → 16-dim profile
3. **Correlation** with ground truth via Pearson r → 80 feature-trait pairs
4. **Best proxy:** For each trait, pick the feature with highest |r|

**Output:** `results/tables/behavioral_correlations.csv`

### 4.4 Method 3: GPT Direct

**Module:** `src/coup_analysis/rq2_personality/gpt_judge.py`

**Step-by-step:**
1. Concatenate all messages per agent (max 4,000 chars)
2. Send to GPT-4o-mini with system prompt asking for Big Five scores (1–5)
3. Parse JSON response: `{"O": int, "C": int, "E": int, "A": int, "N": int, "reasoning": str}`
4. Convert to 0–1: `(score - 1) / 4`
5. Cache at `results/cache/gpt_personality.json`

**System prompt (direct):**
```
You are a personality psychologist analyzing chat messages from a game of Coup.
Rate the player on the Big Five (1-5). Return JSON.
```

### 4.5 Method 4: GPT Pairwise (Bradley-Terry)

**Module:** `src/coup_analysis/rq2_personality/gpt_judge.py`

**Step-by-step:**
1. Generate all C(10,2) = 45 agent pairs
2. For each pair × 5 traits = 225 comparisons:
   a. Randomize order (A/B position bias mitigation)
   b. Send both agents' chat to GPT-4o-mini
   c. Ask "Which player shows MORE [trait]?"
   d. Parse "A", "B", or "TIE"
3. Build 10×10 preference matrix per trait
4. Fit Bradley-Terry model via MLE:
   ```
   P(i beats j) = pi_i / (pi_i + pi_j)
   minimize: -Σ w_ij * log(pi_i / (pi_i + pi_j))
   ```
5. Min-max normalize scores to [0, 1]

### 4.6 Method 5: GPT Multi-Turn

**Module:** `src/coup_analysis/rq2_personality/gpt_judge.py`

**Step-by-step:**
1. **Turn 1:** Send all agent chat with analysis prompt → GPT analyzes communication style
2. **Turn 2:** Send analysis + scoring prompt → GPT assigns scores with quoted evidence
3. **Turn 3:** Send scores + reflection prompt → GPT adjusts for game-strategy confounds
4. Use Turn 3 scores (or Turn 2 as fallback)

### 4.7 Correlation Computation

**Module:** `src/coup_analysis/rq2_personality/correlation.py`

**Functions:**
- `compute_per_trait_correlation(predicted, ground_truth)` — Pearson r and Spearman ρ per trait
- `compute_cross_correlation_matrix(predicted, ground_truth)` — 5×5 matrix

**Statistics reported:** r, p-value, 95% CI for each method-trait pair.

### 4.8 Method Comparison (Triangulation)

**Module:** `src/coup_analysis/rq2_personality/triangulation.py`

**Functions:**
- `compute_method_accuracy(gt, method_scores)` — Pearson r, MAE per method per trait
- `rank_methods(accuracy)` — mean Pearson r across 5 traits
- `plot_method_comparison(accuracy)` — grouped bar chart
- `export_method_tables(accuracy, ranking)` — CSV + LaTeX

**Output:** `results/tables/method_accuracy.csv`, `results/tables/method_ranking.csv`

---

## 5. RQ3: Social Dynamics

### 5.1 Retaliation Analysis

**Module:** `src/coup_analysis/rq3_social/analysis.py`

**Function:** `compare_agreeableness_retaliation(chat, personality_scores)`

**Step-by-step:**
1. For each agent, compute retaliation rate from LLM judge intents:
   - `retaliation_rate = count("Retaliation" intent) / total_messages`
2. Split agents by Agreeableness (median split)
3. Perform independent t-test between high-A and low-A groups
4. Report t-statistic, p-value, group means

**Function:** `compute_lag1_retaliation_probability(interactions)`

**Step-by-step:**
1. Sort interactions by game_id and turn
2. For each turn t:
   - Record all actors and targets
   - If current actor was a target at turn t-1, count as retaliation opportunity
   - If current actor targets someone who targeted them at t-1, count as retaliation event
3. Compute P(retaliation) = events / opportunities for each agent pair

### 5.2 Phase-Dependent Communication

**Step-by-step:**
1. Load LLM judge cache from `results/cache/llm_judge_cache.json`
2. Parse each key to extract: game_id, turn, sender, phase
3. Group by phase (pre_action, pre_challenge, pre_block)
4. Compute intent distribution per phase
5. Chi-square test for phase × intent association

**Run with:** Custom script (not in pipeline)

### 5.3 Challenge Accuracy

**Step-by-step:**
1. From turn DataFrame, select rows with `challenge_challenger` not null
2. For each challenge, find the challenged action's `was_bluff` on the same turn
3. `challenger_won = (was_bluff == True)`
4. Compute `accuracy = correct_challenges / total_challenges`

### 5.4 Network Analysis

**Module:** `src/coup_analysis/rq3_social/network.py`

**Functions:**
- `build_interaction_graph(interactions, interaction_type)` — weighted DiGraph
- `compute_node_metrics(G)` — in/out degree, betweenness, closeness
- `build_all_subgraphs(interactions)` — one graph per interaction type

### 5.5 LLM Judge Intent Classification

**Module:** `src/coup_analysis/rq3_social/llm_judge.py`

**Function:** `classify_messages(chat)`

**Step-by-step:**
1. For each chat message, build prompt with system + user content
2. Send to GPT-4o-mini with JSON mode
3. Parse response: `{"intents": ["Persuasion", ...], "confidence": 0.0-1.0}`
4. Cache at `results/cache/llm_judge_cache.json`

**System prompt:**
```
You are a social-intent classifier analyzing chat messages from Coup.
Classify into: Persuasion, Retaliation, Threat, Bluff, Alliance, Neutral.
Return JSON.
```

**Current cache:** 2,326 messages (Condition A). Condition B not yet classified.

---

## 6. RQ4: Condition Comparison

### 6.1 Paired T-Test

**Step-by-step (script run manually):**
1. For each of 10 agents, compute bluff rate in Condition A and Condition B
2. Compute paired difference: `Δ = rate_B - rate_A`
3. Perform paired t-test: `t = mean(Δ) / (std(Δ) / sqrt(n))`
4. Result: `t(9) = -4.760, p = 0.001`

### 6.2 Personality Moderation of Condition Effect

**Step-by-step (script run manually):**
1. For each agent, compute Δ (bluff rate increase)
2. Compute Pearson r between Δ and each Big Five trait
3. Significant finding: `Δ ~ Neuroticism: r = 0.638, p = 0.047`
4. Group comparison: Low A vs High A mean increase (13.4% vs 8.3%)

### 6.3 S1 Weight × Condition Interaction

This analysis compares the bluff model coefficient between conditions:

| Condition | S1 β | p | 95% CI | N bluffs |
|-----------|:----:|:-:|:------:|:--------:|
| A (Conservative) | 0.555 | 0.701 | [-4.29, 5.33] | 8 |
| B (Permissive) | **1.485** | **0.015** | **[0.29, 2.65]** | 48 |

**Interpretation:** S1 weight predicts bluffing only when the base rate of bluffing is high enough for the model to detect it.

---

## 7. LLM Judge Pipeline

### 7.1 Architecture

```
Game Log Chat Messages
        │
        ▼
  classify_messages()      ← src/coup_analysis/rq3_social/llm_judge.py
        │
        ▼
  GPT-4o-mini API call     ← temperature=0, json_object response
        │
        ▼
  Parse JSON: {intents: [...], confidence: float}
        │
        ▼
  Cache to results/cache/llm_judge_cache.json
```

### 7.2 Cache Key Format

```
{game_id}_{turn}_{sender}_{phase}
Example: "20260519_130609_577497_1_Vex_pre_action"
```

### 7.3 Run on New Data

```bash
$env:OPENAI_API_KEY = "sk-or-..."
$env:OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
python src/coup_analysis/run.py --rq3 --data-dir newlogs --no-export
```

Estimated cost for 4,211 new messages: ~$0.50

---

## 8. Statistical Methods

### 8.1 Logistic Regression

**Library:** `statsmodels.formula.api.logit`

**Assumptions:**
- Binary dependent variable (bluff = 1/0, challenge = 1/0)
- Observations are independent (conservative, since same agents appear in multiple games)
- No perfect multicollinearity (S1_weight only, since S2 = 1 - S1)

**Model fit assessment:**
- Pseudo-R² (McFadden): 0.020 for best model
- LLR p-value: 0.014 for best model
- AIC for model comparison

### 8.2 Pearson/Spearman Correlation

**Library:** `scipy.stats.pearsonr`, `scipy.stats.spearmanr`

**Used for:**
- Behavioral proxy features vs ground-truth personality
- GPT-predicted scores vs ground truth
- Personality traits vs behavioral change across conditions

**Output per test:** r, p-value, 95% CI

### 8.3 Paired T-Test

**Library:** `scipy.stats.ttest_rel`

**Used for:** Condition A vs Condition B bluff rate comparison (n = 10 agent pairs)

### 8.4 Independent Samples T-Test

**Library:** `scipy.stats.ttest_ind`

**Used for:** High-A vs Low-A retaliation rate comparison

### 8.5 Bootstrap Confidence Intervals

**Library:** Custom implementation with `numpy.random`

**Procedure:** 1,000 iterations of resampled logistic regression

### 8.6 Chi-Square Test

**Library:** `scipy.stats.chi2_contingency`

**Used for:** Phase × Intent association test

### 8.7 Bradley-Terry Model

**Library:** Custom implementation with `scipy.optimize.minimize`

**Procedure:** MLE via negative log-likelihood minimization (Nelder-Mead)

### 8.8 Bonferroni Correction

Applied per family:
- RQ1 (3 models): α_adj = 0.05 / 3 = 0.0167
- Behavioral Proxy (80 tests): α_adj = 0.05 / 80 = 0.000625
- GPT Pairwise (5 traits): α_adj = 0.05 / 5 = 0.0100

**Surviving corrections:** Findings #1 (Question rate→N), #2 (GPT Pairwise→E), #3 (Condition effect), #8 (GPT Multi-Turn→N)

---

## 9. How to Reproduce Everything

### 9.1 Setup

```bash
pip install -e .
# Dependencies: pandas, statsmodels, scikit-learn, transformers, torch,
#               networkx, matplotlib, seaborn, openai, pyyaml, pyarrow, scipy
```

### 9.2 Full Pipeline Run

```bash
# Condition A
python src/coup_analysis/run.py --data-dir scheduled --all

# Condition B
python src/coup_analysis/run.py --data-dir newlogs --all

# With GPT judge (requires API key)
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
python src/coup_analysis/run.py --data-dir scheduled --all --gpt
```

### 9.3 Individual Component Commands

```bash
# Data only (fastest)
python src/coup_analysis/run.py --data-only

# RQ1 only
python src/coup_analysis/run.py --rq1

# RQ2 only (no GPT)
python src/coup_analysis/run.py --rq2

# RQ2 with GPT
python src/coup_analysis/run.py --rq2 --gpt

# RQ3 only
python src/coup_analysis/run.py --rq3
```

### 9.4 Custom Analysis Scripts

These were run manually during analysis (not in the pipeline):

| Script Purpose | Commands Used |
|----------------|---------------|
| Cross-condition t-test | Python inline |
| Phase-dependent chat analysis | Python inline |
| Challenge accuracy | Python inline |
| System disagreement | Python inline |
| Rank-order stability | Python inline |

These are documented in the conversation history or can be re-run from the findings described above.

---

## 10. Finding-by-Finding Provenance

Each finding with its source file and function:

| # | Finding | Source Module | Function | Data |
|:-:|---------|---------------|----------|:----:|
| 1 | Question rate → Neuroticism | `behavioral_proxy.py` | `correlate_with_ground_truth()` | Old chat |
| 2 | GPT Pairwise → Extraversion | `gpt_judge.py` | `score_pairwise()` | Old chat |
| 3 | 9× bluff increase | Manual script | Paired t-test | Both |
| 4 | Alliance → Agreeableness | Manual script | Pearson correlation | Old cache |
| 5 | Threat → Agreeableness (inv) | Manual script | Pearson correlation | Old cache |
| 6 | Neutral → Agreeableness | Manual script | Pearson correlation | Old cache |
| 7 | Cooperation → Agreeableness | `behavioral_proxy.py` | `correlate_with_ground_truth()` | Old chat |
| 8 | GPT Multi-Turn → Neuroticism | `gpt_judge.py` | `score_multiturn()` | Old chat |
| 9 | Bluff intent → Agreeableness (inv) | Manual script | Pearson correlation | Old cache |
| 10 | S1 weight → Bluffing | `regression.py` | `fit_bluff_model()` | New turns |
| 11 | S1 weight → Challenging | `regression.py` | `fit_challenge_model()` | Old turns |
| 12 | Neuroticism → Bluff increase | Manual script | Pearson correlation | Both |
| 13 | Low A → Retaliation | `analysis.py` | `compare_agreeableness_retaliation()` | Old chat |
| 14 | System disagreement → 6.8× | Manual script | Descriptive | Old turns |
| 15 | Challenge success 2.8% | Manual script | Descriptive | Old turns |
| 16 | Phase-dependent chat | Manual script | Chi-square | Old cache |
| 17 | Low A → larger increase | Manual script | Descriptive | Both |

### Pipeline Status Legend

| Status | Meaning |
|--------|---------|
| In pipeline | Can be reproduced with `run.py` flags |
| Manual script | Run ad-hoc during analysis, not in pipeline |
| Both | Requires combining two pipeline runs + manual analysis |

---

## Quick Reference: Key Files

| File | Purpose |
|------|---------|
| `src/coup_analysis/run.py` | Main entry point for all analysis |
| `src/coup_analysis/data_ingestion/loader.py` | Load JSON game files |
| `src/coup_analysis/data_ingestion/parser.py` | Parse events into structured data |
| `src/coup_analysis/data_ingestion/build_dataset.py` | Build turn/interaction/chat DataFrames |
| `src/coup_analysis/rq1_gameplay/descriptive.py` | Per-agent descriptive statistics |
| `src/coup_analysis/rq1_gameplay/regression.py` | Logistic regression + bootstrap |
| `src/coup_analysis/rq2_personality/ground_truth.py` | Load Big Five ground truth |
| `src/coup_analysis/rq2_personality/bert_extractor.py` | BERT personality prediction |
| `src/coup_analysis/rq2_personality/behavioral_proxy.py` | Lexicon-based personality proxy |
| `src/coup_analysis/rq2_personality/gpt_judge.py` | GPT-based personality scoring (3 strategies) |
| `src/coup_analysis/rq2_personality/correlation.py` | Pearson/Spearman correlation |
| `src/coup_analysis/rq2_personality/triangulation.py` | Method comparison + visualization |
| `src/coup_analysis/rq3_social/llm_judge.py` | LLM intent classification |
| `src/coup_analysis/rq3_social/network.py` | Network graph analysis |
| `src/coup_analysis/rq3_social/analysis.py` | Retaliation, group comparisons |
| `src/coup_analysis/visualization/plots.py` | All figures |
| `src/coup_analysis/visualization/tables.py` | LaTeX and CSV export |
| `src/coup_analysis/visualization/report.py` | Markdown report generator |
| `config/agent_personalities.csv` | Big Five ground truth scores |
| `config/config.yaml` | Pipeline configuration |
| `results/cache/llm_judge_cache.json` | Cached LLM judge classifications |
| `results/data/turns.parquet` | Turn-level analysis data |
| `results/data/interactions.parquet` | Interaction-level data |
| `results/data/chat.parquet` | Chat message data |
| `paper_draft.md` | Conference paper draft |
| `paper.tex` | LaTeX version of paper |
| `paper_overview.html` | Team briefing dashboard |
