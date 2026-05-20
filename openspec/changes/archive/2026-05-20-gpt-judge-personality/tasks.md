## 1. GPT Personality Judge Module

- [x] 1.1 Create `rq2_personality/gpt_judge.py` with Direct scoring strategy: prompt template, API call, JSON parsing, caching
- [x] 1.2 Implement Pairwise comparison strategy: format prompt with two agents' chat, randomized position, collect "A"/"B"/"tie"
- [x] 1.3 Implement Multi-Turn Deliberation strategy: 3-turn protocol (analysis → scoring → reflection)
- [x] 1.4 Add caching layer: `results/cache/gpt_personality.json` with unique keys per (strategy, trait, agents)
- [x] 1.5 Add retry logic with exponential backoff for API failures
- [ ] 1.6 Add cost tracking: log cumulative token usage and estimated cost

## 2. Pairwise Comparison (Bradley-Terry)

- [x] 2.1 Implement `rq2_personality/pairwise.py`: build 10×10 preference matrix from GPT pairwise results
- [x] 2.2 Implement Bradley-Terry model fitting via `scipy.optimize.minimize` (negative log-likelihood)
- [x] 2.3 Implement transitivity check: count circular triads, compute violation rate
- [x] 2.4 Normalize Bradley-Terry scores to [0, 1] via min-max scaling
- [ ] 2.5 Add all 225 pairwise GPT calls to the run pipeline with cost estimate before execution

## 3. Behavioral Proxy

- [x] 3.1 Implement `rq2_personality/behavioral_proxy.py`: extract 7 features per message
- [x] 3.2 Implement aggregation: per-agent mean and std for each feature → 16-dim profile
- [x] 3.3 Compute 16×5 correlation matrix (behavioral features × ground-truth traits)
- [x] 3.4 Identify best behavioral feature per trait and produce proxy scores

## 4. Triangulation Analysis

- [x] 4.1 Implement `rq2_personality/triangulation.py`: collect all method scores into single table
- [x] 4.2 Compute per-method accuracy metrics: Pearson r, Spearman ρ, MAE per trait
- [x] 4.3 Rank methods by mean Pearson r across 5 traits
- [x] 4.4 Generate `figures/personality_method_comparison.png` grouped bar chart
- [x] 4.5 Export method comparison table to `results/tables/method_accuracy.csv`
- [ ] 4.6 Append triangulation findings to `RESULTS_SUMMARY.md`

## 5. Integration and Reporting

- [ ] 5.1 Update `rq2_personality/__init__.py` with new module exports
- [ ] 5.2 Add `--gpt` flag to `run.py` for optional GPT-based scoring (runs only with API key present)
- [ ] 5.3 Add summary of triangulation findings to the final report