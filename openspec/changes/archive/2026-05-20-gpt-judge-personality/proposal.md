## Why

The BERT-based personality model (`Minej/bert-base-personality`) failed to differentiate agents — all predicted scores clustered near 0.50 with no significant correlation against ground-truth Big Five scores. This makes RQ2 (Personality Manifestation) unanswerable with current methods. A GPT-as-a-judge approach can leverage the LLM's contextual understanding of game chat to produce more differentiated and potentially valid personality scores, enabling a triangulation analysis (BERT × GPT × behavioral proxies) for publication.

## What Changes

- Add a `GPT Personality Judge` module that feeds aggregated agent chat to GPT-4o-mini for Big Five scoring
- Implement three scoring strategies: Direct Prompt, Pairwise Comparison (Bradley-Terry), and Multi-Turn Deliberation
- Add the pairwise comparison pipeline using Bradley-Terry model for forced-choice ranking
- Add a behavioral lexicon-based personality proxy using LIWC-style word counts
- Implement triangulation analysis comparing GPT scores, BERT scores, and behavioral proxies against ground truth
- Generate convergence plots and a final recommendation for which method best captures assigned personality
- Results feed into the publication-ready `RESULTS_SUMMARY.md`

## Capabilities

### New Capabilities
- `gpt-personality-judge`: OpenAI-based Big Five personality scoring from aggregated chat, supporting Direct, Pairwise, and Multi-Turn strategies
- `pairwise-comparison`: Bradley-Terry model pipeline for converting C(10,2)=45 pairwise comparisons per trait into ranked personality scores
- `behavioral-proxy`: Lexicon-based personality proxy using message-level features (sentiment, message length, first-person pronouns, question rate, exclamation rate, threat/cooperation keyword counts)
- `triangulation-analysis`: Compare GPT, BERT, and behavioral proxies against ground truth, compute convergence metrics

### Modified Capabilities
- `rq2-personality-analysis`: Updated to include GPT judge results alongside BERT; final comparison table across all methods

## Impact

- **New dependencies**: `openai` (already in requirements.txt) — no new packages needed
- **Modified files**: `src/coup_analysis/rq2_personality/` — add 2 new files, update `__init__.py`
- **Cost**: ~$0.50 for full pairwise run (225 comparisons × ~500 tokens)
- **Output**: New figures for triangulation, updated correlation tables, updated report