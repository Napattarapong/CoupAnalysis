## Context

The BERT-based personality extraction (`Minej/bert-base-personality`) produced near-uniform scores (~0.50) for all 10 agents, yielding no significant correlation with ground-truth Big Five scores (all p > 0.20). The agent chat corpus (3,331 messages across 18 games) contains rich conversational data — threats, bluffs, persuasion, retaliation — that likely encodes personality-relevant signals, but these are too subtle or context-dependent for a static BERT classifier trained on long-form text.

The existing pipeline (`src/coup_analysis/rq2_personality/`) currently contains:
- `ground_truth.py` — loads scores from CSV
- `bert_extractor.py` — BERT inference + quality check
- `correlation.py` — Pearson/Spearman against ground truth

This change adds GPT-as-a-judge scoring, behavioral proxies, and triangulation.

## Goals / Non-Goals

**Goals:**
- Implement three GPT scoring strategies: Direct, Pairwise (Bradley-Terry), Multi-Turn Deliberation
- Implement behavioral proxy features from chat text
- Compare all methods (BERT, GPT Direct, GPT Pairwise, GPT Multi-Turn, Behavioral) against ground truth
- Generate convergence visualization and table
- Identify which method best captures assigned personality
- Minimum cost: target < $0.50 for all GPT calls

**Non-Goals:**
- Not training a custom personality model
- Not validating GPT as a general psychometric instrument — only assessing it for this specific dataset
- Not re-running BERT (already cached)

## Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| GPT model | `gpt-4o-mini` | Best quality-per-cost ratio; temperature=0 for reproducibility |
| Scoring strategies | 3 strategies (Direct, Pairwise, Multi-Turn) | Triangulation within the GPT method itself |
| Pairwise count | All C(10,2)=45 pairs × 5 traits = 225 comparisons | Complete graph; Bradley-Terry handles missing data but full design is cleaner |
| Bradley-Terry implementation | `choix` library or custom via `scipy.optimize` | Lightweight; avoids large dependency |
| Behavioral proxy | 6 features per message: sentiment, length, 1st-person pronouns, questions, exclamations, threat keywords | Computable with standard NLP; no external API needed |
| Validation metric | Mean absolute error + Pearson r vs ground truth | MAE for calibration, Pearson for ranking |
| Cache | All GPT responses cached to `results/cache/gpt_personality.json` | Avoids re-running; enables audit |

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| GPT may anchor on neutral scores (~3/5) | Use pairwise forcing to eliminate neutral option |
| GPT may "read" the persona back instead of inferring from chat | Prompt explicitly instructs to infer from chat content, not meta-knowledge |
| Pairwise comparisons may be inconsistent (violations of transitivity) | Report transitivity violation rate as quality metric; Bradley-Terry handles some noise |
| Behavioral proxy may be too crude | Always benchmark against ground truth; if it outperforms GPT, that's itself a finding |
| Cost overrun | Estimate ~$0.50 max; cache aggressively; stop if > $1 |

## Open Questions

- Should we run the Multi-Turn strategy on all 10 agents, or only on the top/bottom 3 for spot-checking?
- For the pairwise comparison, should we randomize pair order to avoid position bias?
- Should we also run a prompt-based scoring where GPT sees the ground-truth prompt and predicts how the agent *should* behave? (Tests prompt adherence rather than personality)