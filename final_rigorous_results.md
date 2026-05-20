# Final Rigorous Results — Coup Arena

## Gold-Standard Findings (survive permutation test AND leave-one-out)

| Finding | r | p_perm | 95% CI | LOO min p |
|---------|:-:|:------:|:------:|:---------:|
| Alliance rate → Agreeableness | +0.854 | 0.0008 | [0.486, 0.965] | 0.0013 |
| Cooperation → Agreeableness | +0.855 | 0.0013 | [0.488, 0.965] | 0.0002 |
| Threat rate → Agreeableness (inv) | -0.845 | 0.0026 | [-0.963, -0.461] | 0.0000 |
| Neutral rate → Agreeableness | +0.834 | 0.0039 | [0.431, 0.960] | 0.0015 |
| Bluff intent → Agreeableness (inv) | -0.780 | 0.0083 | [-0.945, -0.295] | 0.0032 |
| Question rate std → Neuroticism | +0.741 | 0.0161 | [0.208, 0.935] | 0.0050 |
| GPT Direct → Agreeableness | +0.680 | 0.0433 | [0.088, 0.917] | 0.0062 |
| Neuroticism → Bluff increase | +0.638 | 0.0489 | [0.015, 0.904] | 0.0212 |

## Condition Effect (independent)
- Paired t-test: t = -4.76, p_perm = 0.0041
- Cohen's d = 1.505 (very large)
- Old: 1.33% → New: 11.70% (9x increase)

## FAILED rigorous checks
| Finding | r | p_perm | Why failed |
|---------|:-:|:------:|------------|
| GPT Pairwise → Extraversion | 0.375 | 0.1335 | Not significant under permutation |
| GPT Multi-Turn → Neuroticism | 0.483 | 0.1898 | Not significant under permutation |
| Chat volume → Extraversion | 0.251 | 0.5009 | Null result |
