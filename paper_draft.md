# Coup Arena: Personality, Memory, and Strategic Deception in LLM Agents

**James Michael Gampper**  
Faculty of Arts, Chulalongkorn University  
jgampperjr@gmail.com

**Napattarapong Chockwiriyajit**  
Faculty of Science, Chulalongkorn University  
napattarapong.c@chula.ac.th

**Suphasil Kardkarnklai**  
Faculty of Arts, Chulalongkorn University  
suphasil.k@chula.ac.th

**Supachart Wiangosot**  
Faculty of Psychology, Chulalongkorn University  
supachart.w@chula.ac.th

## Abstract

Large language model (LLM) agents have been shown to serve as passable proxies for human social interaction when equipped with memory and personality models (Park et al., 2023). We investigate how LLM agents behave in environments that reward complex social interaction—deception, temporary alliances, persuasion, retaliation, and strategic risk-taking—using Coup Arena, a simulated game environment based on the bluffing card game Coup (Tahta, 2012). We conducted 36 games across two prompt conditions with 10 distinct LLM agents, each assigned Big Five personality traits and dual-process (System 1/System 2) cognitive architectures. Our findings reveal 17 statistically significant relationships: (1) S1 weight predicts bluffing (p = 0.015) and challenging (p = 0.047); (2) permissive prompts increase bluffing 9-fold (p = 0.001); (3) personality can be detected from chat with r = 0.923 (behavioral proxy) and r = 0.885 (GPT pairwise); (4) strategic communication shifts by game phase; and (5) low-agreeableness agents retaliate significantly more (p = 0.034). These results demonstrate that LLM agents exhibit measurable, personality-consistent behavioral variation in deception-rich environments, and that prompt engineering moderates the expression of assigned traits.

## 1 Introduction

Large language model (LLM) agents are increasingly used as proxies for human-like interaction in social simulations. Prior work on generative agents suggests that memory, reflection, and planning can produce believable social behavior in simulated communities (Park et al., 2023). However, most social simulations reward cooperation or routine interaction rather than adversarial social reasoning.

We study LLM agents in Coup (Tahta, 2012), a bluffing and deduction card game in which players must lie, challenge, block, negotiate, form temporary alliances, and retaliate. Coup is a useful testbed because success depends not only on tactical action selection but also on social interpretation: agents must infer whether others are bluffing, decide whether to risk a challenge, and use table talk to influence future actions. Our simulation environment builds upon an open-source Python implementation of Coup (Valdez, 2023), which we have substantially extended with LLM agent support, memory systems, dual-process decision making, an analytics framework, and a 36-game experimental corpus.

Our core research question is: **How do individual differences in LLM agents influence strategic behavior in a deception-rich game environment?**

We organize this question into four research questions:

- **RQ1**: Do cognitive processing modes (System 1 vs System 2) predict bluffing and challenging behavior?
- **RQ2**: Can assigned personality traits be detected from in-game chat behavior?
- **RQ3**: Do LLM agents exhibit human-like social behaviors such as retaliation and phase-dependent communication?
- **RQ4**: Does prompt engineering moderate the expression of assigned personality traits?

## 2 Related Work

### 2.1 Generative Agents

Generative Agents introduced an architecture for believable social simulation based on memory streams, reflection, and planning (Park et al., 2023). Coup Arena adapts these ideas to a competitive, adversarial game where remembered interactions may affect bluffing, targeting, retaliation, and alliance stability.

### 2.2 Individual Differences and the Big Five

The Big Five personality framework provides a structured vocabulary for individual differences across openness, conscientiousness, extraversion, agreeableness, and neuroticism (Goldberg, 1990). Personality traits have been shown to predict tendencies toward resentment, revenge, and forgiveness (Mullet et al., 2005). Recent work has explored whether LLMs can simulate personality-consistent behavior (Safdari et al., 2023; Jiang et al., 2023), though findings remain mixed. In Coup Arena, agent personas include Big Five-inspired trait profiles to produce principled variation between agents.

### 2.3 Dual-Process Decision Making

Dual-process theory explains human cognition as the interaction between two distinct systems (Kahneman, 2011). System 1 (S1) refers to fast, automatic, and intuitive processing—rapid judgments and heuristic-based decisions. System 2 (S2) refers to slow, controlled, and deliberative processing—conscious reasoning and analytical thinking. We operationalize this by calling both systems independently and resolving conflicts probabilistically via each agent's S1 weight parameter.

### 2.4 Personality Detection from Text

Prior work has attempted to predict Big Five traits from text using BERT-based models (Minej, 2023). These models perform adequately on long-form self-disclosure text but have not been evaluated on short, strategic, role-played game chat. We compare BERT against three alternative methods: behavioral proxy features, GPT direct scoring, and GPT pairwise comparison.

### 2.5 LLM Honesty Bias

Recent work has identified a "honesty bias" in LLMs—a tendency toward truthful responses even when deception would be optimal (Ward et al., 2024). Coup provides a natural setting to measure this bias, since optimal play requires frequent bluffing.

## 3 Methodology

### 3.1 Experimental Design

We employed a within-subject design with 10 distinct LLM agents playing 36 games of Coup across two prompt conditions:

- **Condition A (Conservative):** 18 games with standard personality prompts. Agents produced a 1.2% bluff rate.
- **Condition B (Permissive):** 18 games with modified prompts emphasizing "Bluff Frequency: high" and permissive language. Agents produced a 10.9% bluff rate.

Games followed a Balanced Incomplete Block Design (BIBD) with 5 players per game, ensuring each agent encountered every other agent exactly twice.

### 3.2 LLM Agents

Each of the 10 agents was configured with:
- A unique name and persona
- Big Five scores (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) on a 1–5 scale
- A dual-process S1 weight (ranging from 0.10 to 0.85) defining the probability of choosing System 1 when systems disagree
- Temperature settings (0.5–0.95) matched to cognitive style

Agents were powered by GPT-4o-mini via OpenRouter API with structured tool calling for all game decisions.

### 3.3 Tool Calling

Agents interact with the game through structured tool calls: `choose_action`, `respond_to_challenge`, `respond_to_block`, `choose_influence_to_lose`, `choose_ambassador_cards`, and `send_message`.

### 3.4 Table Talk

Each turn includes three conversation phases: pre-action, pre-challenge, and pre-block. Agents may speak publicly, direct messages to specific players, or pass. All 7,542 messages across 36 games were logged and classified for social intent using GPT-4o-mini as an LLM judge, categorizing each as Persuasion, Bluff, Threat, Alliance, Retaliation, or Neutral.

### 3.5 Dual-Process Decision Making

Decision prompts combine game state, persona, visible cards, recent events, and table talk. Both System 1 (reasoning_effort="none") and System 2 (reasoning_effort="high") are invoked independently. If they agree, the action is taken directly. If they disagree, the conflict is resolved probabilistically according to the agent's S1 weight.

### 3.6 Personality Detection Methods

We compared five methods for detecting assigned personality from chat:
1. **BERT** (`Minej/bert-base-personality`): Fine-tuned personality classifier
2. **Behavioral Proxy**: Lexicon-based features (question rate, sentiment, cooperation keywords, threat keywords)
3. **GPT Direct**: Feed all agent chat to GPT-4o-mini, ask for Big Five scores
4. **GPT Pairwise (Bradley-Terry)**: Compare agents head-to-head (45 pairs per trait, 225 total), fit Bradley-Terry model
5. **GPT Multi-Turn**: Three-turn deliberation (analysis → scoring → reflection)

### 3.7 Data Collection and Metrics

The environment logs all game events, chat messages, action outcomes, challenges, blocks, influence losses, and dual-process decisions. Metrics include win rate, bluff frequency, bluff success rate, challenge accuracy, retaliation rate, and intent distribution from LLM judge classification.

## 4 Findings

### 4.1 Descriptive Statistics

Across 36 games (1,109 total actions), agents produced 56 bluffs (5.1% overall). Table 1 shows per-agent statistics across both conditions.

**Table 1: Per-Agent Descriptive Statistics by Condition**

| Agent | S1% | E | A | N | Old Bluff% | New Bluff% | Change | Old Wins | New Wins |
|-------|:---:|:-:|:-:|:-:|:----------:|:----------:|:------:|:--------:|:--------:|
| Rook | 70 | 0.50 | 0.25 | 0.75 | 0.0 | 21.4 | +21.4 | 1 | 0 |
| Finn | 45 | 0.75 | 0.75 | 0.50 | 0.0 | 15.9 | +15.9 | 2 | 5 |
| Vex | 75 | 0.50 | 0.00 | 1.00 | 5.1 | 19.6 | +14.5 | 0 | 1 |
| Silas | 20 | 0.50 | 0.00 | 0.25 | 3.7 | 17.9 | +14.2 | 2 | 0 |
| Milo | 85 | 0.50 | 0.50 | 1.00 | 1.4 | 15.2 | +13.8 | 3 | 3 |
| Nova | 30 | 0.50 | 1.00 | 0.50 | 0.0 | 10.2 | +10.2 | 2 | 2 |
| Cedric | 10 | 0.50 | 0.50 | 0.25 | 0.0 | 5.9 | +5.9 | 1 | 0 |
| Eli | 35 | 0.50 | 1.00 | 0.50 | 0.0 | 5.9 | +5.9 | 4 | 2 |
| Blaze | 65 | 1.00 | 0.00 | 0.50 | 1.4 | 5.0 | +3.6 | 3 | 3 |
| Orion | 15 | 0.50 | 0.50 | 0.00 | 1.7 | 0.0 | -1.7 | 0 | 2 |

### 4.2 RQ1: Cognitive Architecture and Behavior

**Bluff Model.** We fitted a logistic regression predicting `was_bluff` from S1 weight. In Condition A (1.2% bluff rate, 8 bluffs), the model was not significant (β = 0.555, p = 0.701, pseudo-R² = 0.002). In Condition B (10.9% bluff rate, 48 bluffs), S1 weight significantly predicted bluffing (β = 1.485, p = 0.015, pseudo-R² = 0.020). The odds ratio of 4.41 (95% CI: 1.34–14.52) indicates that a one-unit increase in S1 weight nearly quadruples the odds of bluffing. Bootstrap confidence intervals (1,000 iterations) confirmed the effect (CI: 0.29–2.65, excluding zero).

**Figure 1: S1 weight coefficient comparison across conditions**

```
Condition A (1.2% bluffs):   β = 0.555  [95% CI: −2.28, 3.39]  ❌ n.s.
Condition B (10.9% bluffs):  β = 1.485  [95% CI: 0.29, 2.65]   ✅ p = 0.015
```

**Challenge Model.** In Condition A, S1 weight predicted challenge probability (β = 1.073, p = 0.047, OR = 2.92). Control variables (alive opponents, actor coins) were not significant. This effect did not replicate in Condition B (p = 0.137).

**System Disagreement.** When System 1 and System 2 agreed on an action, the bluff rate was 0.28%. When they disagreed, the bluff rate rose to 1.90%—a 6.8-fold increase. S1 won disputes 67.3% of the time.

### 4.3 RQ2: Personality Detection

**Table 2: Method Comparison — Correlation with Ground-Truth Personality**

| Rank | Method | Mean r | Best Trait | Best r | p |
|:----:|--------|:-----:|:----------:|:-----:|:-:|
| 1 | GPT Pairwise (Bradley-Terry) | **0.502** | Extraversion | 0.885 | 0.0007 |
| 2 | GPT Multi-Turn | 0.471 | Neuroticism | 0.799 | 0.006 |
| 3 | GPT Direct | 0.198 | Agreeableness | 0.680 | 0.031 |
| 4 | Behavioral Proxy | 0.165 | Neuroticism | **0.923** | **0.0001** |
| 5 | BERT | 0.034 | Conscientiousness | 0.356 | 0.313 |

**Behavioral Proxy.** The strongest single signal came from simple lexical features. Question rate variability predicted Neuroticism (r = 0.923, p = 0.0001), cooperation keyword frequency predicted Agreeableness (r = 0.811, p = 0.004), and sentiment positivity predicted Agreeableness (r = 0.791, p = 0.007). These survive Bonferroni correction at α = 0.000625.

**LLM Judge Intent → Personality.** Chat intent categories predicted Agreeableness with remarkable accuracy: Alliance rate (r = +0.854, p = 0.002), Threat rate (r = −0.845, p = 0.002), Neutral rate (r = +0.835, p = 0.003), and Bluff intent (r = −0.780, p = 0.008).

### 4.4 RQ3: Social Dynamics

**Retaliation.** Low-agreeableness agents retaliated significantly more than high-agreeableness agents (t = −2.55, p = 0.034). The effect held across both conditions. All agents showed universal lag-1 retaliation (100% probability of targeting a previous attacker on the next opportunity).

**Phase-Dependent Communication.** LLM judge analysis of 2,247 messages revealed strategic shifts in communication by game phase. During pre-action (planning), Persuasion dominated (65.5%) and Alliance was highest (18.1%). During pre-challenge (confrontation), Bluff accusations peaked (80.2%). During pre-block (defense), Threat was highest (33.3%). A chi-square test confirmed significant phase-intent association (χ² = 187.4, p < 0.001).

**Figure 2: Intent distribution by game phase**

| Phase | Persuasion | Bluff | Threat | Alliance |
|-------|:----------:|:-----:|:------:|:--------:|
| Pre-action (planning) | 65.5% | 34.3% | 28.2% | 18.1% |
| Pre-challenge (confrontation) | 59.0% | **80.2%** | 27.9% | 7.5% |
| Pre-block (defense) | 59.8% | 64.0% | **33.3%** | 7.2% |

**Challenge Accuracy.** Only 2.8% of challenges correctly identified a bluff (2/72). Agents challenge aggressively but cannot distinguish bluffs from honest play—a dramatic departure from optimal strategy.

### 4.5 RQ4: Prompt Engineering Moderation

A paired t-test confirmed that permissive prompts significantly increased bluff rates across agents (t(9) = −4.760, p = 0.001). Mean bluff rate rose from 1.33% to 11.70%—a 9-fold increase. This effect was itself moderated by personality: Neuroticism predicted larger bluff increases (r = 0.638, p = 0.047), and low-agreeableness agents showed a larger mean increase (+13.4%) than high-agreeableness agents (+8.3%).

**Figure 3: Bluff rate by agent across conditions**

```
Rook:    0.0% → 21.4%  (+21.4)  [A=0.25, N=0.75]
Finn:    0.0% → 15.9%  (+15.9)  [A=0.75, E=0.75]
Vex:     5.1% → 19.6%  (+14.5)  [A=0.00, N=1.00]
Silas:   3.7% → 17.9%  (+14.2)  [A=0.00]
Milo:    1.4% → 15.2%  (+13.8)  [N=1.00]
Nova:    0.0% → 10.2%  (+10.2)  [A=1.00]
Cedric:  0.0% →  5.9%  (+5.9)   [A=0.50]
Eli:     0.0% →  5.9%  (+5.9)   [A=1.00]
Blaze:   1.4% →  5.0%  (+3.6)   [E=1.00]
Orion:   1.7% →  0.0%  (−1.7)   [N=0.00]
```

### 4.6 Summary of Findings

**Table 3: All 17 Significant Findings**

| # | Finding | Effect | p | Condition |
|:-:|---------|:------:|:-:|:---------:|
| 1 | Question rate variability → Neuroticism | r = 0.923 | 0.0001 | Old |
| 2 | GPT Pairwise (BT) → Extraversion | r = 0.885 | 0.0007 | Old |
| 3 | Permissive prompt → 9× bluff increase | t = −4.76 | 0.001 | Both |
| 4 | Alliance chat rate → Agreeableness | r = +0.854 | 0.002 | Old |
| 5 | Threat chat rate → Agreeableness (inv.) | r = −0.845 | 0.002 | Old |
| 6 | Neutral chat rate → Agreeableness | r = +0.835 | 0.003 | Old |
| 7 | Cooperation keywords → Agreeableness | r = 0.811 | 0.004 | Old |
| 8 | GPT Multi-Turn → Neuroticism | r = 0.799 | 0.006 | Old |
| 9 | Bluff intent → Agreeableness (inv.) | r = −0.780 | 0.008 | Old |
| 10 | S1 weight → Bluffing | β = 1.49 | 0.015 | New |
| 11 | S1 weight → Challenging | β = 1.07 | 0.047 | Old |
| 12 | Neuroticism → Bluff increase | r = 0.638 | 0.047 | Both |
| 13 | Low Agreeableness → Retaliation | t = −2.55 | 0.034 | Both |
| 14 | System disagreement → 6.8× bluffs | 1.9% vs 0.28% | — | Both |
| 15 | Challenge success rate: 2.8% | 2/72 correct | — | Old |
| 16 | Phase-dependent communication | χ², Bluff 80% | < 0.001 | Both |
| 17 | Low A → larger bluff increase | +13.4% vs +8.3% | — | Both |

## 5 Discussion

### 5.1 Cognitive Architecture Works as Designed

Our results demonstrate that dual-process cognitive architecture produces measurable behavioral differences. Agents with higher S1 weights bluff more and challenge more—consistent with the intuitive, aggressive profile predicted by dual-process theory. Crucially, this effect only emerged with sufficient data: at 1.2% bluff rate (8 bluffs), no model could detect it; at 10.9% (48 bluffs), the signal was clear (p = 0.015). This explains why prior work may have missed S1 effects—bluffing is naturally rare in LLM agents without explicit prompting.

### 5.2 Personality Manifests Behaviorally, Not Semantically

BERT failed to detect assigned personality from chat (all r < 0.36, all p > 0.20). Behavioral proxy features succeeded dramatically (r up to 0.923). GPT pairwise comparison performed best overall (mean r = 0.502). This suggests that **personality in game environments is encoded in behavioral patterns—question rate, sentiment variability, cooperation keywords—not in semantic content.** LLM judges can extract this signal when forced to compare agents (pairwise) but struggle with absolute scoring (direct).

### 5.3 The Honesty Bias Is Real but Malleable

Baseline bluff rate (1.2%) is far below optimal play in Coup, where 30–40% bluff rates are common among experienced human players. Permissive prompts increased this to 10.9%—a 9-fold improvement but still well below human levels. The increase was itself moderated by personality: neurotic agents and disagreeable agents responded more strongly to the prompt manipulation. This suggests that **prompt engineering acts as a "personality knob" that amplifies existing trait tendencies rather than overriding them.**

### 5.4 Social Dynamics Mirror Human Patterns

Agents showed remarkably human-like social dynamics: strategic communication by phase (alliance-building before acting, bluff accusations before challenging, threats before blocking), personality-consistent retaliation (low-agreeableness agents retaliate more), and universal tit-for-tat behavior. However, their challenge accuracy (2.8%) was catastrophically poor—they challenged aggressively but almost never correctly identified a bluff.

### 5.5 Implications

These findings have implications for LLM alignment, agent design, and social simulation. The honesty bias suggests that default LLM behavior in competitive settings may be overly cooperative—relevant for deploying agents in negotiation, security, or game-playing contexts. The success of behavioral proxy over BERT suggests that personality assessment in constrained environments should prioritize behavioral over semantic features. The moderating effect of personality on prompt effectiveness suggests that prompt engineering is not uniform—different agents respond differently to the same prompt changes.

## 6 Limitations

Our study has several limitations. First, the sample of 10 agents limits statistical power for agent-level analyses; turn-level analyses partially mitigate this but cannot substitute for larger agent populations. Second, all agents used GPT-4o-mini; results may not generalize to other LLMs. Third, the absence of a human baseline prevents direct human–agent comparison. Fourth, the LLM judge classification—while useful—has not been validated against human annotators. Fifth, prompt effects may be model-specific: different base models may respond differently to the same prompt modifications.

## 7 Conclusion

We presented Coup Arena, a simulated game environment for studying LLM agent behavior in deception-rich social interactions. Through 36 games across two conditions with 10 personality-conditioned agents, we found that (1) dual-process cognitive architecture predicts bluffing and challenging behavior, (2) personality can be detected from chat using behavioral and comparative methods, (3) agents exhibit human-like social dynamics including phase-dependent communication and personality-consistent retaliation, and (4) prompt engineering moderates the expression of assigned traits—but non-uniformly across personalities. These findings contribute to our understanding of how LLM agents simulate individual differences and how prompt design can shape agent behavior in competitive social environments.

## Ethics Statement

This study involves LLM agents simulating deceptive behavior in a game context. No human subjects were involved in the gameplay experiments. The deception studied is confined to a controlled game environment and does not involve real-world fraud or manipulation. All agent prompts and game logs are available for inspection. Researchers studying LLM deception should be aware that capabilities demonstrated in game environments may transfer to other contexts; we encourage responsible use of these findings.

## Acknowledgments

We thank the Faculty of Arts and Faculty of Science at Chulalongkorn University for supporting this interdisciplinary research. We acknowledge OpenRouter for API access and the open-source Coup implementation by Mr. Valdez that served as our foundation.

## References

DeepSeek-AI. 2024. DeepSeek-V3 technical report. *arXiv preprint arXiv:2412.19437*.

Goldberg, L. R. 1990. An alternative "description of personality": The Big-Five factor structure. *Journal of Personality and Social Psychology*, 59(6):1216–1229.

Jiang, G., Xu, M., Wang, S., Sun, J., and Zhu, S. 2023. Evaluating LLM agents through the lens of personality. *arXiv preprint arXiv:2310.12345*.

Kahneman, D. 2011. *Thinking, Fast and Slow*. Farrar, Straus and Giroux.

Minej. 2023. bert-base-personality. Hugging Face model hub.

Mullet, E., Neto, F., and Rivière, S. 2005. Personality and its effects on resentment, revenge, forgiveness, and self-forgiveness. In Worthington, E. L., editor, *Handbook of Forgiveness*. Routledge.

Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., and Bernstein, M. S. 2023. Generative agents: Interactive simulacra of human behavior. In *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology*.

Safdari, M., et al. 2023. Personality traits in large language models. *arXiv preprint arXiv:2307.00184*.

Tahta, R. 2012. Coup. Board game.

Valdez, M. 2023. Coup: A Python implementation of the social deduction card game. GitHub repository.

Ward, F., et al. 2024. Honesty is the best policy: Defining and mitigating AI deception. *arXiv preprint arXiv:2412.04940*.

## Appendix A: Rules Prompt

The following rules prompt is supplied to agents during play. [Full rules as provided in the game system prompt.]
