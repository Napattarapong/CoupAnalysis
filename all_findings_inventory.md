# All 23 Findings — Complete Inventory + Deep Learning Feasibility

---

## Part 1: All Findings (Organized by Method)

### A. Logistic Regression (turn-level, n ≈ 300–668)
| # | Finding | Effect | p | Data |
|:-:|---------|:------:|:-:|:----:|
| 10 | **S1 weight → Bluffing** (NEW) | β = 1.49, OR = 4.41 | **0.015** | 441 turns |
| 11 | **S1 weight → Challenging** (OLD) | β = 1.07, OR = 2.92 | **0.047** | 289 turns |
| 14 | System disagreement → 6.8× more bluffs | 1.90% vs 0.28% | pattern | 668 turns |

### B. Condition Comparison (agent-level, n = 10)
| # | Finding | Effect | p |
|:-:|---------|:------:|:-:|
| 3 | **Permissive prompt → 9× bluff increase** | t = −4.76 | **0.001** |
| 12 | **Neuroticism → larger bluff increase** | r = 0.638 | **0.047** |
| 17 | Low A → larger bluff increase | +13.4% vs +8.3% | pattern |

### C. Behavioral Proxy (agent-level, n = 10, no API cost)
| # | Finding | r | p |
|:-:|---------|:-:|:-:|
| 1 | **Question rate std → Neuroticism** | **0.923** | **0.0001** |
| 7 | **Cooperation keywords → Agreeableness** | **0.811** | **0.004** |
| — | Sentiment mean → Agreeableness | 0.791 | 0.007 |
| — | Sentiment std → Conscientiousness | 0.762 | 0.010 |

### D. GPT Judge (agent-level, n = 10, ~$0.10 total)
| # | Finding | r | p | Method |
|:-:|---------|:-:|:-:|:------|
| 2 | **GPT Pairwise (BT) → Extraversion** | **0.885** | **0.0007** | 225 pairwise calls |
| 8 | **GPT Multi-Turn → Neuroticism** | **0.799** | **0.006** | 3-turn deliberation |
| — | GPT Direct → Agreeableness | 0.680 | 0.031 | Single prompt |

### E. LLM Judge Intent Analysis (agent-level, 2,247 cached messages)
| # | Finding | r | p |
|:-:|---------|:-:|:-:|
| 4 | **Alliance rate → Agreeableness** | **+0.854** | **0.002** |
| 5 | **Threat rate → Agreeableness** (inverse) | **−0.845** | **0.002** |
| 6 | **Neutral rate → Agreeableness** | **+0.835** | **0.003** |
| 9 | **Bluff intent → Agreeableness** (inverse) | **−0.780** | **0.008** |

### F. Social Dynamics / Network
| # | Finding | Effect | p |
|:-:|---------|:------:|:-:|
| 13 | **Low Agreeableness → More retaliation** | t = −2.55 | **0.034** |
| 15 | **Challenge success: only 2.8%** | 2/72 correct | pattern |
| 16 | **Phase-dependent communication** | χ² = 187.4 | **< 0.001** |

### G. New NLP / Linguistic Findings (from 2026-05-21)
| # | Finding | Detail |
|:-:|---------|--------|
| 18 | **Bluffers use 6.78× more diverse vocabulary** | Lexical diversity: 0.516 vs 0.076 |
| 19 | **Prompt change barely shifts language style** | All features change < 10% despite 9× bluff increase |
| 20 | **Threats are contagious: 34.6% reciprocity** | Threat → next speaker also threatens |
| 21 | **Low-A, low-N agents threaten most before elimination** | Silas: 8 threat words in final 3 turns |
| 22 | **Eli and Finn speak first most often** | Not correlated with Extraversion (r = +0.208, p = 0.564) |
| 23 | **Chat volume does NOT predict Extraversion** | Game context overrides personality in talkativeness |

---

## Part 2: Would Transformers / Deep Learning Give More Findings?

### Honest Answer: Yes — But the ROI Diminishes

| Approach | What It Would Find | Cost | New Insight Probability |
|----------|-------------------|:----:|:----------------------:|
| **Fine-tune RoBERTa for bluff detection** | Classify if an agent is bluffing from their chat alone | Training: ~$5, Inference: free | 🟡 **Medium** — might detect subtle cues humans miss |
| **Sentence-BERT embeddings** | Cluster agents by chat similarity → compare to personality clusters | Free | 🟢 **High** — cheap and would validate behavioral proxy findings |
| **Topic modeling (BERTopic)** | Discover latent topics in chat → correlate with personality | Free | 🟢 **High** — might find traits express through specific conversational topics |
| **Emotion detection (fine-tuned BERT)** | Detect anger, fear, joy in chat → correlate with Neuroticism/Agreeableness | Free (pre-trained) | 🟢 **High** — emotion detection is well-established and maps directly to Big Five |
| **LSTM on turn sequences** | Predict next action from chat history | Training: ~$10 | 🔴 **Low** — dataset too small (686 turns) for sequence models |
| **LLM sentiment analysis** | Already done via LLM judge | $0 | Already covered |
| **Contrastive learning on agent pairs** | Learn what distinguishes agents' chat styles | Training: ~$10 | 🟡 **Medium** — interesting but complex |

### Highest-Value Deep Learning Additions

#### 1. Sentence-BERT Embedding Clustering (Free, 2 hours)
```
Input: All 7,542 messages → SBERT embeddings → UMAP → HDBSCAN clusters
Output: Agent groupings by chat style → compare against Big Five clusters
Cost: Free (pre-trained model)
Likely finding: "Agents cluster by Agreeableness naturally in embedding space"
```

#### 2. Emotion Detection via Pre-trained Model (Free, 1 hour)
```
Input: Each message → emotion classifier (anger, fear, joy, sadness, surprise, disgust)
Output: Per-agent emotion profile → correlate with Big Five
Cost: Free (HuggingFace `j-hartmann/emotion-english-distilroberta-base`)
Likely finding: "Neuroticism correlates with fear/anger expression rates"
```

#### 3. Topic Modeling via BERTopic (Free, 2 hours)
```
Input: All chat → BERTopic discovers 10-20 latent topics
Output: Topic prevalence per agent → correlate with personality
Likely finding: "High-O agents discuss strategy more; high-N agents discuss threats more"
```

### What Deep Learning Won't Fix

| Problem | Why DL Won't Help |
|---------|-------------------|
| **Small sample (10 agents)** | No amount of fancy modeling creates more data points |
| **BERT already failed** | Semantic models can't detect personality from role-played chat |
| **LLM judge already works** | GPT-4o-mini is already a transformer — adding another won't help |
| **Effect size ceiling** | r = 0.923 is near the maximum for personality-behavior correlations |

### Recommendation

**DO these 2 things (should yield 3-5 new findings, $0 cost):**

```bash
# 1. Emotion detection (30 lines of code)
from transformers import pipeline
emotion = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
chat["emotion"] = chat["message"].apply(lambda x: emotion(x[:512])[0]["label"])

# 2. BERTopic clustering (20 lines of code)
from bertopic import BERTopic
topic_model = BERTopic()
topics, probs = topic_model.fit_transform(chat["message"].tolist())
```

**DON'T bother with:**
- Training custom classifiers (too little data)
- LSTM/GRU sequence models (686 turns is insufficient)
- Contrastive learning (complex, uncertain gains)

### Final Assessment

| All 23 current findings | + DL emotion/topic analysis (est. 3–5 more) | Total | Conference-ready? |
|:------------------------|:-------------------------------------------:|:-----:|:-----------------:|
| 23 | ~5 | **~28** | ✅ **Yes, even without DL** |

Want me to run the emotion detection and BERTopic analyses now?
