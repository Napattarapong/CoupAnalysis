# Research Proposal: Influence of Cognitive Architecture and Personality on LLM Agent Behavior in Imperfect-Information Games

## 1. Overview and Motivation

This research presents an analysis of the behavior of AI Agents driven by Large Language Models (LLMs) in a simulated imperfect-information environment (the game of Coup). The study focuses on the impact of a dual-system decision-making architecture (Dual-Process Theory: System 1 / System 2) and pre-assigned personality traits (Assigned Big Five Personality) on gameplay strategies and social dynamics expressed through natural language.

The dataset comprises an experiment utilizing a **Balanced Incomplete Block Design (BIBD)** consisting of **18 games**, featuring **10 agents** paired in a balanced competitive structure.

---

## 2. Research Questions (RQs)

To encompass both Behavioral Science and Psychology dimensions, the research questions are divided into three main topics:

### RQ1: Influence of Cognitive Differences

**Question:** Do decision-weighting structures (System 1 and System 2 Weights) significantly influence strategic gameplay behaviors, such as bluffing and challenging?

- **Hypothesis:** Agents relying heavily on System 1 will exhibit a higher rate of aggressive gameplay, whereas agents utilizing System 2 will focus on safe resource accumulation strategies.

### RQ2: Personality Manifestation

**Question:** Can Large Language Models (LLMs) consistently manifest behaviors and chat messages (Linguistic Manifestation) that align with their assigned Big Five personalities defined in their system prompts (Ground Truth) within a highly deceptive environment?

- **Hypothesis:** Personality scores extracted from conversational text via NLP processes will have a positive correlation with the original assigned personality structure.

### RQ3: Emergent Social Behaviors

**Question:** Can agents with distinct personalities and cognitive processes develop complex, human-like social strategies, such as persuasion and retaliation?

- **Hypothesis:** Retaliatory and persuasive behaviors will covary with the agent's levels of Extraversion and Agreeableness.

---

## 3. Methodology

### 3.1 Data Preparation

- **Dataset:** JSON log files of 18 games (10 distinct agents, encountering each other exactly twice).
- **Unit of Analysis:** Analysis conducted at the Turn and Interaction level (yielding an estimated 600–700 Turns of data).

### 3.2 Analytical Pipeline for RQ1 (Gameplay Behavior)

- **Descriptive Statistics:** Calculate Bluff Rate, Challenge Rate, Action Distribution, and Win/Survival Rate for each agent to establish the existence of individual differences.
- **Inferential Statistics:** Utilize **Logistic Regression** (as the dependent variables are binary, e.g., Decision to Bluff = 1, Do Not Bluff = 0).
  - Base Equation:

$$
Logit(P) = \beta_0 + \beta_1(S1\_Weight) + \beta_2(S2\_Weight) + \epsilon
$$

### 3.3 Analytical Pipeline for RQ2 (Predicting Personality vs. Ground Truth)

- **Ground Truth Definition:** Extract the Big Five parameters from the System Prompt of each agent.
- **NLP Extraction:** Process chat logs through a Pre-trained BERT Model for personality prediction (e.g., `bert-base-personality`) to obtain estimated scores for $O, C, E, A, N$.
- **Validation:** Apply Pearson/Spearman Correlation Analysis to determine the relationship between the NLP model's predicted scores and the actual scores in the System Prompt.

### 3.4 Analytical Pipeline for RQ3 (Human-like Social Dynamics)

- **LLM-as-a-Judge Annotator:** Employ an advanced LLM to evaluate and label conversational text per turn for Intent Classification, such as `[Persuasion]`, `[Retaliation]`, `[Threat]`, `[Neutral]`.
- **Network Analysis:** Construct a Directed Graph summarizing agent interactions to analyze emergent Metagames (e.g., Agent A consistently targeting Agent B after being blocked in a previous turn).

### 3.5 Reproducibility and Engineering Standards

To ensure open science and strict reproducibility, the data parsing and analysis pipelines are constructed using Python's object-oriented `pathlib` module. This architectural choice provides several critical advantages for peer review:

- **Machine-Agnostic Execution:** Ensures that reviewers and readers can seamlessly clone the repository and execute the codebase on any local environment (e.g., Windows `C:\Users\...` or macOS/Linux `/Users/...`) without requiring manual path modifications.
- **OS-Agnostic Path Handling:** Automatically resolves directory separators dynamically, guaranteeing cross-platform compatibility across the computational pipeline.
- **Clean Code and Software Engineering Standards:** Maintains a highly professional and structured codebase that adheres to modern software engineering best practices, minimizing environment-specific execution errors.

---

## 4. Discussion and Implications

This section will discuss the obtained statistical results in comparison with human behavioral baselines:

- **Bounded Rationality:** Discuss whether agents exhibit human-like irrationality when forced to make decisions under constraints and with incomplete information.
- **Prompt Adherence Limits:** Critique the limitations of LLMs in maintaining their roles (Roleplay) when faced with in-game situations that pressure them to abandon their personality for the sake of survival (Survival vs. Personality Integrity).
