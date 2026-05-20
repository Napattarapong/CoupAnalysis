## ADDED Requirements

### Requirement: LLM-as-a-Judge intent classification
The system SHALL send each chat message to an LLM (OpenAI API or compatible endpoint) with a structured prompt that asks it to classify the message intent into one or more of: `[Persuasion]`, `[Retaliation]`, `[Threat]`, `[Bluff]`, `[Alliance]`, `[Neutral]`. The LLM SHALL use JSON mode to return structured results.

#### Scenario: Classify a chat message
- **WHEN** a chat message is sent to the LLM judge
- **THEN** the response SHALL include the detected intent labels and a confidence score

#### Scenario: Cache results locally
- **WHEN** an LLM judge response is received
- **THEN** the result SHALL be cached to `results/llm_judge_cache.json` to avoid re-querying on re-runs

### Requirement: Directed interaction graph
The system SHALL construct a weighted directed graph using `networkx` where nodes are agents and edges represent directed interactions. Edge weights SHALL be the count of interactions of a given type (challenge, attack, block, chat directed) from the source agent to the target agent.

#### Scenario: Build graph from interactions
- **WHEN** the interaction DataFrame is processed
- **THEN** a directed graph SHALL be created with one node per agent and edges weighted by interaction count

#### Scenario: Separate graphs per interaction type
- **WHEN** building the graph
- **THEN** separate sub-graphs SHALL be created for challenge interactions, attack interactions, and chat-directed interactions

### Requirement: Retaliation and persuasion analysis
The system SHALL analyze whether agents identified as high in Extraversion and Agreeableness (from RQ2 results) show higher rates of persuasion and retaliation behaviors as classified by the LLM judge.

#### Scenario: Extraversion vs persuasion rate
- **WHEN** agents are split into high/low Extraversion groups (median split)
- **THEN** the mean persuasion rate per group SHALL be compared using an independent t-test

#### Scenario: Agreeableness vs retaliation rate
- **WHEN** agents are split into high/low Agreeableness groups
- **THEN** the mean retaliation rate per group SHALL be compared

### Requirement: Metagame pattern detection
The system SHALL identify emergent metagame patterns by analyzing sequences of interactions — e.g., whether Agent A is more likely to target Agent B in turn N+1 if Agent B challenged or attacked Agent A in turn N.

#### Scenario: Retaliation lag-1 analysis
- **WHEN** analyzing turn sequences
- **THEN** the system SHALL compute the conditional probability P(Agent A targets Agent B at t+1 | Agent B targeted Agent A at t)