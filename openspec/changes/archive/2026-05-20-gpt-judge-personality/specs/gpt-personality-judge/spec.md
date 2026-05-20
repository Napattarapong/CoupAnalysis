## ADDED Requirements

### Requirement: Direct GPT personality scoring
The system SHALL send each agent's concatenated chat messages to `gpt-4o-mini` with a structured prompt requesting Big Five personality scores (O, C, E, A, N) on a 1–5 scale. The prompt SHALL instruct the model to infer personality from chat content, not meta-knowledge about the agent. Responses SHALL be returned in JSON format with scores and reasoning.

#### Scenario: Direct score for one agent
- **WHEN** the aggregated chat for Vex (147 messages) is sent to GPT
- **THEN** the response SHALL include `{"O": int, "C": int, "E": int, "A": int, "N": int, "reasoning": "..."}`

#### Scenario: All 10 agents scored
- **WHEN** the Direct strategy runs
- **THEN** exactly 10 API calls SHALL be made, one per agent

#### Scenario: Deterministic output
- **WHEN** the same agent's chat is sent twice with temperature=0
- **THEN** the scores SHALL be identical

### Requirement: Pairwise GPT comparison
The system SHALL present GPT with chat messages from two agents side-by-side and ask which one scores higher on a specific Big Five trait. Responses SHALL be "A", "B", or "tie".

#### Scenario: Complete pairwise design
- **WHEN** the pairwise strategy runs for all 5 traits
- **THEN** C(10,2) = 45 comparisons SHALL be made per trait, totaling 225 API calls

#### Scenario: Position randomization
- **WHEN** presenting agent pairs
- **THEN** the order of Agent A / Agent B SHALL be randomized to prevent position bias

#### Scenario: Cache all results
- **WHEN** any GPT response is received
- **THEN** it SHALL be cached to `results/cache/gpt_personality.json` with a unique key per (trait, agent_a, agent_b)

### Requirement: Multi-turn deliberation scoring
The system SHALL implement a three-turn scoring protocol for each agent:
1. Analysis turn: GPT reads all messages and analyzes communication style
2. Scoring turn: GPT assigns Big Five scores with evidence from specific messages
3. Reflection turn: GPT adjusts scores to account for game-strategy confounds

#### Scenario: Multi-turn for top agents
- **WHEN** the Multi-turn strategy runs
- **THEN** it SHALL score all 10 agents (30 API calls total)

#### Scenario: Citation requirement
- **WHEN** GPT provides scores in the scoring turn
- **THEN** it SHALL quote specific message excerpts as evidence for each trait score