## ADDED Requirements

### Requirement: Ground-truth personality extraction
The system SHALL accept a manually curated mapping of agent names to Big Five personality parameters (O, C, E, A, N) as a CSV file, with scores normalized to a 0–1 range for each trait.

#### Scenario: Load ground truth
- **WHEN** a CSV file `config/agent_personalities.csv` exists with columns [agent, openness, conscientiousness, extraversion, agreeableness, neuroticism]
- **THEN** the system SHALL load it into a DataFrame with agent as index

### Requirement: BERT-based personality scoring from chat
The system SHALL use a HuggingFace pre-trained transformer model (e.g., `Minej/bert-base-personality` or equivalent Big Five classifier) to score each agent's personality from their aggregated chat messages across all 18 games. Each agent's messages SHALL be concatenated into a single document and passed through the model to obtain O, C, E, A, N scores.

#### Scenario: Aggregate messages per agent
- **WHEN** chat messages are processed
- **THEN** all messages sent by each agent across all games SHALL be combined into one text per agent

#### Scenario: Model inference
- **WHEN** the aggregated text is passed through BERT
- **THEN** the output SHALL be five float scores in range [0, 1] corresponding to the Big Five traits

### Requirement: Correlation analysis
The system SHALL compute Pearson and Spearman correlation coefficients between the BERT-predicted personality scores and the ground-truth personality scores for each of the Big Five traits, and report with 95% confidence intervals and p-values.

#### Scenario: Per-trait correlation
- **WHEN** correlation analysis is run
- **THEN** a table SHALL be produced with rows = traits (O, C, E, A, N), columns = Pearson r, Pearson p, Spearman ρ, Spearman p, 95% CI

#### Scenario: Overall correlation matrix
- **WHEN** correlation analysis is run
- **THEN** a heatmap SHALL be generated showing the full cross-correlation matrix between all 5 predicted and all 5 ground-truth traits

### Requirement: Fallback personality scoring
If the BERT model produces low-quality scores (e.g., all near 0.5 or NaN), the system SHALL fall back to a lexicon-based approach using the NRC Emotion Lexicon or LIWC-style word counts from chat messages.

#### Scenario: BERT quality check
- **WHEN** predicted scores have variance < 0.01 across agents
- **THEN** a warning SHALL be logged and the fallback method SHALL be used instead