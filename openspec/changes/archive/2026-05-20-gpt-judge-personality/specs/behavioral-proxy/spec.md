## ADDED Requirements

### Requirement: Extract message-level features
The system SHALL compute the following features per chat message for each agent:
- Message length (character count)
- Sentiment score (positive/negative via TextBlob or VADER)
- First-person pronoun rate ("I", "me", "my" / total words)
- Question rate (? count / total words)
- Exclamation rate (! count / total words)
- Threat keyword count per message (predefined keyword list)
- Cooperation keyword count per message

#### Scenario: Feature extraction
- **WHEN** a chat DataFrame is passed to the behavioral proxy module
- **THEN** each message SHALL receive all 7 feature columns

### Requirement: Aggregate per-agent
The system SHALL aggregate per-message features to the agent level (mean and std for each feature), producing a 10×14 behavioral profile matrix (10 agents × 7 features × {mean, std}).

#### Scenario: Agent profiling
- **WHEN** aggregation is complete
- **THEN** each agent SHALL have 14 behavioral features

### Requirement: Correlate behavioral features with ground truth
The system SHALL compute Pearson correlation between each behavioral feature and each Big Five ground-truth trait, and identify the strongest behavioral-personality associations.

#### Scenario: Feature-trait correlation
- **WHEN** behavioral features are computed
- **THEN** a 14×5 correlation matrix SHALL be generated and saved