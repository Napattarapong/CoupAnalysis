## ADDED Requirements

### Requirement: Build pairwise preference matrix
The system SHALL convert raw pairwise GPT comparisons into a 10×10 preference matrix for each trait, where entry (i, j) = proportion of times agent i was judged as having more of the trait than agent j.

#### Scenario: Matrix construction
- **WHEN** 45 comparisons are completed for a trait
- **THEN** a 10×10 matrix SHALL be built with values in [0, 1]

### Requirement: Fit Bradley-Terry model
The system SHALL fit a Bradley-Terry model to the preference matrix to estimate latent trait scores for each agent. The model SHALL use maximum likelihood estimation.

#### Scenario: Score estimation
- **WHEN** the Bradley-Terry model is fitted
- **THEN** each agent SHALL receive a score in [0, 1] representing their relative standing on the trait

#### Scenario: Transitivity check
- **WHEN** the pairwise data is collected
- **THEN** the system SHALL compute and report the rate of circular triads (intransitive comparisons) as a quality metric

### Requirement: Normalize Bradley-Terry scores
The system SHALL normalize Bradley-Terry scores to a 0–1 range for direct comparison with ground-truth scores.

#### Scenario: Score normalization
- **WHEN** Bradley-Terry scores are computed
- **THEN** they SHALL be min-max normalized to [0, 1]