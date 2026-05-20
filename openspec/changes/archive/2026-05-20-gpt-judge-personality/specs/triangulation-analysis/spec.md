## ADDED Requirements

### Requirement: Collect all method results
The system SHALL collect personality scores from all available methods into a single comparison table:
- Ground truth (from system prompts)
- BERT predicted (existing)
- GPT Direct
- GPT Pairwise (Bradley-Terry)
- GPT Multi-Turn
- Behavioral proxy (best feature per trait)

#### Scenario: Comparison table
- **WHEN** all methods have produced scores
- **THEN** a table with shape 10 agents × 30 columns (6 methods × 5 traits) SHALL be generated

### Requirement: Compute method accuracy
The system SHALL compute per-method accuracy metrics against ground truth:
- Pearson r per trait
- Mean absolute error (MAE)
- Spearman ρ per trait

#### Scenario: Method ranking
- **WHEN** all accuracy metrics are computed
- **THEN** methods SHALL be ranked by mean Pearson r across all 5 traits

### Requirement: Generate convergence visualization
The system SHALL generate a figure showing the correlation between each method and ground truth for each Big Five trait, using a grouped bar chart with error bars.

#### Scenario: Convergence plot
- **WHEN** the figure is generated
- **THEN** it SHALL be saved to `figures/personality_method_comparison.png`

### Requirement: Update research summary
The system SHALL append the triangulation results to `RESULTS_SUMMARY.md`, including the method comparison table, convergence figure reference, and a recommended method for future work.

#### Scenario: Summary append
- **WHEN** all analysis is complete
- **THEN** a new "RQ2 Refined: Method Comparison" section SHALL be added to `RESULTS_SUMMARY.md`