## ADDED Requirements

### Requirement: Publication-quality tables
The system SHALL output all statistical results as formatted tables in two formats: CSV (for data sharing) and LaTeX (for publication). Tables SHALL include descriptive stats, regression summaries, correlation matrices, and group comparison results.

#### Scenario: Descriptive stats table
- **WHEN** descriptive statistics are computed
- **THEN** a LaTeX table and CSV SHALL be saved to `results/tables/descriptive_stats.tex` and `.csv`

#### Scenario: Regression summary table
- **WHEN** logistic regression models are fitted
- **THEN** coefficients, standard errors, p-values, and fit statistics SHALL be exported to `results/tables/regression_results.tex`

### Requirement: Publication-quality figures
The system SHALL generate and save the following figures to `figures/`:
- Bluff rate by agent (bar chart with error bars)
- Action distribution heatmap (agents × actions)
- ROC curves for logistic regression models
- Personality correlation heatmap (predicted × ground truth)
- Directed interaction network graph
- Metagame retaliation probability matrix

All figures SHALL use a consistent style (matplotlib/seaborn) with a minimum resolution of 300 DPI.

#### Scenario: Consistent styling
- **WHEN** any figure is generated
- **THEN** it SHALL use a shared style configuration (font family, color palette, figure size, DPI)

#### Scenario: Bluff rate bar chart
- **WHEN** descriptive stats are computed
- **THEN** a figure SHALL be saved at `figures/bluff_rate_by_agent.png`

### Requirement: Reproducible report generation
The system SHALL optionally generate a summary report (Markdown or Jupyter Notebook) that combines all tables and figures with narrative text explaining the findings for each research question.

#### Scenario: Generate summary report
- **WHEN** all analyses are complete
- **THEN** `results/report.md` SHALL be created with embedded figure references and table summaries