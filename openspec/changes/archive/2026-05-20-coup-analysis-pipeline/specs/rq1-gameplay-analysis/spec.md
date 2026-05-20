## ADDED Requirements

### Requirement: Compute descriptive gameplay statistics
The system SHALL compute per-agent descriptive statistics across all 18 games: bluff rate (bluffs / total actions), challenge rate (challenges issued / challenge opportunities), action distribution (proportion of each action type), win rate, and survival rate.

#### Scenario: Bluff rate calculation
- **WHEN** an agent performed 20 actions across all games, of which 8 were bluffs
- **THEN** the bluff rate for that agent SHALL be 0.40

#### Scenario: Action distribution table
- **WHEN** descriptive statistics are computed
- **THEN** a table SHALL be produced with rows = agents, columns = action types (Income, Foreign Aid, Duke, Assassin, Ambassador, Captain, Coup, Tax, Steal, Exchange), plus bluff rate, challenge rate

### Requirement: Logistic regression model for bluffing
The system SHALL fit a logistic regression model predicting the binary outcome `was_bluff` (1 = bluff, 0 = not bluff) using `s1_weight` and `s2_weight` as predictors, with robust standard errors clustered at the agent level.

#### Scenario: Base model equation
- **WHEN** the regression is run
- **THEN** the model SHALL use equation: $Logit(P) = \beta_0 + \beta_1(S1\_Weight) + \beta_2(S2\_Weight) + \epsilon$

#### Scenario: Model output includes inferential statistics
- **WHEN** the model summary is printed
- **THEN** it SHALL include coefficients, standard errors, z-statistics, p-values, pseudo-R², and AIC

### Requirement: Logistic regression model for challenging
The system SHALL fit a second logistic regression model predicting the binary outcome `did_challenge` using `s1_weight` and `s2_weight` as predictors, controlling for the number of alive opponents and the acting player's coin count.

#### Scenario: Challenge model includes control variables
- **WHEN** the challenge regression is fitted
- **THEN** the predictors SHALL include `s1_weight`, `s2_weight`, `num_alive_opponents`, and `actor_coins`

### Requirement: System agreement sub-group analysis
The system SHALL perform sub-group analysis comparing turns where System 1 and System 2 agreed versus disagreed, analyzing whether the chosen system (S1 vs S2) in disagreement turns differentially predicts bluff/challenge behavior.

#### Scenario: Agreement dummy interaction
- **WHEN** running the bluff regression
- **THEN** an interaction term `s1_weight * agreed` SHALL be tested