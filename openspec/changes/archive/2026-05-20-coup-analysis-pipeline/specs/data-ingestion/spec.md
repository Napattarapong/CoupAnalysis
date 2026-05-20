## ADDED Requirements

### Requirement: Parse game JSON logs
The system SHALL parse all 18 game JSON files from the `scheduled/` directory and extract structured data into pandas DataFrames.

#### Scenario: Load all game files
- **WHEN** the pipeline is invoked with no game filter
- **THEN** all JSON files matching `game_*.json` in `scheduled/` are loaded into memory

#### Scenario: Handle malformed JSON
- **WHEN** a game file contains invalid JSON
- **THEN** the system SHALL skip the file and log a warning without crashing

### Requirement: Produce turn-level DataFrame
The system SHALL produce a flat turn-level DataFrame with one row per turn per game containing: game_id, turn_number, active_player, all player statuses (coins, influence_count, alive), action chosen, was_bluff, s1_weight, s2_weight, chosen_system, decision_type, and challenge/block outcomes.

#### Scenario: Turn events are joined correctly
- **WHEN** a game has 30 turns
- **THEN** the turn-level DataFrame SHALL have exactly 30 rows for that game

#### Scenario: Dual-process attributes present
- **WHEN** a `dual_process` event of type `choose_action` is parsed
- **THEN** the DataFrame SHALL include `s1_weight`, `s2_weight`, `chosen_system`, `agreed`, and the action decision fields

### Requirement: Produce interaction-level DataFrame
The system SHALL produce an interaction-level DataFrame capturing cross-player events: challenges (challenger → target), direct attacks (Assassin/Coup with target), blocks (blocker → actor), and chat messages referencing another player.

#### Scenario: Challenge recorded as interaction
- **WHEN** player A challenges player B's action on turn T
- **THEN** the interaction DataFrame SHALL have a row with actor=B, target=A, interaction_type="challenge", turn=T, game_id

### Requirement: Produce chat-level DataFrame
The system SHALL extract all chat messages into a separate DataFrame with columns: game_id, turn, phase, sender, recipient, message_text.

#### Scenario: Chat messages parsed
- **WHEN** a game contains 40 chat messages
- **THEN** the chat DataFrame SHALL have 40 rows for that game

#### Scenario: Null recipients handled
- **WHEN** a chat message has `"to": null`
- **THEN** the recipient column SHALL be empty string (not NaN)

### Requirement: pathlib-based file resolution
The system SHALL use `pathlib.Path` exclusively for all file and directory operations. No hardcoded or OS-specific path separators SHALL be used.

#### Scenario: Cross-platform path resolution
- **WHEN** the pipeline runs on Windows or macOS/Linux
- **THEN** all paths resolve correctly without manual modification

### Requirement: `pathlib`-based cross-platform path resolution
All file and directory paths in the pipeline SHALL be constructed using `pathlib.Path` objects. No raw string paths with hardcoded separators, `os.path.join`, or `os.getcwd()` are permitted. The project root SHALL be discovered relative to the source file location using `Path(__file__).resolve().parent`.

#### Scenario: Windows path resolution
- **WHEN** the pipeline runs on Windows (e.g., `C:\Users\...`)
- **THEN** `Path` SHALL produce backslash-separated paths correctly

#### Scenario: Unix/macOS path resolution
- **WHEN** the pipeline runs on macOS or Linux (e.g., `/Users/...`)
- **THEN** `Path` SHALL produce forward-slash-separated paths correctly

#### Scenario: Relative imports work from any working directory
- **WHEN** the user runs `python src/coup_analysis/run.py` from any working directory
- **THEN** data paths resolve relative to the source file location, not `os.getcwd()`