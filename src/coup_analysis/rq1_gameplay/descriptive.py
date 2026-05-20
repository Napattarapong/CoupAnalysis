"""Descriptive statistics — per-agent gameplay metrics."""

from __future__ import annotations

import pandas as pd

from coup_analysis.utils.helpers import setup_logging

logger = setup_logging(__name__)


def compute_descriptive_stats(turns: pd.DataFrame) -> pd.DataFrame:
    """Compute per-agent descriptive statistics across all games.

    Returns a DataFrame with one row per agent containing:
    - ``n_actions``, ``bluff_rate``, ``challenge_rate``
    - ``win_rate``, ``survival_rate``
    - Action distribution columns (proportion of each action type)
    """
    if turns.empty:
        logger.warning("Empty turns DataFrame — no descriptive stats to compute.")
        return pd.DataFrame()

    agents: list[str] = _discover_agents(turns)
    rows: list[dict] = []

    for agent in agents:
        # Actions taken by this agent
        agent_actions = turns[turns["active_player"] == agent].copy()
        n_actions = len(agent_actions)

        # Bluff rate
        n_bluffs = agent_actions["was_bluff"].sum() if n_actions > 0 else 0
        bluff_rate = n_bluffs / n_actions if n_actions > 0 else 0.0

        # Challenge rate: turns where this agent faced a challenge decision
        chall_col = "dp_challenge_player"
        if chall_col in turns.columns:
            agent_chall_opps = turns[turns[chall_col] == agent]
            n_chall_opps = len(agent_chall_opps)
            n_challenges = 0
            for _, row in agent_chall_opps.iterrows():
                s1 = row.get("dp_challenge_s1_challenge")
                s2 = row.get("dp_challenge_s2_challenge")
                chosen = row.get("dp_challenge_chosen_system", "")
                if chosen == "s1" and s1 is True:
                    n_challenges += 1
                elif chosen == "s2" and s2 is True:
                    n_challenges += 1
                elif chosen == "agreed":
                    # When both agree, either s1 or s2 captures the decision
                    val = s1 if s1 is not None else s2
                    if val is True:
                        n_challenges += 1
            challenge_rate = n_challenges / n_chall_opps if n_chall_opps > 0 else 0.0
        else:
            n_chall_opps = 0
            challenge_rate = 0.0

        # Win rate
        games_won = turns[turns["winner"] == agent]
        n_games_won = games_won["game_id"].nunique()
        n_games = turns["game_id"].nunique()
        win_rate = n_games_won / n_games if n_games > 0 else 0.0

        # Survival rate: proportion of games where agent was alive at game_over
        # (approximated: check last turn of each game for this agent)
        survival_count = 0
        total_games_played = 0
        for gid, grp in turns.groupby("game_id"):
            alive_col = f"{agent}_alive"
            if alive_col in grp.columns:
                total_games_played += 1
                last_status = grp[alive_col].iloc[-1]
                if last_status:
                    survival_count += 1
        survival_rate = survival_count / total_games_played if total_games_played > 0 else 0.0

        # Action distribution
        action_dist = agent_actions["action"].value_counts()
        action_dist_pct = action_dist / action_dist.sum() if action_dist.sum() > 0 else pd.Series(dtype=float)

        row: dict = {
            "agent": agent,
            "n_actions": n_actions,
            "n_bluffs": n_bluffs,
            "bluff_rate": round(bluff_rate, 4),
            "n_challenge_opportunities": n_chall_opps,
            "n_challenges": n_challenges,
            "challenge_rate": round(challenge_rate, 4),
            "n_games_won": n_games_won,
            "win_rate": round(win_rate, 4),
            "survival_rate": round(survival_rate, 4),
        }
        # Add action proportions
        all_actions = ["Income", "Foreign Aid", "Duke", "Assassin", "Ambassador", "Captain", "Coup", "Tax", "Steal", "Exchange"]
        for a in all_actions:
            row[f"action_{a}"] = round(action_dist_pct.get(a, 0.0), 4)

        rows.append(row)

    df = pd.DataFrame(rows).sort_values("agent").reset_index(drop=True)
    logger.info("Descriptive stats computed: %d agents", len(df))
    return df


def _discover_agents(turns: pd.DataFrame) -> list[str]:
    """Extract unique agent names from the turn DataFrame.

    Looks for columns of the form ``<name>_coins`` to identify agents.
    """
    agents: set[str] = set()
    for col in turns.columns:
        if col.endswith("_coins"):
            agents.add(col[: -len("_coins")])
        elif col.endswith("_influence"):
            agents.add(col[: -len("_influence")])
    return sorted(agents)