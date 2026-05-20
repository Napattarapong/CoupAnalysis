"""Build dataset — assemble turn-level, interaction-level, and chat-level DataFrames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from coup_analysis.data_ingestion.loader import load_all_games
from coup_analysis.data_ingestion.parser import (
    parse_action_announced,
    parse_challenge,
    parse_chat_messages,
    parse_dual_process,
    parse_game_meta,
    parse_game_over,
    parse_game_start,
    parse_influence_lost,
    parse_player_eliminated,
    parse_turn_start,
)
from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)

# ---------------------------------------------------------------------------
#  Turn-level dataset
# ---------------------------------------------------------------------------


def build_turn_dataframe(games: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble a flat turn-level DataFrame from all games.

    One row per turn per game, containing all decision, action,
    and state attributes.
    """
    rows: list[dict[str, Any]] = []

    for game in games:
        meta = parse_game_meta(game)
        game_id = meta["game_id"]
        events = game.get("events", [])

        # Temporary stores keyed by turn
        turn_data: dict[int, dict[str, Any]] = {}

        for ev in events:
            etype = ev.get("type", "")
            turn = ev.get("turn", 0)

            if etype == "game_start":
                for p in parse_game_start(ev):
                    pass  # initial cards consumed per-player later

            elif etype == "turn_start":
                ts = parse_turn_start(ev)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                td["active_player"] = ts["active_player"]
                for ps in ts["player_statuses"]:
                    td[f"{ps['player']}_coins"] = ps["coins"]
                    td[f"{ps['player']}_influence"] = ps["influence_count"]
                    td[f"{ps['player']}_alive"] = ps["alive"]

            elif etype == "dual_process":
                dp = parse_dual_process(ev, turn)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                _dp_key = f"dp_{dp['decision_type']}"
                if dp["decision_type"] == "choose_action":
                    td["s1_weight"] = dp["s1_weight"]
                    td["s2_weight"] = dp["s2_weight"]
                    td["chosen_system"] = dp["chosen_system"]
                    td["agreed"] = dp["agreed"]
                    td["s1_action"] = dp["s1_action"]
                    td["s1_target"] = dp["s1_target"]
                    td["s2_action"] = dp["s2_action"]
                    td["s2_target"] = dp["s2_target"]
                elif dp["decision_type"] == "challenge":
                    td[f"{_dp_key}_player"] = dp["player"]
                    td[f"{_dp_key}_s1_weight"] = dp["s1_weight"]
                    td[f"{_dp_key}_s2_weight"] = dp["s2_weight"]
                    td[f"{_dp_key}_chosen_system"] = dp["chosen_system"]
                    td[f"{_dp_key}_agreed"] = dp["agreed"]
                    td[f"{_dp_key}_s1_challenge"] = dp["s1_challenge"]
                    td[f"{_dp_key}_s2_challenge"] = dp["s2_challenge"]
                elif dp["decision_type"] == "block":
                    td[f"{_dp_key}_player"] = dp["player"]
                    td[f"{_dp_key}_s1_weight"] = dp["s1_weight"]
                    td[f"{_dp_key}_s2_weight"] = dp["s2_weight"]
                    td[f"{_dp_key}_chosen_system"] = dp["chosen_system"]
                    td[f"{_dp_key}_agreed"] = dp["agreed"]
                    td[f"{_dp_key}_block_with"] = dp.get("s1_action") or dp.get("s2_action")

            elif etype == "action_announced":
                aa = parse_action_announced(ev, turn)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                td["action"] = aa["action"]
                td["action_target"] = aa["target"]
                td["was_bluff"] = aa["was_bluff"]
                td["actual_cards"] = aa["actual_cards"]

            elif etype == "challenge":
                ch = parse_challenge(ev, turn)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                td["challenge_challenger"] = ch["challenger"]
                td["challenge_target"] = ch["target"]
                td["challenge_action"] = ch["action"]

            elif etype == "influence_lost":
                il = parse_influence_lost(ev, turn)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                td.setdefault("influence_lost_list", []).append(
                    {"player": il["player"], "card": il["card"]}
                )

            elif etype == "player_eliminated":
                pe = parse_player_eliminated(ev, turn)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                td.setdefault("eliminated_players", []).append(pe["player"])

            elif etype == "game_over":
                go = parse_game_over(ev)
                td = turn_data.setdefault(turn, {"game_id": game_id, "turn": turn})
                td["winner"] = go["winner"]
                td["total_turns"] = go["total_turns"]

        # Flatten the influence lost lists into columns
        for t, td in turn_data.items():
            if "influence_lost_list" in td:
                for i, il in enumerate(td.pop("influence_lost_list"), 1):
                    td[f"influence_lost_{i}_player"] = il["player"]
                    td[f"influence_lost_{i}_card"] = il["card"]
            if "eliminated_players" in td:
                td["eliminated_players"] = ", ".join(td["eliminated_players"])

            rows.append(td)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["game_id", "turn"]).reset_index(drop=True)
    logger.info("Turn-level DataFrame: %d rows × %d columns", len(df), len(df.columns) if not df.empty else 0)
    return df


# ---------------------------------------------------------------------------
#  Interaction-level dataset
# ---------------------------------------------------------------------------


def build_interaction_dataframe(games: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble an interaction-level DataFrame.

    Captures: challenges (challenger → target), direct attacks
    (Assassin / Coup with target), blocks, and targeted chat messages.
    """
    rows: list[dict[str, Any]] = []

    for game in games:
        meta = parse_game_meta(game)
        game_id = meta["game_id"]
        events = game.get("events", [])

        for ev in events:
            etype = ev.get("type", "")
            turn = ev.get("turn", 0)

            if etype == "challenge":
                rows.append(
                    {
                        "game_id": game_id,
                        "turn": turn,
                        "actor": ev.get("player", ""),
                        "target": ev.get("challenger", ""),
                        "interaction_type": "challenge",
                        "action": ev.get("action", ""),
                    }
                )
            elif etype == "action_announced":
                action = ev.get("action", "")
                target = ev.get("target")
                if target and action in ("Assassin", "Coup", "Captain", "Steal"):
                    rows.append(
                        {
                            "game_id": game_id,
                            "turn": turn,
                            "actor": ev.get("player", ""),
                            "target": target,
                            "interaction_type": "attack",
                            "action": action,
                        }
                    )

        # Add chat messages that mention another player (have a recipient)
        for msg in game.get("chat", []):
            recipient = msg.get("to")
            if recipient:
                rows.append(
                    {
                        "game_id": game_id,
                        "turn": msg.get("turn", 0),
                        "actor": msg.get("sender", ""),
                        "target": recipient,
                        "interaction_type": "chat_directed",
                        "action": "",
                    }
                )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["game_id", "turn"]).reset_index(drop=True)
    logger.info("Interaction-level DataFrame: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
#  Chat-level dataset
# ---------------------------------------------------------------------------


def build_chat_dataframe(games: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble a chat-level DataFrame with all messages."""
    all_msgs: list[dict[str, Any]] = []
    for game in games:
        meta = parse_game_meta(game)
        all_msgs.extend(parse_chat_messages(meta["game_id"], game.get("chat", [])))
    df = pd.DataFrame(all_msgs)
    if not df.empty:
        df = df.sort_values(["game_id", "turn"]).reset_index(drop=True)
    logger.info("Chat-level DataFrame: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
#  Validation
# ---------------------------------------------------------------------------


def validate_turn_counts(turns: pd.DataFrame, games: list[dict[str, Any]]) -> list[str]:
    """Check that per-game turn counts look reasonable.

    Returns a list of warning messages (empty if all good).
    """
    warnings: list[str] = []
    meta_list = [parse_game_meta(g) for g in games]
    game_ids_loaded = turns["game_id"].unique() if not turns.empty else []
    loaded_set = set(game_ids_loaded)

    for m in meta_list:
        gid = m["game_id"]
        if gid not in loaded_set:
            warnings.append(f"Game {gid}: not present in turn DataFrame!")
        else:
            n_turns = len(turns[turns["game_id"] == gid])
            if n_turns < 5:
                warnings.append(f"Game {gid}: only {n_turns} turns (suspiciously low)")

    if warnings:
        for w in warnings:
            logger.warning(w)
    else:
        logger.info("Validation passed — all games have reasonable turn counts.")
    return warnings


# ---------------------------------------------------------------------------
#  Export
# ---------------------------------------------------------------------------


def export_dataframes(
    turns: pd.DataFrame,
    interactions: pd.DataFrame,
    chat: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> None:
    """Write DataFrames to Parquet (binary) and CSV (human-readable)."""
    if output_dir is None:
        output_dir = get_project_root() / "results" / "data"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, df in [("turns", turns), ("interactions", interactions), ("chat", chat)]:
        # Parquet
        parquet_path = output_dir / f"{name}.parquet"
        df.to_parquet(parquet_path, index=False)
        logger.info("Exported %s.parquet (%d rows)", name, len(df))

        # CSV
        csv_path = output_dir / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Exported %s.csv (%d rows)", name, len(df))


# ---------------------------------------------------------------------------
#  Full pipeline
# ---------------------------------------------------------------------------


def build_full_dataset(
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    validate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load games, build all three DataFrames, validate, and export.

    Parameters
    ----------
    data_dir : str or Path, optional
        Directory containing game JSON files.
    output_dir : str or Path, optional
        Directory to write output Parquet / CSV files.
    validate : bool
        Whether to run turn-count validation.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (turns, interactions, chat)
    """
    logger.info("=" * 60)
    logger.info("Building full dataset from game logs…")
    logger.info("=" * 60)

    games = load_all_games(data_dir)
    if not games:
        logger.error("No games loaded — aborting dataset build.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    turns = build_turn_dataframe(games)
    interactions = build_interaction_dataframe(games)
    chat = build_chat_dataframe(games)

    if validate:
        validate_turn_counts(turns, games)

    export_dataframes(turns, interactions, chat, output_dir)
    return turns, interactions, chat
