"""Parser — extract structured records from raw game JSON events and chat."""

from __future__ import annotations

from typing import Any


def parse_game_meta(game: dict[str, Any]) -> dict[str, Any]:
    """Return top-level metadata for a game."""
    return {
        "game_id": game.get("game_id", "unknown"),
        "memory_enabled": game.get("memory_enabled", False),
    }


def parse_game_start(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract player names and initial cards from a ``game_start`` event."""
    players = event.get("players", [])
    return [
        {
            "player": p["name"],
            "initial_cards": list(p.get("cards", [])),
        }
        for p in players
    ]


def parse_turn_start(event: dict[str, Any]) -> dict[str, Any]:
    """Extract the active player and current player statuses."""
    return {
        "active_player": event.get("player", ""),
        "turn": event.get("turn", 0),
        "player_statuses": [
            {
                "player": s["name"],
                "coins": s["coins"],
                "influence_count": s["influence_count"],
                "alive": s["alive"],
            }
            for s in event.get("player_status", [])
        ],
    }


def parse_dual_process(event: dict[str, Any], turn: int) -> dict[str, Any]:
    """Extract dual-process decision attributes.

    Note: raw events only store ``s1_weight``. When ``s2_weight`` is
    absent from the event, it is inferred as ``1.0 - s1_weight`` so that
    both values are available for analysis.
    """
    s1_dec = event.get("s1_decision") or {}
    s2_dec = event.get("s2_decision") or {}

    s1_weight = event.get("s1_weight")
    # Infer s2_weight when not stored (most events only record s1_weight)
    s2_weight = event.get("s2_weight")
    if s2_weight is None and s1_weight is not None:
        s2_weight = 1.0 - s1_weight

    record = {
        "turn": turn,
        "player": event.get("player", ""),
        "decision_type": event.get("decision_type", ""),
        "s1_weight": s1_weight,
        "s2_weight": s2_weight,
        "chosen_system": event.get("chosen_system", ""),
        "agreed": event.get("agreed", False),
        "s1_action": s1_dec.get("action") if "action" in s1_dec else None,
        "s1_target": s1_dec.get("target") if "target" in s1_dec else None,
        "s1_challenge": s1_dec.get("challenge") if "challenge" in s1_dec else None,
        "s2_action": s2_dec.get("action") if "action" in s2_dec else None,
        "s2_target": s2_dec.get("target") if "target" in s2_dec else None,
        "s2_challenge": s2_dec.get("challenge") if "challenge" in s2_dec else None,
    }
    return record


def parse_action_announced(event: dict[str, Any], turn: int) -> dict[str, Any]:
    """Extract action announcement details."""
    return {
        "turn": turn,
        "player": event.get("player", ""),
        "action": event.get("action", ""),
        "target": event.get("target"),
        "was_bluff": event.get("was_bluff", False),
        "actual_cards": list(event.get("actual_cards", [])),
    }


def parse_challenge(event: dict[str, Any], turn: int) -> dict[str, Any]:
    """Extract a challenge event."""
    return {
        "turn": turn,
        "challenger": event.get("challenger", ""),
        "target": event.get("player", ""),
        "action": event.get("action", ""),
    }


def parse_influence_lost(event: dict[str, Any], turn: int) -> dict[str, Any]:
    """Extract an influence-lost event."""
    return {
        "turn": turn,
        "player": event.get("player", ""),
        "card": event.get("card", ""),
    }


def parse_player_eliminated(event: dict[str, Any], turn: int) -> dict[str, Any]:
    """Extract a player elimination event."""
    return {
        "turn": turn,
        "player": event.get("player", ""),
    }


def parse_game_over(event: dict[str, Any]) -> dict[str, Any]:
    """Extract game-over result."""
    return {
        "winner": event.get("winner", ""),
        "total_turns": event.get("turns", 0),
    }


def parse_chat_messages(game_id: str, chat_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract all chat messages into structured records."""
    records = []
    for msg in chat_list:
        records.append(
            {
                "game_id": game_id,
                "turn": msg.get("turn", 0),
                "phase": msg.get("phase", ""),
                "sender": msg.get("sender", ""),
                "recipient": msg.get("to", "") if msg.get("to") else "",
                "message": msg.get("message", ""),
            }
        )
    return records
