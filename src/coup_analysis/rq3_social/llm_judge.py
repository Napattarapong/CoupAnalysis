"""LLM-as-a-Judge — intent classification for chat messages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)

# Optional import
try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    logger.warning("openai not installed — LLM judge disabled.")


SYSTEM_PROMPT = """You are a social-intent classifier analyzing chat messages from a game of Coup, \
a bluffing and deception game. For each message, classify the intent into one or more of the \
following categories:

- Persuasion: Attempting to convince another player to do or not do something
- Retaliation: Expressing intent to get back at someone for a previous action
- Threat: Warning of negative consequences if the target does/doesn't act a certain way
- Bluff: Making a false claim or trying to appear stronger/weaker than actual position
- Alliance: Proposing or acknowledging cooperation with another player
- Neutral: No strong social intent — casual conversation, commentary, thinking aloud

Respond in JSON format with:
{
  "intents": ["<category>", ...],
  "confidence": <0.0-1.0>,
  "reasoning": "<brief justification>"
}"""


def build_prompt(sender: str, message: str, turn: int, phase: str) -> list[dict[str, str]]:
    """Build the chat completion prompt for a single message."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Turn {turn} ({phase}) — {sender} says:\n"
                f"\"{message}\"\n\n"
                "Classify the intent."
            ),
        },
    ]


def _load_cache(cache_path: Path) -> dict[str, Any]:
    """Load cached LLM judge results."""
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_cache(cache: dict[str, Any], cache_path: Path) -> None:
    """Save cache to disk."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=2)


def _message_key(msg: dict[str, Any]) -> str:
    """Unique key for caching."""
    return f"{msg['game_id']}_{msg['turn']}_{msg['sender']}_{msg['phase']}"


def classify_messages(
    chat: pd.DataFrame,
    model: str | None = None,
    temperature: float | None = None,
    cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Classify each chat message using an LLM judge.

    Appends columns: ``llm_intents``, ``llm_confidence``, ``llm_reasoning``
    to the chat DataFrame. Results are cached to avoid re-querying.

    Parameters
    ----------
    chat : pd.DataFrame
        Chat-level DataFrame with columns: game_id, turn, sender, message, phase.
    model : str, optional
        OpenAI model name. Defaults to config.
    temperature : float, optional
        Sampling temperature. Defaults to 0.0.
    cache_path : str or Path, optional
        Path for caching results.

    Returns
    -------
    pd.DataFrame
        Chat DataFrame with LLM judge columns appended.
    """
    if not _OPENAI_AVAILABLE:
        logger.warning("OpenAI not available — returning chat unchanged.")
        chat["llm_intents"] = ""
        chat["llm_confidence"] = 0.0
        chat["llm_reasoning"] = ""
        return chat

    cfg = load_config()
    judge_cfg = cfg["rq3"]["llm_judge"]
    model = model or judge_cfg["model"]
    temperature = temperature if temperature is not None else judge_cfg["temperature"]

    if cache_path is None:
        cache_path = get_project_root() / judge_cfg["cache_path"]
    cache_path = Path(cache_path)
    cache = _load_cache(cache_path)

    client = OpenAI()
    intents_list: list[str] = []
    conf_list: list[float] = []
    reason_list: list[str] = []

    messages = chat.to_dict("records")

    for i, msg in enumerate(messages):
        key = _message_key(msg)
        if key in cache:
            result = cache[key]
        else:
            try:
                prompt = build_prompt(
                    sender=msg.get("sender", ""),
                    message=str(msg.get("message", "")),
                    turn=int(msg.get("turn", 0)),
                    phase=msg.get("phase", ""),
                )
                response = client.chat.completions.create(
                    model=model,
                    messages=prompt,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                result = json.loads(response.choices[0].message.content)
                cache[key] = result
                _save_cache(cache, cache_path)
            except Exception as exc:
                logger.warning("LLM judge failed for %s: %s", key, exc)
                result = {"intents": [], "confidence": 0.0, "reasoning": "error"}

        intents_list.append(", ".join(result.get("intents", [])))
        conf_list.append(float(result.get("confidence", 0.0)))
        reason_list.append(result.get("reasoning", ""))

    chat = chat.copy()
    chat["llm_intents"] = intents_list
    chat["llm_confidence"] = conf_list
    chat["llm_reasoning"] = reason_list
    logger.info("LLM judge classified %d messages", len(chat))
    return chat