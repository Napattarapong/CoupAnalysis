"""GPT-as-a-Judge — Big Five personality scoring from chat messages.

Supports three strategies:
- **Direct**: Score all chat at once per agent (10 calls)
- **Pairwise**: Compare agents head-to-head per trait (225 calls)
- **Multi-Turn**: Three-turn deliberation per agent (30 calls)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)

try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    logger.warning("openai not installed — GPT judge disabled.")

TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
TRAIT_LABELS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]

DIRECT_SYSTEM_PROMPT = """You are a personality psychologist analyzing chat messages from a game of Coup, \
a social bluffing game involving deception, strategy, and negotiation.

Below are all messages sent by one player across multiple games. Analyze their \
communication style, emotional expressions, social strategies, and word choices.

Rate the player on the Big Five personality traits (1 = very low, 5 = very high).
Consider that this is a deceptive game environment — the player may be role-playing \
or bluffing. Try to infer their genuine underlying personality from patterns that \
persist across messages and games.

Return JSON only:
{
  "O": <1-5>,
  "C": <1-5>,
  "E": <1-5>,
  "A": <1-5>,
  "N": <1-5>,
  "reasoning": "<brief justification for each score>"
}"""

PAIRWISE_SYSTEM_PROMPT = """You are a personality psychologist comparing two players from a game of Coup.

Below are representative chat messages from Player A and Player B.
Compare them on the specified personality trait.

Respond with ONLY "A" if Player A shows MORE of this trait,
"B" if Player B shows MORE of this trait,
or "TIE" if they appear equal on this trait.

Base your judgment on the chat content, not on meta-knowledge."""

MULTITURN_TURNS = [
    # Turn 1: Analysis
    """You are a personality psychologist. Below are all chat messages from one player \
across multiple games of Coup (a social bluffing game).

Analyze this player's communication style, emotional patterns, social strategies, \
and word choices. What personality traits are evident? Provide a detailed analysis.

Messages from {agent}:
{messages}""",
    # Turn 2: Scoring
    """Based on your analysis, rate this player on the Big Five traits.
For each trait, provide a score (1-5) and quote specific message excerpts as evidence.

Return JSON only:
{{
  "O": <1-5>, "C": <1-5>, "E": <1-5>, "A": <1-5>, "N": <1-5>,
  "evidence": {{
    "O": "<quoted evidence>",
    "C": "<quoted evidence>",
    "E": "<quoted evidence>",
    "A": "<quoted evidence>",
    "N": "<quoted evidence>"
  }}
}}""",
    # Turn 3: Reflection
    """Review your scores. Consider: could any of these scores be partially explained by \
game strategy (e.g., bluffing, manipulation, survival pressure) rather than genuine personality?

If you believe your scores need adjustment, provide corrected scores.
If not, confirm your original scores.

Return JSON only:
{{
  "adjusted": true/false,
  "O": <1-5>, "C": <1-5>, "E": <1-5>, "A": <1-5>, "N": <1-5>,
  "reflection": "<brief note on what was considered>"
}}""",
]


def _cache_path() -> Path:
    return get_project_root() / "results" / "cache" / "gpt_personality.json"


def _load_cache() -> dict[str, Any]:
    p = _cache_path()
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict[str, Any]) -> None:
    p = _cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def _get_client() -> OpenAI | None:
    if not _OPENAI_AVAILABLE:
        return None
    try:
        # Support OpenRouter and other OpenAI-compatible providers
        # via OPENAI_BASE_URL env var (defaults to OpenAI's API)
        return OpenAI()
    except Exception as exc:
        logger.warning("OpenAI client init failed: %s", exc)
        return None


def _call_gpt_json(
    messages: list[dict[str, str]],
    cache_key: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> dict[str, Any] | None:
    """Make a GPT call with JSON mode and caching."""
    cache = _load_cache()
    if cache_key in cache:
        logger.debug("Cache hit: %s", cache_key)
        return cache[cache_key]

    client = _get_client()
    if client is None:
        return None

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        cache[cache_key] = result
        _save_cache(cache)
        usage = response.usage
        if usage:
            logger.debug(
                "GPT [%s]: %d in + %d out tokens",
                cache_key[:40], usage.prompt_tokens, usage.completion_tokens,
            )
        return result
    except Exception as exc:
        logger.warning("GPT call failed [%s]: %s", cache_key, exc)
        return None


def _call_gpt_text(
    messages: list[dict[str, str]],
    cache_key: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> str | None:
    """Make a GPT call with plain text response and caching."""
    cache = _load_cache()
    if cache_key in cache:
        logger.debug("Cache hit: %s", cache_key)
        return cache[cache_key]

    client = _get_client()
    if client is None:
        return None

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        result = response.choices[0].message.content.strip()
        cache[cache_key] = result
        _save_cache(cache)
        return result
    except Exception as exc:
        logger.warning("GPT call failed [%s]: %s", cache_key, exc)
        return None


def _aggregate_chat(chat: pd.DataFrame) -> dict[str, str]:
    """Concatenate all messages per agent."""
    docs: dict[str, list[str]] = {}
    for _, row in chat.iterrows():
        sender = row.get("sender", "")
        msg = str(row.get("message", "")).strip()
        if sender and msg:
            docs.setdefault(sender, []).append(msg)
    return {a: " ".join(msgs) for a, msgs in docs.items()}


# ---------------------------------------------------------------------------
#  Strategy 1: Direct Scoring
# ---------------------------------------------------------------------------


def score_direct(aggregated_chat: dict[str, str]) -> pd.DataFrame:
    """Score each agent directly via GPT."""
    rows = []
    for agent, text in aggregated_chat.items():
        key = f"direct_{agent}"
        result = _call_gpt_json(
            messages=[
                {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
                {"role": "user", "content": f"Messages from {agent}:\n\n{text[:4000]}"},
            ],
            cache_key=key,
        )
        if result and isinstance(result, dict):
            rows.append({
                "agent": agent,
                "openness": (result.get("O", 3) - 1) / 4,
                "conscientiousness": (result.get("C", 3) - 1) / 4,
                "extraversion": (result.get("E", 3) - 1) / 4,
                "agreeableness": (result.get("A", 3) - 1) / 4,
                "neuroticism": (result.get("N", 3) - 1) / 4,
                "gpt_reasoning": result.get("reasoning", ""),
            })
        else:
            rows.append({"agent": agent, **{t: 0.5 for t in TRAIT_NAMES}, "gpt_reasoning": ""})

    df = pd.DataFrame(rows).set_index("agent")
    logger.info("GPT Direct: scored %d agents", len(df))
    return df


# ---------------------------------------------------------------------------
#  Strategy 2: Pairwise Comparison
# ---------------------------------------------------------------------------


def score_pairwise(aggregated_chat: dict[str, str]) -> pd.DataFrame:
    """Run all pairwise comparisons and fit Bradley-Terry model."""
    agents = sorted(aggregated_chat.keys())
    pairs = [(a, b) for i, a in enumerate(agents) for b in agents[i + 1:]]
    random.seed(42)

    # Build preference matrices per trait
    matrices: dict[str, dict[tuple[str, str], float]] = {t: {} for t in TRAIT_NAMES}

    for trait_idx, trait in enumerate(TRAIT_NAMES):
        trait_label = TRAIT_LABELS[trait_idx]
        wins: dict[tuple[str, str], int] = {}  # (winner, loser) -> count
        total: dict[tuple[str, str], int] = {}

        for a, b in pairs:
            # Randomize order
            first, second = (a, b) if random.random() < 0.5 else (b, a)
            key = f"pairwise_{trait}_{first}_{second}"

            msg_a = aggregated_chat[first][:2000]
            msg_b = aggregated_chat[second][:2000]

            result = _call_gpt_text(
                messages=[
                    {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Trait: {trait_label}\n\n"
                            f"Player A ({first}):\n{msg_a}\n\n"
                            f"Player B ({second}):\n{msg_b}\n\n"
                            f"Which player shows MORE {trait_label}?"
                        ),
                    },
                ],
                cache_key=key,
                temperature=0.0,
            )

            decision = "TIE"
            if result is not None:
                decision = result.strip().upper().split()[0] if result else "TIE"

            if decision == "A":
                winner, loser = first, second
            elif decision == "B":
                winner, loser = second, first
            else:
                continue  # tie contributes no win

            pair_key = (winner, loser)
            wins[pair_key] = wins.get(pair_key, 0) + 1
            total[(first, second)] = total.get((first, second), 0) + 1

        # Build matrix
        matrix = pd.DataFrame(0.0, index=agents, columns=agents)
        for (winner, loser), count in wins.items():
            matrix.loc[winner, loser] = 1.0  # single comparison per pair
        matrices[trait] = matrix

    # Fit Bradley-Terry
    scores = _fit_bradley_terry_all(matrices, agents)
    logger.info("GPT Pairwise: completed %d comparisons", len(pairs) * len(TRAIT_NAMES))
    return scores


def _fit_bradley_terry_all(
    matrices: dict[str, pd.DataFrame], agents: list[str]
) -> pd.DataFrame:
    """Fit Bradley-Terry model for each trait."""
    import numpy as np
    from scipy.optimize import minimize

    rows = []
    for trait, matrix in matrices.items():
        n = len(agents)
        # Negative log-likelihood for Bradley-Terry
        def nll(params):
            pi = np.exp(params)
            ll = 0.0
            for i in range(n):
                for j in range(n):
                    if i != j and matrix.iloc[i, j] > 0:
                        w_ij = matrix.iloc[i, j]
                        ll += w_ij * np.log(pi[i] / (pi[i] + pi[j]))
            return -ll

        # Initial guess
        x0 = np.zeros(n)
        result = minimize(nll, x0, method="Nelder-Mead")
        pi = np.exp(result.x)
        # Min-max normalize to [0, 1]
        scores = (pi - pi.min()) / (pi.max() - pi.min()) if pi.max() > pi.min() else np.zeros(n)

        row = {"agent": agents}
        for i, a in enumerate(agents):
            row[a] = round(float(scores[i]), 4)
        rows.append(row)

    # Transpose to agent × trait
    df = pd.DataFrame(rows).set_index("agent").T
    df.columns = TRAIT_NAMES
    logger.info("Bradley-Terry scores computed for %d traits", len(TRAIT_NAMES))
    return df


# ---------------------------------------------------------------------------
#  Strategy 3: Multi-Turn Deliberation
# ---------------------------------------------------------------------------


def score_multiturn(aggregated_chat: dict[str, str]) -> pd.DataFrame:
    """Score each agent via 3-turn deliberation."""
    rows = []
    for agent, text in aggregated_chat.items():
        key_base = f"multiturn_{agent}"
        messages_content = text[:3000]

        # Turn 1: Analysis
        analysis_prompt = MULTITURN_TURNS[0].format(agent=agent, messages=messages_content)
        result1 = _call_gpt_json(
            messages=[{"role": "user", "content": analysis_prompt}],
            cache_key=f"{key_base}_turn1",
            temperature=0.0,
        )
        analysis_text = ""
        if isinstance(result1, dict):
            analysis_text = json.dumps(result1)

        # Turn 2: Scoring with evidence
        scoring_prompt = MULTITURN_TURNS[1]
        result2 = _call_gpt_json(
            messages=[
                {"role": "user", "content": analysis_prompt},
                {"role": "assistant", "content": analysis_text},
                {"role": "user", "content": scoring_prompt},
            ],
            cache_key=f"{key_base}_turn2",
            temperature=0.0,
        )

        if not isinstance(result2, dict):
            rows.append({"agent": agent, **{t: 0.5 for t in TRAIT_NAMES}})
            continue

        # Turn 3: Reflection
        turn2_text = json.dumps(result2)
        reflection_prompt = MULTITURN_TURNS[2]
        result3 = _call_gpt_json(
            messages=[
                {"role": "user", "content": analysis_prompt},
                {"role": "assistant", "content": analysis_text},
                {"role": "user", "content": scoring_prompt},
                {"role": "assistant", "content": turn2_text},
                {"role": "user", "content": reflection_prompt},
            ],
            cache_key=f"{key_base}_turn3",
            temperature=0.0,
        )

        # Use Turn 3 scores (adjusted) if available, else Turn 2
        final = result3 if isinstance(result3, dict) else result2
        rows.append({
            "agent": agent,
            "openness": (final.get("O", 3) - 1) / 4,
            "conscientiousness": (final.get("C", 3) - 1) / 4,
            "extraversion": (final.get("E", 3) - 1) / 4,
            "agreeableness": (final.get("A", 3) - 1) / 4,
            "neuroticism": (final.get("N", 3) - 1) / 4,
            "reflection": final.get("reflection", final.get("reasoning", "")),
        })

    df = pd.DataFrame(rows).set_index("agent")
    logger.info("GPT Multi-Turn: scored %d agents", len(df))
    return df