"""BERT extractor — predict Big Five personality scores from chat text."""

from __future__ import annotations

import numpy as np
import pandas as pd

from coup_analysis.utils.helpers import load_config, setup_logging

logger = setup_logging(__name__)

# Optional import — model may not be available in all environments
try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed — BERT personality extraction disabled.")


def aggregate_chat_per_agent(chat: pd.DataFrame) -> dict[str, str]:
    """Concatenate all chat messages per agent into a single document.

    Parameters
    ----------
    chat : pd.DataFrame
        Chat-level DataFrame with ``sender`` and ``message`` columns.

    Returns
    -------
    dict[str, str]
        Mapping from agent name to concatenated chat text.
    """
    if chat.empty:
        logger.warning("Empty chat DataFrame — no messages to aggregate.")
        return {}

    documents: dict[str, list[str]] = {}
    for _, row in chat.iterrows():
        sender = row.get("sender", "")
        msg = str(row.get("message", "")).strip()
        if sender and msg:
            documents.setdefault(sender, []).append(msg)

    aggregated = {agent: " ".join(msgs) for agent, msgs in documents.items()}
    logger.info("Aggregated chat for %d agents", len(aggregated))
    return aggregated


BERT_TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def _load_bert_model(model_name: str | None = None):
    """Load pre-trained BERT model and tokenizer for Big Five prediction.

    Returns (model, tokenizer) or (None, None) if unavailable.
    """
    if not _TRANSFORMERS_AVAILABLE:
        return None, None

    if model_name is None:
        cfg = load_config()
        model_name = cfg["personality"]["bert_model"]

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        logger.info("Loaded BERT model: %s", model_name)
        return model, tokenizer
    except Exception as exc:
        logger.warning("Failed to load BERT model '%s': %s", model_name, exc)
        return None, None


def extract_personality_bert(
    aggregated_chat: dict[str, str],
    model_name: str | None = None,
) -> pd.DataFrame:
    """Run BERT inference on aggregated chat to obtain Big Five scores.

    Parameters
    ----------
    aggregated_chat : dict[str, str]
        Agent → concatenated chat text.
    model_name : str, optional
        HuggingFace model name. Defaults to config value.

    Returns
    -------
    pd.DataFrame
        Agent index, trait columns with scores in [0, 1].
    """
    if not aggregated_chat:
        return pd.DataFrame()

    model, tokenizer = _load_bert_model(model_name)
    if model is None or tokenizer is None:
        logger.warning("BERT model unavailable — returning placeholder scores.")
        rows = []
        for agent in aggregated_chat:
            rows.append({**{"agent": agent}, **{t: 0.5 for t in BERT_TRAIT_NAMES}})
        df = pd.DataFrame(rows).set_index("agent")
        return df

    rows = []
    for agent, text in aggregated_chat.items():
        try:
            inputs = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512
            )
            outputs = model(**inputs)
            logits = outputs.logits.detach().numpy().flatten()
            scores = 1 / (1 + np.exp(-logits))  # sigmoid to [0, 1]
            row = {"agent": agent}
            for i, tname in enumerate(BERT_TRAIT_NAMES):
                if i < len(scores):
                    row[tname] = round(float(scores[i]), 4)
                else:
                    row[tname] = 0.5
            rows.append(row)
        except Exception as exc:
            logger.warning("BERT inference failed for %s: %s", agent, exc)
            rows.append({**{"agent": agent}, **{t: 0.5 for t in BERT_TRAIT_NAMES}})

    df = pd.DataFrame(rows).set_index("agent")
    logger.info("BERT personality scores extracted for %d agents", len(df))
    return df


def quality_check(predicted: pd.DataFrame, threshold: float | None = None) -> list[str]:
    """Run quality checks on BERT-predicted personality scores.

    Parameters
    ----------
    predicted : pd.DataFrame
        DataFrame with trait columns.
    threshold : float, optional
        Minimum variance threshold. Defaults to config value.

    Returns
    -------
    list[str]
        Warning messages (empty if all checks pass).
    """
    if threshold is None:
        cfg = load_config()
        threshold = cfg["personality"]["variance_threshold"]

    warnings: list[str] = []
    if predicted.empty:
        warnings.append("Predicted personality DataFrame is empty.")
        return warnings

    for trait in BERT_TRAIT_NAMES:
        if trait not in predicted.columns:
            warnings.append(f"Trait '{trait}' missing from predictions.")
            continue
        var = predicted[trait].var()
        if pd.isna(var):
            warnings.append(f"Trait '{trait}' has NaN variance.")
        elif var < threshold:
            warnings.append(f"Trait '{trait}' variance ({var:.6f}) below threshold ({threshold}).")

    for w in warnings:
        logger.warning(w)

    if not warnings:
        logger.info("Quality check passed for all %d traits.", len(BERT_TRAIT_NAMES))

    return warnings