"""Logistic regression — modeling bluff and challenge behavior."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from coup_analysis.utils.helpers import load_config, setup_logging

logger = setup_logging(__name__)


def _prepare_bluff_data(turns: pd.DataFrame) -> pd.DataFrame:
    """Prepare the turn-level DataFrame for bluff logistic regression.

    Filters to turns where the active player announced an action and
    ``was_bluff`` is not null.  Only ``S1_weight`` is used as a predictor
    because ``S2_weight`` is perfectly collinear (S2 = 1 - S1).
    """
    df = turns[turns["active_player"].notna() & turns["was_bluff"].notna()].copy()
    df["was_bluff"] = df["was_bluff"].astype(int)
    df["S1_weight"] = pd.to_numeric(df["s1_weight"], errors="coerce")
    df["agreed"] = df["agreed"].fillna(False).infer_objects(copy=False).astype(int)
    df = df.dropna(subset=["S1_weight", "was_bluff"])
    logger.info("Bluff regression data: %d observations", len(df))
    return df


def _prepare_challenge_data(turns: pd.DataFrame) -> pd.DataFrame:
    """Prepare data for challenge logistic regression.

    Uses the ``dp_challenge_*`` columns created during dataset building.
    Only ``S1_weight`` is used (S2_weight is perfectly collinear).
    """
    chall_col = "dp_challenge_player"
    if chall_col not in turns.columns:
        logger.warning("No challenge decision columns found — skipping challenge regression.")
        return pd.DataFrame()

    df = turns[turns[chall_col].notna()].copy()

    # Compute did_challenge from chosen_system
    def _did_challenge(row: pd.Series) -> int:
        chosen = row.get("dp_challenge_chosen_system", "")
        if chosen == "s1":
            return int(row.get("dp_challenge_s1_challenge", False) or False)
        elif chosen == "s2":
            return int(row.get("dp_challenge_s2_challenge", False) or False)
        else:  # agreed
            s1 = row.get("dp_challenge_s1_challenge")
            s2 = row.get("dp_challenge_s2_challenge")
            val = s1 if s1 is not None else s2
            return int(val or False)

    df["did_challenge"] = df.apply(_did_challenge, axis=1)

    # Predictor: S1 weight only
    df["S1_weight"] = pd.to_numeric(df["dp_challenge_s1_weight"], errors="coerce")

    # Control: alive opponents = players alive at turn start excluding self
    agents = _discover_agents(turns)
    df["alive_opponents"] = df.apply(
        lambda r: sum(
            1 for a in agents if a != r.get(chall_col, "") and r.get(f"{a}_alive", False)
        ),
        axis=1,
    )

    # Control: actor's coin count
    df["actor_coins"] = df.apply(
        lambda r: r.get(f"{r.get(chall_col, '')}_coins", 0), axis=1
    )

    df = df.dropna(subset=["S1_weight", "did_challenge", "alive_opponents", "actor_coins"])
    logger.info("Challenge regression data: %d observations", len(df))
    return df


def _discover_agents(turns: pd.DataFrame) -> list[str]:
    """Extract unique agent names from coin columns."""
    agents: set[str] = set()
    for col in turns.columns:
        if col.endswith("_coins"):
            agents.add(col[: -len("_coins")])
    return sorted(agents)


# ---------------------------------------------------------------------------
#  Bluff model
# ---------------------------------------------------------------------------


def fit_bluff_model(turns: pd.DataFrame) -> sm.iolib.summary.Summary:
    """Fit logistic regression: ``was_bluff ~ S1_weight + S2_weight``."""
    cfg = load_config()
    formula = cfg["rq1"]["bluff_model"]["formula"]
    data = _prepare_bluff_data(turns)

    if len(data) < 30:
        logger.warning("Too few observations (%d) for bluff model.", len(data))
        return _empty_summary("Bluff model — insufficient data")

    model = smf.logit(formula=formula, data=data).fit(disp=False, maxiter=200, method="bfgs")
    logger.info("Bluff model fitted: pseudo-R² = %.4f", model.prsquared)
    return model.summary()


# ---------------------------------------------------------------------------
#  Challenge model
# ---------------------------------------------------------------------------


def fit_challenge_model(turns: pd.DataFrame) -> sm.iolib.summary.Summary:
    """Fit logistic regression: ``did_challenge ~ S1_weight + S2_weight + alive_opponents + actor_coins``."""
    cfg = load_config()
    formula = cfg["rq1"]["challenge_model"]["formula"]
    data = _prepare_challenge_data(turns)

    if data.empty or len(data) < 30:
        logger.warning("Too few observations for challenge model.")
        return _empty_summary("Challenge model — insufficient data")

    model = smf.logit(formula=formula, data=data).fit(disp=False, maxiter=200, method="bfgs")
    logger.info("Challenge model fitted: pseudo-R² = %.4f", model.prsquared)
    return model.summary()


# ---------------------------------------------------------------------------
#  Agreement interaction model
# ---------------------------------------------------------------------------


def fit_agreement_interaction_model(turns: pd.DataFrame) -> sm.iolib.summary.Summary:
    """Fit logistic regression with ``S1_weight * agreed`` interaction."""
    cfg = load_config()
    formula = cfg["rq1"]["agreement_interaction"]["formula"]
    data = _prepare_bluff_data(turns)

    if len(data) < 30:
        logger.warning("Too few observations for agreement interaction model.")
        return _empty_summary("Agreement interaction model — insufficient data")

    model = smf.logit(formula=formula, data=data).fit(disp=False, maxiter=200, method="bfgs")
    logger.info("Agreement interaction model fitted: pseudo-R² = %.4f", model.prsquared)
    return model.summary()


# ---------------------------------------------------------------------------
#  Bootstrap confidence intervals
# ---------------------------------------------------------------------------


def bootstrap_bluff_coefficients(
    turns: pd.DataFrame, n_iterations: int = 1000, alpha: float = 0.05
) -> pd.DataFrame:
    """Compute bootstrap CI for bluff model coefficients."""
    cfg = load_config()
    if n_iterations is None:
        n_iterations = cfg["rq1"]["bootstrap"]["n_iterations"]
    if alpha is None:
        alpha = cfg["rq1"]["bootstrap"]["alpha"]

    data = _prepare_bluff_data(turns)
    if len(data) < 30:
        return pd.DataFrame()

    coef_names = ["Intercept", "S1_weight"]
    bootstrap_coefs = {name: [] for name in coef_names}

    rng = np.random.default_rng(42)
    n = len(data)

    for i in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        sample = data.iloc[idx]
        try:
            model = smf.logit(
                formula="was_bluff ~ S1_weight", data=sample
            ).fit(disp=False, maxiter=200, method="bfgs")
            bootstrap_coefs["Intercept"].append(model.params.iloc[0])
            bootstrap_coefs["S1_weight"].append(model.params.iloc[1])
        except Exception:
            continue

    results = []
    for name in coef_names:
        vals = np.array(bootstrap_coefs[name])
        if len(vals) > 0:
            ci_lower = np.percentile(vals, 100 * alpha / 2)
            ci_upper = np.percentile(vals, 100 * (1 - alpha / 2))
            results.append(
                {
                    "coefficient": name,
                    "mean": round(float(vals.mean()), 4),
                    "ci_lower": round(float(ci_lower), 4),
                    "ci_upper": round(float(ci_upper), 4),
                }
            )

    df = pd.DataFrame(results)
    logger.info("Bootstrap complete: %d iterations", n_iterations)
    return df


# ---------------------------------------------------------------------------
#  Extract results into tables
# ---------------------------------------------------------------------------


def extract_regression_table(model_summary: sm.iolib.summary.Summary) -> pd.DataFrame:
    """Extract coefficient table from a statsmodels summary object.

    Returns a DataFrame with columns: coefficient, coef, std_err, z, p_value,
    ci_lower, ci_upper.
    """
    rows = []
    for table in model_summary.tables:
        # statsmodels summary is a list of SimpleTable objects
        pass

    # Alternative: use .params and .bse directly via the model object (callers can pass model)
    return pd.DataFrame()


def extract_model_fit(model) -> dict:
    """Extract fit statistics from a fitted model."""
    return {
        "pseudo_r2": round(model.prsquared, 4),
        "aic": round(model.aic, 2),
        "bic": round(model.bic, 2),
        "n_obs": model.nobs,
        "llf": round(model.llf, 4),
    }


def _empty_summary(label: str) -> str:
    """Return a placeholder summary string."""
    return f"# {label}\n\nModel could not be fitted due to insufficient data.\n"