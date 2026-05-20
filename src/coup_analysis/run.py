#!/usr/bin/env python3
"""Coup Analysis Pipeline — CLI entry point.

Usage
-----
    python src/coup_analysis/run.py --all          # Run the full pipeline
    python src/coup_analysis/run.py --rq1           # Gameplay analysis only
    python src/coup_analysis/run.py --rq2           # Personality analysis only
    python src/coup_analysis/run.py --rq3           # Social dynamics only
    python src/coup_analysis/run.py --data-only     # Build datasets, stop before analysis
    python src/coup_analysis/run.py --no-export     # Skip Parquet/CSV export
    python src/coup_analysis/run.py --gpt           # Also run GPT personality judge (requires API key)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from coup_analysis.data_ingestion.build_dataset import (
    build_chat_dataframe,
    build_full_dataset,
    build_interaction_dataframe,
    build_turn_dataframe,
    load_all_games,
)
from coup_analysis.rq1_gameplay.descriptive import compute_descriptive_stats
from coup_analysis.rq1_gameplay.regression import (
    bootstrap_bluff_coefficients,
    extract_model_fit,
    fit_agreement_interaction_model,
    fit_bluff_model,
    fit_challenge_model,
)
from coup_analysis.rq2_personality.bert_extractor import (
    aggregate_chat_per_agent,
    extract_personality_bert,
    quality_check,
)
from coup_analysis.rq2_personality.correlation import (
    TRAIT_NAMES,
    compute_cross_correlation_matrix,
    compute_per_trait_correlation,
)
from coup_analysis.rq2_personality.ground_truth import load_ground_truth
from coup_analysis.rq2_personality.behavioral_proxy import (
    extract_features as bp_extract_features,
    aggregate_features as bp_aggregate_features,
    correlate_with_ground_truth as bp_correlate,
    best_proxy_scores,
)
from coup_analysis.rq2_personality.triangulation import (
    compute_method_accuracy,
    export_method_tables,
    plot_correlation_heatmap,
    plot_method_comparison,
    rank_methods,
)
from coup_analysis.rq3_social.analysis import (
    build_retaliation_probability_matrix,
    compare_agreeableness_retaliation,
    compare_extraversion_persuasion,
    compute_lag1_retaliation_probability,
)
from coup_analysis.rq3_social.llm_judge import classify_messages
from coup_analysis.rq3_social.network import build_all_subgraphs, compute_node_metrics
from coup_analysis.utils.helpers import load_config, setup_logging
from coup_analysis.visualization.plots import (
    plot_action_distribution,
    plot_bluff_rate,
    plot_interaction_network,
    plot_personality_correlation,
    plot_retaliation_matrix,
    plot_roc_curves,
)
from coup_analysis.visualization.report import generate_report
from coup_analysis.visualization.tables import (
    export_correlation_table,
    export_descriptive_stats,
    export_regression_results,
)

logger = setup_logging(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Coup Analysis Pipeline — analyze LLM agent behavior in Coup games."
    )
    parser.add_argument("--all", action="store_true", help="Run the full pipeline (RQ1 + RQ2 + RQ3)")
    parser.add_argument("--rq1", action="store_true", help="Run RQ1: Gameplay behavior analysis")
    parser.add_argument("--rq2", action="store_true", help="Run RQ2: Personality manifestation analysis")
    parser.add_argument("--rq3", action="store_true", help="Run RQ3: Social dynamics analysis")
    parser.add_argument("--data-only", action="store_true", help="Build datasets only, skip analysis")
    parser.add_argument("--no-export", action="store_true", help="Skip Parquet/CSV export")
    parser.add_argument("--data-dir", type=str, default=None, help="Override data directory")
    parser.add_argument("--gpt", action="store_true", help="Run GPT personality judge (requires OPENAI_API_KEY)")
    return parser.parse_args(argv)


def run_rq1(turns: pd.DataFrame) -> dict:
    """Execute RQ1: descriptive stats + logistic regression."""
    logger.info("=" * 60)
    logger.info("RQ1: Gameplay Behavior Analysis")
    logger.info("=" * 60)

    results: dict = {}

    # Descriptive
    descriptive = compute_descriptive_stats(turns)
    results["descriptive"] = descriptive
    export_descriptive_stats(descriptive)

    # Bluff plot
    if not descriptive.empty:
        plot_bluff_rate(descriptive)
        plot_action_distribution(descriptive)

    # Regressions
    bluff_summary = fit_bluff_model(turns)
    results["bluff_summary"] = bluff_summary
    logger.info("Bluff model:\n%s", bluff_summary)

    challenge_summary = fit_challenge_model(turns)
    results["challenge_summary"] = challenge_summary
    logger.info("Challenge model:\n%s", challenge_summary)

    agreement_summary = fit_agreement_interaction_model(turns)
    results["agreement_summary"] = agreement_summary

    # Bootstrap
    bootstrap_df = bootstrap_bluff_coefficients(turns)
    results["bootstrap"] = bootstrap_df
    if not bootstrap_df.empty:
        logger.info("Bootstrap CIs:\n%s", bootstrap_df.to_string())

    export_regression_results([
        ("Bluff Model", str(bluff_summary)),
        ("Challenge Model", str(challenge_summary)),
        ("Agreement Interaction Model", str(agreement_summary)),
    ])

    return results


def run_rq2(turns: pd.DataFrame, chat: pd.DataFrame, run_gpt: bool = False) -> dict:
    """Execute RQ2: personality extraction, behavioral proxy, and optional GPT judge."""
    logger.info("=" * 60)
    logger.info("RQ2: Personality Manifestation Analysis")
    logger.info("=" * 60)

    results: dict = {}

    # Ground truth
    ground_truth = load_ground_truth()
    results["ground_truth"] = ground_truth
    if ground_truth.empty:
        logger.warning("No ground-truth personality data — RQ2 analysis will be limited.")
        return results

    # Aggregate chat
    aggregated = aggregate_chat_per_agent(chat)
    results["aggregated_chat"] = aggregated

    # ------------------------------------------------------------------
    # Method 1: BERT
    # ------------------------------------------------------------------
    logger.info("--- Method 1: BERT ---")
    predicted = extract_personality_bert(aggregated)
    results["predicted"] = predicted
    if not predicted.empty:
        warnings = quality_check(predicted)
        results["quality_warnings"] = warnings

    # ------------------------------------------------------------------
    # Method 2: Behavioral Proxy
    # ------------------------------------------------------------------
    logger.info("--- Method 2: Behavioral Proxy ---")
    feat = bp_extract_features(chat)
    agg_feat = bp_aggregate_features(feat)
    bp_corr = bp_correlate(agg_feat, ground_truth)
    proxy = best_proxy_scores(bp_corr, agg_feat)
    results["behavioral_proxy"] = proxy
    results["behavioral_correlations"] = bp_corr

    # ------------------------------------------------------------------
    # Method 3: GPT Judge (optional, needs API key)
    # ------------------------------------------------------------------
    method_scores: dict[str, pd.DataFrame] = {
        "BERT": predicted[TRAIT_NAMES],
        "Behavioral Proxy": proxy[TRAIT_NAMES] if not proxy.empty else pd.DataFrame(),
    }

    if run_gpt:
        logger.info("--- Method 3: GPT Judge ---")
        try:
            from coup_analysis.rq2_personality.gpt_judge import (
                score_direct,
                score_pairwise,
                score_multiturn,
            )
            gpt_direct = score_direct(aggregated)
            results["gpt_direct"] = gpt_direct
            if not gpt_direct.empty:
                method_scores["GPT Direct"] = gpt_direct[TRAIT_NAMES]

            gpt_pairwise = score_pairwise(aggregated)
            results["gpt_pairwise"] = gpt_pairwise
            if not gpt_pairwise.empty:
                method_scores["GPT Pairwise (BT)"] = gpt_pairwise[TRAIT_NAMES]

            gpt_multiturn = score_multiturn(aggregated)
            results["gpt_multiturn"] = gpt_multiturn
            if not gpt_multiturn.empty:
                method_scores["GPT Multi-Turn"] = gpt_multiturn[TRAIT_NAMES]
        except Exception as exc:
            logger.warning("GPT judge failed: %s", exc)

    # ------------------------------------------------------------------
    # Correlation: BERT vs Ground Truth
    # ------------------------------------------------------------------
    if not ground_truth.empty and not predicted.empty:
        correlation = compute_per_trait_correlation(predicted, ground_truth)
        results["correlation"] = correlation
        export_correlation_table(correlation)
        cross_matrix = compute_cross_correlation_matrix(predicted, ground_truth)
        results["cross_matrix"] = cross_matrix
        plot_personality_correlation(cross_matrix)

    # ------------------------------------------------------------------
    # Triangulation: compare all methods
    # ------------------------------------------------------------------
    acc = compute_method_accuracy(ground_truth, method_scores)
    results["method_accuracy"] = acc
    rank = rank_methods(acc)
    results["method_ranking"] = rank
    plot_method_comparison(acc)
    plot_correlation_heatmap(acc)
    export_method_tables(acc, rank)

    return results


def run_rq3(turns: pd.DataFrame, interactions: pd.DataFrame, chat: pd.DataFrame) -> dict:
    """Execute RQ3: LLM judge, network analysis, metagame patterns."""
    logger.info("=" * 60)
    logger.info("RQ3: Social Dynamics Analysis")
    logger.info("=" * 60)

    results: dict = {}

    # LLM judge
    labeled_chat = classify_messages(chat)
    results["labeled_chat"] = labeled_chat

    # Network analysis
    subgraphs = build_all_subgraphs(interactions)
    results["subgraphs"] = subgraphs

    for itype, G in subgraphs.items():
        if G.number_of_nodes() > 0:
            metrics = compute_node_metrics(G)
            results[f"metrics_{itype}"] = metrics
            plot_interaction_network(G, title=f"Interaction Network — {itype}")

    # Retaliation matrices
    retardation = compute_lag1_retaliation_probability(interactions)
    results["retaliation_matrix"] = retardation
    plot_retaliation_matrix(retardation)

    # Group comparisons
    if not chat.empty:
        # Need personality scores — load ground truth
        ground_truth = load_ground_truth()
        if not ground_truth.empty:
            extrav_comp = compare_extraversion_persuasion(labeled_chat, ground_truth)
            results["extraversion_comparison"] = extrav_comp

            agree_comp = compare_agreeableness_retaliation(labeled_chat, ground_truth)
            results["agreeableness_comparison"] = agree_comp

    return results


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # If no flags, default to --all
    if not (args.all or args.rq1 or args.rq2 or args.rq3 or args.data_only):
        args.all = True

    logger.info("Coup Analysis Pipeline starting…")
    logger.info("Flags: all=%s, rq1=%s, rq2=%s, rq3=%s, data_only=%s, gpt=%s",
                args.all, args.rq1, args.rq2, args.rq3, args.data_only, args.gpt)

    # --- Data ingestion ---
    if args.all or args.rq1 or args.rq2 or args.rq3 or args.data_only:
        logger.info("Phase 1: Data Ingestion")
        games = load_all_games(args.data_dir)
        if not games:
            logger.error("No games loaded. Aborting.")
            return 1

        turns = build_turn_dataframe(games)
        interactions = build_interaction_dataframe(games)
        chat = build_chat_dataframe(games)

        if not args.no_export:
            from coup_analysis.data_ingestion.build_dataset import export_dataframes
            export_dataframes(turns, interactions, chat)
    else:
        turns = pd.DataFrame()
        interactions = pd.DataFrame()
        chat = pd.DataFrame()

    if args.data_only:
        logger.info("Data-only mode complete.")
        return 0

    group_comparisons: list[dict] = []

    # --- RQ1 ---
    if args.all or args.rq1:
        rq1_results = run_rq1(turns)

    # --- RQ2 ---
    if args.all or args.rq2:
        rq2_results = run_rq2(turns, chat, run_gpt=(args.gpt or args.all))

    # --- RQ3 ---
    if args.all or args.rq3:
        rq3_results = run_rq3(turns, interactions, chat)
        for key in ("extraversion_comparison", "agreeableness_comparison"):
            if key in rq3_results and rq3_results[key]:
                group_comparisons.append(rq3_results[key])

    # --- Report ---
    if args.all or any([args.rq1, args.rq2, args.rq3]):
        generate_report(
            descriptive=rq1_results.get("descriptive") if args.all or args.rq1 else None,
            bluff_model_summary=str(rq1_results.get("bluff_summary", "")) if args.all or args.rq1 else None,
            challenge_model_summary=str(rq1_results.get("challenge_summary", "")) if args.all or args.rq1 else None,
            correlation_table=rq2_results.get("correlation") if args.all or args.rq2 else None,
            method_accuracy=rq2_results.get("method_accuracy") if args.all or args.rq2 else None,
            group_comparisons=group_comparisons,
            retaliation_matrix=rq3_results.get("retaliation_matrix") if args.all or args.rq3 else None,
        )

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())