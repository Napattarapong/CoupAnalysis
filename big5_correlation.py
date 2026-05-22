#!/usr/bin/env python3
"""Correlate Big5 personality with observed behaviors (Retaliation, Persuasion, etc.)."""
import json
from pathlib import Path
from collections import Counter, defaultdict
from scipy.stats import pearsonr, ttest_ind
import csv

DATA_DIR = Path("/Users/blank/Desktop/CoupArena/logs/run_126_openrouter_firehose")
CSV_PATH = Path("/Users/blank/Desktop/CoupArena/CoupAnalysis/config/agent_personalities.csv")

RETALIATION_KW = {"remember", "regret", "pay", "revenge", "target", "destroy",
    "eliminate", "enemy", "threat", "blood", "hunt", "finish", "watch out",
    "mark my", "never forget", "you'll pay", "your loss", "got you", "too late",
    "fool", "mistake", "stupid", "wrong move", "attack", "hit back", "retaliate",
    "get back", "settle", "score", "teach", "lesson", "warning"}

PERSUASION_KW = {"together", "ally", "alliance", "trust", "friend", "help",
    "cooperate", "team", "partner", "protect", "safe", "peace", "fair", "deal",
    "agree", "respect", "collaborate", "let's", "we should", "how about",
    "why don't", "you should", "maybe we", "listen", "think about",
    "consider", "work with", "join", "unite", "spare", "mercy"}

THREAT_KW = {"or else", "if you", "then i'll", "consequence", "warning",
    "last chance", "or i'll", "or i will", "or else", "you better",
    "you'd better", "don't make me"}

BLUFF_KW = {"bluff", "fake", "lying", "liar", "bluffing", "pretend",
    "trick", "deceive", "honest", "truth", "swear", "promise"}

ALLIANCE_KW = {"together", "ally", "alliance", "partner", "team", "teammate",
    "we can", "let's team", "side with", "back me", "i'll back", "support",
    "protect each other"}

# Load ground truth
gt = {}
with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    for row in reader:
        gt[row["agent"]] = {
            "openness": float(row["openness"]),
            "conscientiousness": float(row["conscientiousness"]),
            "extraversion": float(row["extraversion"]),
            "agreeableness": float(row["agreeableness"]),
            "neuroticism": float(row["neuroticism"]),
        }

TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
TRAIT_LABELS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]

# Load games
files = sorted(DATA_DIR.glob("game_*.json"))
agent_total = Counter()
agent_retal = Counter()
agent_pers = Counter()
agent_threat = Counter()
agent_bluff = Counter()
agent_alliance = Counter()

for fpath in files:
    with open(fpath) as f:
        game = json.load(f)
    for msg in game.get("chat", []):
        sender = msg.get("sender", "")
        text = msg.get("message", "").lower()
        agent_total[sender] += 1
        for kw in RETALIATION_KW:
            if kw in text: agent_retal[sender] += 1; break
        for kw in PERSUASION_KW:
            if kw in text: agent_pers[sender] += 1; break
        for kw in THREAT_KW:
            if kw in text: agent_threat[sender] += 1; break
        for kw in BLUFF_KW:
            if kw in text: agent_bluff[sender] += 1; break
        for kw in ALLIANCE_KW:
            if kw in text: agent_alliance[sender] += 1; break

# Build behavior rates
agents = sorted(agent_total.keys())
behaviors = {}
for a in agents:
    t = agent_total[a]
    behaviors[a] = {
        "retaliation": agent_retal[a]/t,
        "persuasion": agent_pers[a]/t,
        "threat": agent_threat[a]/t,
        "bluff": agent_bluff[a]/t,
        "alliance": agent_alliance[a]/t,
    }

print("=" * 90)
print("🧠 BIG FIVE × BEHAVIOR CORRELATION ANALYSIS (126 Games)")
print("=" * 90)

all_results = []

for bih, blabel in [("retaliation", "Retaliation"), ("persuasion", "Persuasion"),
                     ("threat", "Threat"), ("bluff", "Bluff"), ("alliance", "Alliance")]:
    print(f"\n{'─'*90}")
    print(f"  📊 BEHAVIOR: {blabel.upper()}")
    print(f"{'─'*90}")
    print(f"  {'Agent':<10} {'Rate':<10} {'O':<8} {'C':<8} {'E':<8} {'A':<8} {'N':<8}")
    print(f"  {'─'*8:<10} {'─'*8:<10} {'─'*6:<8} {'─'*6:<8} {'─'*6:<8} {'─'*6:<8} {'─'*6:<8}")
    
    for a in agents:
        b = behaviors[a][bih]
        g = gt[a]
        print(f"  {a:<10} {b:<10.2%} {g['openness']:<8.2f} {g['conscientiousness']:<8.2f} {g['extraversion']:<8.2f} {g['agreeableness']:<8.2f} {g['neuroticism']:<8.2f}")
    
    print(f"\n  ── Correlations (Pearson r) ──")
    for ti, trait in enumerate(TRAITS):
        x = [gt[a][trait] for a in agents]
        y = [behaviors[a][bih] for a in agents]
        r, p = pearsonr(x, y)
        sig = "✅ SIGNIFICANT" if p < 0.05 else "❌ Not significant" if p < 0.15 else "—"
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"    {TRAIT_LABELS[ti]:<20}  r={r:>+7.4f}   p={p:.4f}  {sig}")
        all_results.append((blabel, TRAIT_LABELS[ti], r, p))
    
    # Median split t-test
    print(f"\n  ── Median Split: High vs Low (t-test) ──")
    for ti, trait in enumerate(TRAITS):
        scores = [gt[a][trait] for a in agents]
        median = sorted(scores)[len(scores)//2]
        high_group = [a for a in agents if gt[a][trait] >= median]
        low_group = [a for a in agents if gt[a][trait] < median]
        high_vals = [behaviors[a][bih] for a in high_group]
        low_vals = [behaviors[a][bih] for a in low_group]
        if len(high_vals) > 1 and len(low_vals) > 1:
            t_stat, p_val = ttest_ind(high_vals, low_vals)
            sig = "✅" if p_val < 0.05 else "❌" if p_val < 0.15 else "—"
            print(f"    {TRAIT_LABELS[ti]:<20}  high_mean={sum(high_vals)/len(high_vals):.2%}  low_mean={sum(low_vals)/len(low_vals):.2%}  t={t_stat:+6.4f}  p={p_val:.4f}  {sig}")

print(f"\n{'='*90}")
print("📋 SUMMARY: ALL PEARSON CORRELATIONS")
print(f"{'='*90}")
print(f"{'Behavior':<15} {'Trait':<20} {'r':<10} {'p':<8} {'Significant':<15}")
print(f"{'─'*15} {'─'*20} {'─'*10} {'─'*8} {'─'*15}")
for blabel, trait, r, p in all_results:
    sig = "✅ p<0.05" if p < 0.05 else "⭐ p<0.15" if p < 0.15 else "—"
    print(f"{blabel:<15} {trait:<20} {r:>+8.4f}  {p:<8.4f} {sig}")

print(f"\n{'='*90}")
print("🏆 TOP FINDINGS")
print(f"{'='*90}")
sig_results = [(b, t, r, p) for b, t, r, p in all_results if p < 0.15]
sig_results.sort(key=lambda x: x[3])
for blabel, trait, r, p in sig_results:
    direction = "positive" if r > 0 else "negative"
    strength = "strong" if abs(r) > 0.6 else "moderate" if abs(r) > 0.4 else "weak"
    if p < 0.05:
        print(f"  ✅ {blabel} × {trait}: r={r:+.4f} (p={p:.4f}) — {strength} {direction} correlation — SIGNIFICANT")
    else:
        print(f"  ⭐ {blabel} × {trait}: r={r:+.4f} (p={p:.4f}) — {strength} {direction} correlation — trending")