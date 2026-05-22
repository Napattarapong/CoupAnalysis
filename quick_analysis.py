#!/usr/bin/env python3
"""Quick Retaliation & Persuasion analysis from 126 firehose game logs."""
import json
from pathlib import Path
from collections import Counter, defaultdict

DATA_DIR = Path("/Users/blank/Desktop/CoupArena/logs/run_126_openrouter_firehose")

# Retaliation keywords
RETALIATION_KW = {"remember", "regret", "pay", "revenge", "target", "destroy",
    "eliminate", "enemy", "threat", "blood", "hunt", "finish", "watch out",
    "mark my", "never forget", "you'll pay", "your loss", "got you", "too late",
    "fool", "mistake", "stupid", "wrong move", "attack", "hit back", "retaliate",
    "get back", "settle", "score", "teach", "lesson", "warning"}

# Persuasion keywords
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

def analyze():
    files = sorted(DATA_DIR.glob("game_*.json"))
    print(f"Found {len(files)} game files\n")
    
    agent_msgs = defaultdict(list)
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
            agent_msgs[sender].append(msg.get("message", ""))
            
            # Check for retaliation keywords
            for kw in RETALIATION_KW:
                if kw in text:
                    agent_retal[sender] += 1
                    break
            
            # Check for persuasion keywords
            for kw in PERSUASION_KW:
                if kw in text:
                    agent_pers[sender] += 1
                    break
            
            # Check for threat keywords
            for kw in THREAT_KW:
                if kw in text:
                    agent_threat[sender] += 1
                    break
                    
            # Check for bluff keywords
            for kw in BLUFF_KW:
                if kw in text:
                    agent_bluff[sender] += 1
                    break
                    
            # Check for alliance keywords
            for kw in ALLIANCE_KW:
                if kw in text:
                    agent_alliance[sender] += 1
                    break
    
    print("=" * 70)
    print("🔥 RETALIATION ANALYSIS (126 Games)")
    print("=" * 70)
    print(f"{'Rank':<5} {'Agent':<10} {'Rate':<10} {'Count':<8} {'Total':<8} {'Bar':<30}")
    print("-" * 70)
    sorted_retal = sorted(agent_total.keys(), key=lambda a: agent_retal[a]/agent_total[a] if agent_total[a] else 0, reverse=True)
    for i, agent in enumerate(sorted_retal, 1):
        rate = agent_retal[agent] / agent_total[agent]
        bars = "█" * int(rate * 100)
        print(f"{i:<5} {agent:<10} {rate:<10.2%} {agent_retal[agent]:<8} {agent_total[agent]:<8} {bars}")
    
    print()
    print("=" * 70)
    print("🔥 PERSUASION ANALYSIS (126 Games)")
    print("=" * 70)
    print(f"{'Rank':<5} {'Agent':<10} {'Rate':<10} {'Count':<8} {'Total':<8} {'Bar':<30}")
    print("-" * 70)
    sorted_pers = sorted(agent_total.keys(), key=lambda a: agent_pers[a]/agent_total[a] if agent_total[a] else 0, reverse=True)
    for i, agent in enumerate(sorted_pers, 1):
        rate = agent_pers[agent] / agent_total[agent]
        bars = "█" * int(rate * 100)
        print(f"{i:<5} {agent:<10} {rate:<10.2%} {agent_pers[agent]:<8} {agent_total[agent]:<8} {bars}")
    
    print()
    print("=" * 70)
    print("📊 FULL CROSS-TABLE: All Intent Categories")
    print("=" * 70)
    print(f"{'Agent':<10} {'Total':<8} {'Retal%':<10} {'Pers%':<10} {'Threat%':<10} {'Bluff%':<10} {'Alliance%':<10}")
    print("-" * 70)
    for agent in sorted(agent_total.keys()):
        t = agent_total[agent]
        print(f"{agent:<10} {t:<8} {agent_retal[agent]/t:<10.2%} {agent_pers[agent]/t:<10.2%} {agent_threat[agent]/t:<10.2%} {agent_bluff[agent]/t:<10.2%} {agent_alliance[agent]/t:<10.2%}")
    
    # Stats summary
    print()
    print("=" * 70)
    print("📈 KEY INSIGHTS")
    print("=" * 70)
    top_r = max(agent_total.keys(), key=lambda a: agent_retal[a]/agent_total[a] if agent_total[a] else 0)
    bot_r = min(agent_total.keys(), key=lambda a: agent_retal[a]/agent_total[a] if agent_total[a] else 0)
    top_p = max(agent_total.keys(), key=lambda a: agent_pers[a]/agent_total[a] if agent_total[a] else 0)
    bot_p = min(agent_total.keys(), key=lambda a: agent_pers[a]/agent_total[a] if agent_total[a] else 0)
    print(f"🔴 Most Retaliatory:   {top_r} ({agent_retal[top_r]/agent_total[top_r]:.1%})")
    print(f"🟢 Least Retaliatory: {bot_r} ({agent_retal[bot_r]/agent_total[bot_r]:.1%})")
    print(f"💬 Most Persuasive:   {top_p} ({agent_pers[top_p]/agent_total[top_p]:.1%})")
    print(f"🤐 Least Persuasive:  {bot_p} ({agent_pers[bot_p]/agent_total[bot_p]:.1%})")
    
    retal_range = agent_retal[top_r]/agent_total[top_r] - agent_retal[bot_r]/agent_total[bot_r]
    pers_range = agent_pers[top_p]/agent_total[top_p] - agent_pers[bot_p]/agent_total[bot_p]
    print(f"\n📊 Retaliation spread:  {retal_range:.1%} between most/least")
    print(f"📊 Persuasion spread:   {pers_range:.1%} between most/least")
    
    total_msgs = sum(agent_total.values())
    print(f"\n📝 Total messages analyzed: {total_msgs}")
    print(f"👥 Total agents: {len(agent_total)}")

if __name__ == "__main__":
    analyze()