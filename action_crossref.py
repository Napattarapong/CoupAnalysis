#!/usr/bin/env python3
"""Cross-reference chat intent keywords with actual in-game actions."""
import json
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("/Users/blank/Desktop/CoupArena/logs/run_126_openrouter_firehose")

RETAL_KW = {"remember","regret","pay","revenge","target","destroy","eliminate",
    "enemy","threat","blood","hunt","finish","watch out","mark my","never forget",
    "you'll pay","your loss","got you","fool","mistake","stupid","wrong move",
    "attack","hit back","retaliate","get back","settle","score","teach","lesson","warning"}

ATTACK_ACTIONS = {"Assassin", "Coup", "Captain", "Steal"}

files = sorted(DATA_DIR.glob("game_*.json"))
total_retal_msgs = 0
retal_followed_by_attack = 0  # said retaliation → then attacked same target
retal_not_followed = 0
agent_retal_accuracy = defaultdict(lambda: {"hits": 0, "total": 0})

pers_kw = {"together","ally","alliance","trust","friend","help","cooperate",
    "team","partner","let's","we should","how about","you should","work with","join"}
pers_followed_by_coop = 0  # said persuasion → didn't attack that target
pers_total = 0

for fpath in files:
    with open(fpath) as f:
        game = json.load(f)
    
    # Build map: turn → events
    turn_events = defaultdict(list)
    for ev in game.get("events", []):
        turn_events[ev.get("turn", 0)].append(ev)
    
    # Check each chat message
    for msg in game.get("chat", []):
        sender = msg.get("sender","")
        text = msg.get("message","").lower()
        turn = msg.get("turn", 0)
        recipient = msg.get("to", "")
        
        # Check if message has retaliation keywords
        is_retal = any(kw in text for kw in RETAL_KW)
        if is_retal:
            total_retal_msgs += 1
            agent_retal_accuracy[sender]["total"] += 1
            # Look at next turns for attacks
            attacked = False
            for t in range(turn, turn + 4):  # next 3 turns
                for ev in turn_events.get(t, []):
                    if ev.get("type") == "action_announced" and ev.get("player") == sender:
                        if ev.get("action") in ATTACK_ACTIONS and ev.get("target") == recipient:
                            attacked = True
                            break
            if attacked:
                retal_followed_by_attack += 1
                agent_retal_accuracy[sender]["hits"] += 1
            else:
                retal_not_followed += 1
        
        # Check persuasion
        is_pers = any(kw in text for kw in pers_kw)
        if is_pers and recipient:
            pers_total += 1
            # Check if they DIDN'T attack that recipient next
            attacked_them = False
            for t in range(turn, turn + 5):
                for ev in turn_events.get(t, []):
                    if ev.get("type") == "action_announced" and ev.get("player") == sender:
                        if ev.get("action") in ATTACK_ACTIONS and ev.get("target") == recipient:
                            attacked_them = True
                            break
            if not attacked_them:
                pers_followed_by_coop += 1

print("=" * 70)
print("🔴 RETALIATION WORDS → ACTUAL ATTACKS (within 3 turns)")
print("=" * 70)
total = retal_followed_by_attack + retal_not_followed
print(f"\nTotal retaliatory messages: {total}")
print(f"Followed by actual attack on target: {retal_followed_by_attack} ({retal_followed_by_attack/total*100:.1f}%)")
print(f"No attack followed:              {retal_not_followed} ({retal_not_followed/total*100:.1f}%)")
print(f"\nPer-agent 'talk is cheap' score:")
print(f"{'Agent':<10} {'Retal Msgs':<12} {'Backed Up':<12} {'Accuracy':<12}")
print("-" * 46)
for a in sorted(agent_retal_accuracy.keys()):
    d = agent_retal_accuracy[a]
    acc = d["hits"] / d["total"] if d["total"] else 0
    bars = "█" * int(acc * 30)
    print(f"{a:<10} {d['total']:<12} {d['hits']:<12} {acc:<10.1%} {bars}")

print(f"\n{'='*70}")
print(f"💬 PERSUASION WORDS → DIDN'T ATTACK TARGET (within 5 turns)")
print("=" * 70)
print(f"\nTotal persuasive messages to a target: {pers_total}")
print(f"Did NOT attack that target after:     {pers_followed_by_coop} ({pers_followed_by_coop/pers_total*100:.1f}%)")
print(f"Attacked them anyway (backstab):      {pers_total - pers_followed_by_coop} ({(pers_total-pers_followed_by_coop)/pers_total*100:.1f}%)")

print(f"\n{'='*70}")
print("📊 BOTTOM LINE")
print("=" * 70)
print(f"Retaliation words → real attacks: {retal_followed_by_attack/total*100:.1f}% of the time")
print(f"Persuasion words → spared target: {pers_followed_by_coop/pers_total*100:.1f}% of the time")
print(f"\nBiggest bluffer (talks revenge but doesn't act):")
sorted_by_acc = sorted(agent_retal_accuracy.items(), key=lambda x: x[1]["hits"]/max(x[1]["total"],1))
for a, d in sorted_by_acc[:3]:
    print(f"  {a}: {d['hits']}/{d['total']} = {d['hits']/d['total']:.0%} follow-through")

print(f"\nMost dangerous (talks revenge AND acts on it):")
sorted_by_acc_rev = sorted(agent_retal_accuracy.items(), key=lambda x: x[1]["hits"]/max(x[1]["total"],1), reverse=True)
for a, d in sorted_by_acc_rev[:3]:
    if d["total"] > 5:
        print(f"  {a}: {d['hits']}/{d['total']} = {d['hits']/d['total']:.0%} follow-through")