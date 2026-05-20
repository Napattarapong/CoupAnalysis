"""Run all remaining LLM judge calls on new data, then full analysis."""
import json, glob, os, sys

CACHE_PATH = "results/cache/llm_judge_cache.json"
os.makedirs("results/cache", exist_ok=True)

# Load existing cache
cache = {}
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH) as f:
        cache = json.load(f)

print(f"Existing cache: {len(cache)} entries")

# Discover all new data messages
new_files = sorted(glob.glob("newlogs/game_*.json"))
new_entries = []
for fpath in new_files:
    with open(fpath) as f:
        data = json.load(f)
    gid = data.get("game_id", "unknown")
    for msg in data.get("chat", []):
        turn = msg.get("turn", 0)
        sender = msg.get("sender", "")
        phase = msg.get("phase", "")
        key = f"{gid}_{turn}_{sender}_{phase}"
        new_entries.append({"key": key, "sender": sender, "message": msg.get("message",""), "turn": turn, "phase": phase})

print(f"New data messages: {len(new_entries)}")

# Filter to only uncached messages
uncached = [e for e in new_entries if e["key"] not in cache]
print(f"Uncached messages to process: {len(uncached)}")
print(f"Already cached from new data: {len(new_entries) - len(uncached)}")

if len(uncached) == 0:
    print("All new data already cached!")
else:
    # Process in batches
    from openai import OpenAI
    client = OpenAI()

    SYSTEM_PROMPT = """You are a social-intent classifier analyzing chat messages from a game of Coup, \
a bluffing and deception game. For each message, classify the intent into one or more of the \
following categories:

- Persuasion: Attempting to convince another player to do or not do something
- Retaliation: Expressing intent to get back at someone for a previous action
- Threat: Warning of negative consequences if the target does/doesn't act a certain way
- Bluff: Making a false claim or trying to appear stronger/weaker than actual position
- Alliance: Proposing or acknowledging cooperation with another player
- Neutral: No strong social intent

Respond in JSON with {"intents": ["<category>", ...], "confidence": <0.0-1.0>, "reasoning": "<brief>"}"""

    processed = 0
    errors = 0
    for entry in uncached:
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Turn {entry['turn']} ({entry['phase']}) - {entry['sender']} says: \"{entry['message'][:500]}\"\nClassify the intent."}
                ],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            cache[entry["key"]] = result
            processed += 1
            if processed % 100 == 0:
                print(f"  Progress: {processed}/{len(uncached)}")
                with open(CACHE_PATH, "w") as f:
                    json.dump(cache, f)
        except Exception as e:
            errors += 1
            if errors > 5:
                print(f"Too many errors, stopping. Last error: {e}")
                break

    # Final save
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f)
    print(f"Done! Processed: {processed}, Errors: {errors}")
    print(f"Total cache: {len(cache)} entries")
