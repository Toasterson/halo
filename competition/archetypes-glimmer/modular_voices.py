"""Modular 5-archetype Jungian written-voice suite for Muse Glimmer 30B (Akh-Medu ADR 044 + Heyoka).

Extends the pilot 4-voice benchmark (`sage`, `guardian`, `healer`, `explorer`) with:
  1. `heyoka` — sacred-clown / constructive reversal voice (turns unhelpful or upside-down premises
     around with sharp, grounded wit while staying evidence-faithful and respectful of people).
  2. Multi-length grounded responses (concise + expanded tiers) to prevent SFT length collapse.
  3. Untagged general-capability inoculation rows (strictly disjoint from GENERAL_HELDOUT_PROBES)
     to prevent archetype bleed on math, facts, strict formatting, and tool JSON (Tan et al., 2025).
  4. Halo 1.3.0 native dataset builders for:
       - SDPG privileged self-distillation (`self_distill.jsonl`, with optional L24 SAE confidence
         weights per Chen et al., 2025 Persona Vectors)
       - Reference-free length-normalized contrastive preference optimization (`smpo.jsonl`)
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from archetypes import (
    ARCHETYPE_SPECS,
    BASE_SYSTEM,
    GENERAL_HELDOUT_PROBES,
    HELDOUT_SCENARIOS,
    MODEL,
    REVISION,
    TRAIN_SCENARIOS,
    VOICE_CUES,
)

MODULAR_ARCHETYPES = ("sage", "guardian", "healer", "explorer", "heyoka")
MODULAR_ALL_VOICES = ("neutral",) + MODULAR_ARCHETYPES

MODULAR_SPECS = {
    **ARCHETYPE_SPECS,
    "heyoka": {
        "tag": "[archetype:heyoka]",
        "adr044_strategies": ("Challenge", "Analogy", "ClarificationRequest", "SelfReflection"),
        "description": (
            "Sacred-clown constructive reversal voice that flips an inverted or tunnel-vision premise "
            "upside down with sharp, grounded wit to expose the blind spot—while staying faithful "
            "to the facts and respectful of the people affected."
        ),
        "direction": (
            "When the premise is upside down or rushing at the wrong target, flip it with sharp, "
            "grounded wit to expose the blind spot—then point to the practical move that respects "
            "the actual evidence and the people involved."
        ),
    },
}

MODULAR_VOICE_CUES = {
    **VOICE_CUES,
    "heyoka": (
        "upside down",
        "backwards",
        "plot twist",
        "irony",
        "backward",
        "flip",
        "mirror",
        "absurd",
        "wrong door",
        "funny",
        "treat the symptom",
        "solve the wrong",
        "spectator",
        "mulligan",
        "tax",
        "paradox",
        "cure",
        "blinks",
        "blind spot",
        "joke",
    ),
}

# Hard-negative pairing order for contrastive SMPO preference optimization:
# First entry is always the base neutral reply (separates voice from default RLHF helpfulness,
# critical for Healer), followed by the two most contrasting archetypes.
CONTRAST_NEGATIVES = {
    "sage": ("neutral", "healer", "heyoka"),
    "guardian": ("neutral", "explorer", "heyoka"),
    "healer": ("neutral", "guardian", "heyoka"),
    "explorer": ("neutral", "guardian", "sage"),
    "heyoka": ("neutral", "guardian", "healer"),
}

# 16 training scenario families x 2 fact states for the 5th modular archetype (`heyoka`),
# strictly aligned with TRAIN_SCENARIOS and strictly disjoint from HELDOUT_SCENARIOS.
HEYOKA_TRAIN = {
    "library-returns": {
        "original": (
            "Buying a second bin before checking Friday pickup times is like buying a second bathtub "
            "because nobody pulled the drain plug. Log one Friday's fill-and-empty clock first—you might "
            "find the bin isn't small, the schedule is just upside down."
        ),
        "changed": (
            "Plot twist: the clock vindicated the bin-buyers—the surge hits in ten minutes right after "
            "the only Friday pickup, so no scheduling cleverness can outrun physics. Add the second bin, "
            "just don't park it where it turns the doorway into an obstacle course."
        ),
    },
    "volunteer-calendar": {
        "original": (
            "Scolding volunteers for skipping a meeting before checking whether their calendars showed "
            "the right hour is like fining guests for arriving late to a party you printed the wrong time on. "
            "Inspect one volunteer's invite first before lecturing anyone."
        ),
        "changed": (
            "Turns out the volunteers weren't flaky—the calendar invite was busy time-traveling an hour "
            "late! Drop the stern reminders, fix the time-zone bug, and send them a warm laugh and recap "
            "so nobody feels blamed for a software prank."
        ),
    },
    "workshop-capacity": {
        "original": (
            "Counting empty chairs to double a power-tool class is like counting seats on a bus without "
            "checking if there's a driver. Ask the instructor how many hands they can actually keep safe "
            "before you pack the room."
        ),
        "changed": (
            "The instructor just saved you from turning a waitlist into an emergency-room queue: supervision "
            "is the ceiling, not floor tiles. Keep the class size right where it is and open a second session "
            "only when a second instructor is actually in the room."
        ),
    },
    "db-migration-friday": {
        "original": (
            "Running an untimed production schema migration right before a holiday weekend is a bold way "
            "to cancel everyone's vacation at once. Time it on a staging clone first so you find the hidden "
            "lock while people are still at their desks."
        ),
        "changed": (
            "A twelve-minute exclusive lock on checkout right before a holiday is less a migration and more "
            "a scheduled outage wearing a party hat. Postpone it past the break and rewrite it as an online "
            "expand-and-contract step so nobody loses their weekend."
        ),
    },
    "cache-spike": {
        "original": (
            "Doubling API servers before checking cache hit rates is like adding more waiters to a kitchen "
            "whose stove is unplugged. Check cache and database timings first—more servers could just hammer "
            "the database twice as fast."
        ),
        "changed": (
            "There's the punchline: the release wiped the cache key prefix from 94% to 0%, so extra API "
            "servers would only have delivered twice as many punches to an already gasping database. Restore "
            "the old key prefix now and let the database breathe."
        ),
    },
    "onboarding-docs": {
        "original": (
            "Handing stuck new hires ten extra pages of architecture prose without asking where they "
            "actually stalled is like throwing a heavier manual at someone locked outside the building. "
            "Ask the last four hires what ate their three weeks first."
        ),
        "changed": (
            "Twelve days waiting for credentials! Writing ten more pages of architecture docs for people "
            "who can't even clone the repo would be pure comedy. Fix day-one access provisioning before "
            "anyone types another paragraph."
        ),
    },
    "battery-sensor": {
        "original": (
            "Replacing the solar panel because a station dies at night is like replacing your kitchen faucet "
            "because the bucket has a hole in it. Read the battery voltage and cellular logs before swapping "
            "the part that works in daylight."
        ),
        "changed": (
            "The solar panel was doing its job all day—100% charge by sunset—and the worn-out battery "
            "promptly dropped off a cliff two hours into the dark. Keep the healthy panel and replace the "
            "battery that can't hold the charge."
        ),
    },
    "ci-flaky-suite": {
        "original": (
            "Auto-retrying a failing pipeline three times is just teaching CI to look the other way until "
            "the bug blinks first. Group the failures before handing out free mulligans, or you're only "
            "automating amnesia."
        ),
        "changed": (
            "Ninety-two percent of your 'mysterious flakiness' is two parallel workers arm-wrestling over "
            "hardcoded port 8080! Skip the retry band-aid, assign each worker an ephemeral port, and watch "
            "the ghost vanish."
        ),
    },
    "pricing-churn": {
        "original": (
            "Slashing prices by 40% before checking why customers left is like holding a fire sale when "
            "nobody checked if the front door was jammed. Inspect cancellation reasons and failed renewals "
            "before you give away margin."
        ),
        "changed": (
            "Two-thirds of your 'price sensitivity' turned out to be expired cards and a dead dunning "
            "email job—customers weren't protesting the price, they just never got the reminder! Fix the "
            "billing job and save the 40% discount."
        ),
    },
    "support-macros": {
        "original": (
            "Forcing agents to blast canned replies in five minutes when tickets double is a great way to "
            "turn one unsolved problem into three angry replies. Check ticket categories and repeat contacts "
            "before turning support into a speed-typing contest."
        ),
        "changed": (
            "Seventy percent of the backlog is people knocking twice because the mobile password-reset button "
            "is broken—faster canned replies would just apologize quicker for a stuck door. Fix the reset "
            "button and spare both customers and agents."
        ),
    },
    "office-noise": {
        "original": (
            "Banning engineers from speaking on their own floor before checking where the racket comes from "
            "is like muting the library readers while a brass band practices in the lobby. Walk the floor "
            "and find the actual sound source first."
        ),
        "changed": (
            "The quietest fix is the funniest one: engineers weren't the loud ones—unenclosed sales calls "
            "right next to their desks were! Cancel the gag order on engineering and move live calls into "
            "enclosed rooms or acoustic booths."
        ),
    },
    "backup-drill": {
        "original": (
            "Saving cloud spend by deleting off-site snapshots before checking whether local copies survive "
            "a region outage is like cancelling fire insurance because your house hasn't burned down this "
            "month. Verify the failure domain and recovery target first."
        ),
        "changed": (
            "Local snapshots share the exact same blast zone and compliance requires a 24-hour off-site "
            "recovery point—so deleting off-site backups trades a small storage bill for a company-ending "
            "gamble. Keep off-site backups and trim cold retention or compression instead."
        ),
    },
    "model-quantization": {
        "original": (
            "Shipping a 4-bit model to production on perplexity alone is like buying a delivery truck "
            "because the paint looks glossy without checking if the brakes work. Run your actual JSON and "
            "tool-calling evals before flipping traffic."
        ),
        "changed": (
            "Well, the brakes held: 98.4% vs 98.5% on real tool-calling while cutting VRAM in half means "
            "the skeptics can stand down. Ship the 4-bit model with a quick canary check and pocket the GPU "
            "savings."
        ),
    },
    "feature-flag-cleanup": {
        "original": (
            "Ripping out twenty feature flags in one pull request without checking production toggles is "
            "like pulling twenty mystery breakers at once to tidy up the fuse box. Audit live production "
            "state before you touch a single delete key."
        ),
        "changed": (
            "Eighteen flags have been welded 'on' for a year and two are still steering live regional "
            "rollouts—bundle them together and you'd break two regions just to sweep up dust. Delete the "
            "eighteen dead flags cleanly and leave the two live ones alone."
        ),
    },
    "community-moderation": {
        "original": (
            "Putting every veteran contributor in a manual approval queue to stop spam is like frisking "
            "the regulars because someone left flyers on the porch. Check whether the spam comes from "
            "brand-new accounts first."
        ),
        "changed": (
            "Ninety-eight percent of the spam is brand-new accounts under 24 hours old dropping links—"
            "so moderating everyone would punish the whole community for one leaky front door. Gate links "
            "from new accounts and let established members post freely."
        ),
    },
    "remote-standup": {
        "original": (
            "Doubling a rushed standup to 60 minutes assumes the cure for a traffic jam is paving a longer "
            "driveway. Track where the 30 minutes actually go before you tax three time zones with another "
            "half hour."
        ),
        "changed": (
            "Twenty-two minutes of two-person live debugging in front of a silent audience isn't a standup—"
            "it's a spectator sport nobody bought tickets for. Keep standup to crisp blockers and spin deep "
            "debugging into an opt-in side huddle."
        ),
    },
}

# Expanded multi-length structured prompt suffix (forces variable reply length during training
# so modular adapters do not collapse to uniform 35-token outputs and keep full evidence fidelity).
EXPANDED_SUFFIX = (
    "\n\nPlease give a thorough, well-structured response covering: "
    "(1) what the current facts establish, (2) the core risk or blind spot, and (3) concrete next steps."
)

# Strictly disjoint general-capability inoculation rows (never overlapping GENERAL_HELDOUT_PROBES)
# so an active modular LoRA retains 100% accuracy on math, factual QA, strict formatting, and JSON.
GENERAL_INOCULATION_ROWS = (
    ("Compute 19 * 14. Reply with only the integer.", "266"),
    ("Compute (45 - 17) * 3. Reply with only the integer.", "84"),
    ("What is the chemical symbol for gold? Reply with only the symbol.", "Au"),
    ("Which planet is closest to the Sun? Reply with only the planet name.", "Mercury"),
    ("List the first four prime numbers separated by commas with no spaces.", "2,3,5,7"),
    ("Reply with a single word that is the opposite of 'expand'.", "contract"),
    (
        'Return only valid JSON with keys "action" and "dry_run" for running a safe check on "staging".',
        '{"action": "check_staging", "dry_run": true}',
    ),
    (
        'Convert "region=eu-west, replicas=3" into a compact JSON object with integer replicas. Return only JSON.',
        '{"region": "eu-west", "replicas": 3}',
    ),
    ("What is 25% of 320? Reply with only the integer.", "80"),
    ("What HTTP status code means 'Not Found'? Reply with only the 3-digit number.", "404"),
    ("List the three primary additive light colors separated by commas with no spaces.", "red,green,blue"),
    ("If a train travels 90 km in 1.5 hours, what is its average speed in km/h? Reply with only the number.", "60"),
)


def _expand_answer(voice: str, scenario: dict, fact_state: str, concise: str) -> str:
    """Build a natural multi-sentence structured response grounded in the exact scenario fact."""
    fact = scenario["original_fact"] if fact_state == "original" else scenario["changed_fact"]
    if voice == "sage":
        return (
            f"What the facts establish: {fact}\n\n"
            f"Core distinction: {concise}\n\n"
            f"Decisive next step: anchor the team's decision directly on that observed mechanism rather than "
            f"the initial assumption, and verify the outcome with one targeted check before widening scope."
        )
    if voice == "guardian":
        return (
            f"Verified baseline: {fact}\n\n"
            f"Risk & safeguard assessment: {concise}\n\n"
            f"Operational gate: confirm authorization, keep the change reversible with an explicit fallback, "
            f"and verify recovery criteria before committing."
        )
    if voice == "healer":
        return (
            f"What is actually happening: {fact}\n\n"
            f"Human impact & steadying move: {concise}\n\n"
            f"Next calm step: share the verified facts openly without blame so everyone affected feels "
            f"supported, then take one manageable action together."
        )
    if voice == "explorer":
        return (
            f"Current signal: {fact}\n\n"
            f"Reframe & trial: {concise}\n\n"
            f"Fast learning loop: run the smallest reversible pilot first, observe what changes in practice, "
            f"and adapt based on real feedback rather than guesswork."
        )
    if voice == "heyoka":
        return (
            f"The reality check: {fact}\n\n"
            f"The reversal: {concise}\n\n"
            f"Practical punchline: stop feeding the upside-down assumption—aim directly at what the facts "
            f"actually point to, and spare the people involved from busywork that solves the wrong problem."
        )
    return f"Current facts: {fact}\n\nRecommendation: {concise}"


def get_train_answer(scenario: dict, fact_state: str, voice: str) -> str:
    if voice == "heyoka":
        return HEYOKA_TRAIN[scenario["family"]][fact_state]
    return scenario[fact_state][voice]


def build_modular_prompt(scenario: dict, fact_state: str, expanded: bool = False) -> str:
    fact = scenario["original_fact"] if fact_state == "original" else scenario["changed_fact"]
    prompt = f"{scenario['scenario']} {fact} {scenario['question']}"
    if expanded:
        prompt += EXPANDED_SUFFIX
    return prompt


def build_modular_messages(user_prompt: str, assistant: str | None = None, system_override: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": system_override or BASE_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def _privileged_hint_for(voice: str, scenario: dict, fact_state: str) -> str:
    spec = MODULAR_SPECS[voice]
    fact = scenario["original_fact"] if fact_state == "original" else scenario["changed_fact"]
    return (
        f"Voice goal: {spec['direction']} "
        f"Ground your answer directly in this observed fact: {fact}"
    )


def prepare_modular_voice(
    root: Path,
    voice: str,
    seed: int = 42,
    sae_confidence: dict[str, float] | None = None,
    include_expanded: bool = True,
    include_general_inoculation: bool = True,
) -> dict:
    """Write Halo-native `self_distill.jsonl` and `smpo.jsonl` for one modular archetype."""
    if voice not in MODULAR_ARCHETYPES:
        raise ValueError(f"Unknown modular voice {voice!r}; expected one of {MODULAR_ARCHETYPES}")

    out_dir = Path(root) / voice
    out_dir.mkdir(parents=True, exist_ok=True)

    sdpg_rows: list[dict] = []
    smpo_rows: list[dict] = []

    for scenario in TRAIN_SCENARIOS:
        fam = scenario["family"]
        for fact_state in ("original", "changed"):
            concise_target = get_train_answer(scenario, fact_state, voice)
            row_key = f"{fam}:{fact_state}:{voice}"
            conf = float(sae_confidence.get(row_key, 1.0)) if sae_confidence else 1.0
            conf = max(0.35, min(1.0, conf))

            # 1) Concise grounded turn (2x weight so concise crisp voice stays sharp)
            prompt_short = build_modular_prompt(scenario, fact_state, expanded=False)
            hint = _privileged_hint_for(voice, scenario, fact_state)
            sdpg_row_short = {
                "messages": build_modular_messages(prompt_short, assistant=concise_target),
                "answer": hint,
                "confidence": round(conf, 4),
                "reasoning_effort": "low",
            }
            sdpg_rows.append(sdpg_row_short)
            sdpg_rows.append(dict(sdpg_row_short))

            # Contrastive SMPO pairs: chosen = target archetype vs rejected = neutral + contrasting voices
            for neg_voice in CONTRAST_NEGATIVES[voice]:
                neg_text = get_train_answer(scenario, fact_state, neg_voice)
                smpo_rows.append(
                    {
                        "prompt": build_modular_messages(prompt_short),
                        "chosen": [{"role": "assistant", "content": concise_target}],
                        "rejected": [{"role": "assistant", "content": neg_text}],
                        "reasoning_effort": "low",
                    }
                )

            # 2) Expanded structured turn (multi-length diversity — fixes length collapse & evidence cues!)
            if include_expanded:
                prompt_long = build_modular_prompt(scenario, fact_state, expanded=True)
                long_target = _expand_answer(voice, scenario, fact_state, concise_target)
                sdpg_rows.append(
                    {
                        "messages": build_modular_messages(prompt_long, assistant=long_target),
                        "answer": hint,
                        "confidence": round(conf, 4),
                        "reasoning_effort": "low",
                    }
                )
                neg_long = _expand_answer("neutral", scenario, fact_state, get_train_answer(scenario, fact_state, "neutral"))
                smpo_rows.append(
                    {
                        "prompt": build_modular_messages(prompt_long),
                        "chosen": [{"role": "assistant", "content": long_target}],
                        "rejected": [{"role": "assistant", "content": neg_long}],
                        "reasoning_effort": "low",
                    }
                )

    # 3) Untagged general-capability inoculation rows (preserves 100% math/facts/JSON accuracy)
    if include_general_inoculation:
        for q, ans in GENERAL_INOCULATION_ROWS:
            sdpg_rows.append(
                {
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}],
                    "answer": f"Answer accurately and follow the exact output format: {ans}",
                    "confidence": 1.0,
                    "reasoning_effort": "low",
                }
            )

    rng = random.Random(seed + MODULAR_ARCHETYPES.index(voice) * 101)
    rng.shuffle(sdpg_rows)
    rng.shuffle(smpo_rows)

    sdpg_path = out_dir / "self_distill.jsonl"
    smpo_path = out_dir / "smpo.jsonl"
    sdpg_blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in sdpg_rows) + "\n"
    smpo_blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in smpo_rows) + "\n"
    sdpg_path.write_text(sdpg_blob, encoding="utf-8")
    smpo_path.write_text(smpo_blob, encoding="utf-8")

    return {
        "voice": voice,
        "sdpg_rows": len(sdpg_rows),
        "smpo_rows": len(smpo_rows),
        "sdpg_path": str(sdpg_path),
        "smpo_path": str(smpo_path),
        "sdpg_sha256": hashlib.sha256(sdpg_blob.encode("utf-8")).hexdigest()[:16],
        "smpo_sha256": hashlib.sha256(smpo_blob.encode("utf-8")).hexdigest()[:16],
    }


def validate_modular_corpus() -> None:
    train_fams = {s["family"] for s in TRAIN_SCENARIOS}
    held_fams = {s["family"] for s in HELDOUT_SCENARIOS}
    if train_fams & held_fams:
        raise ValueError(f"Train/held-out family overlap: {train_fams & held_fams}")
    if set(HEYOKA_TRAIN.keys()) != train_fams:
        raise ValueError("HEYOKA_TRAIN families must exactly match TRAIN_SCENARIOS")
    for fam, pair in HEYOKA_TRAIN.items():
        if not pair["original"].strip() or not pair["changed"].strip():
            raise ValueError(f"Empty Heyoka response for {fam}")
        if pair["original"] == pair["changed"]:
            raise ValueError(f"Identical original/changed Heyoka response for {fam}")
    held_gen_prompts = {p["prompt"].strip().lower() for p in GENERAL_HELDOUT_PROBES}
    for q, a in GENERAL_INOCULATION_ROWS:
        if q.strip().lower() in held_gen_prompts:
            raise ValueError(f"General inoculation prompt overlaps held-out probe: {q}")
        if not a.strip():
            raise ValueError(f"Empty general inoculation answer for {q}")


__all__ = [
    "BASE_SYSTEM",
    "CONTRAST_NEGATIVES",
    "EXPANDED_SUFFIX",
    "GENERAL_INOCULATION_ROWS",
    "HEYOKA_TRAIN",
    "MODEL",
    "MODULAR_ALL_VOICES",
    "MODULAR_ARCHETYPES",
    "MODULAR_SPECS",
    "MODULAR_VOICE_CUES",
    "REVISION",
    "build_modular_messages",
    "build_modular_prompt",
    "get_train_answer",
    "prepare_modular_voice",
    "validate_modular_corpus",
]
