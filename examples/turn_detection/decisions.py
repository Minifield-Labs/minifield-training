"""Paired regression of the original six-way transcript routing task."""

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from minifield_training.kernels import types
from minifield_training.models.d1_omni import text

# Keep this task independent of the eight classes and teacher predictions.
ROUTES = ("talk", "weather", "clock", "calculator", "history", "worker")
_QUESTION = (
    "What should Muse do for the latest spoken request at home? Use the "
    "preceding dialogue to resolve references. Respect the final correction. "
    "If essential details are missing, ask first. Choose the responsible "
    "capability.\n\nOptions:\n"
    "A Speak directly. Answer from general knowledge or the visible chat, "
    "greet, cancel, decline unavailable appliance control or ask for missing "
    "information. No external action.\n"
    "B One local forecast or current weather lookup for a known city.\n"
    "C One clock or date lookup for a known place.\n"
    "D One arithmetic computation, including percentages or tips.\n"
    "E One search of older conversations for a missing fact.\n"
    "F Delegate media and library requests, downloads and progress, drawing, "
    "web research, complex work, multiple lookups or explicit background tasks "
    "to the agent.\n\nReply with the option code only."
)
# Pairs contain the current transcript first, followed by any visible turns.
_CASES = {
    "talk": (
        ("Hello, good morning.",),
        ("How do rainbows form?",),
        ("Never mind, cancel that.", "Can you draw a turtle?", "Which style?"),
        ("What colour did I just mention?", "I bought the red one.", "Nice."),
        ("Switch on my kitchen lights.",),
        ("What time is it there?",),
        ("How do forecasts work?",),
        ("Yes.", "Find Arrival.", "Do you want a trailer or a review?"),
    ),
    "weather": (
        ("Will it snow in Toronto tonight?",),
        ("How warm is it in Montreal?",),
        ("What's the forecast in London tomorrow?",),
        ("Is there rain coming to Sydney this evening?",),
        ("Do I need an umbrella in Madrid today?",),
        ("How about tomorrow?", "Will it rain in Oslo?", "Today is dry."),
        ("Weather in Rome, sorry I mean Paris.",),
        ("What is the wind speed right now in Los Angeles?",),
    ),
    "clock": (
        ("What's the time in Tokyo?",),
        ("What day is it in Auckland?",),
        ("Give me the current date in Dubai.",),
        ("Read the clock in Dublin.",),
        ("Is it past midnight in Vancouver?",),
        ("And Seoul?", "Time in Tokyo?", "It's one in the morning."),
        ("What time is it in Rome, wait, I meant Venice?",),
        ("What is today's date in New York?",),
    ),
    "calculator": (
        ("What is twenty three times forty seven?",),
        ("What's a fifteen percent tip on eighty dollars?",),
        ("Divide two hundred by eight.",),
        ("What's the square root of eighty one?",),
        ("How much is four hundred minus eighty?",),
        ("Actually use 20 percent.", "A 10 percent tip on $60?", "Six."),
        ("What is eight plus nine?",),
        ("Calculate 14 percent of 196.",),
    ),
    "history": (
        ("What did we call our boat in last week's conversation?",),
        ("Search my previous conversations for the router model.",),
        ("Which campsite did I mention last month?",),
        ("Find the name of that recipe from our chat yesterday.",),
        ("What was the colour I picked in our chat on Sunday?",),
        ("Did I tell you my favourite movie in a previous conversation?",),
        ("Check the older chats for the restaurant I recommended.",),
        ("What price did I mention when we talked about bikes last week?",),
    ),
    "worker": (
        ("Find the half hour Grinch cartoon.",),
        ("Check my library for Arrival.",),
        ("Draw me a snowman with a hat.",),
        ("Research heat pump efficiency in cold climates.",),
        ("Is it downloaded yet?", "Queue the movie Digger.", "Queued."),
        ("Give me the time in London and the weather in Berlin.",),
        ("Look up the release date of this year's biggest film.",),
        ("List available releases of Severance season one with quality.",),
    ),
}


def prompts() -> list[tuple[str, str]]:
    """Return a balanced fixed suite with expected routes kept out of state."""
    rows = []
    for route in ROUTES:
        for transcript, *history in _CASES[route]:
            state: dict[str, object] = {}
            if history:
                state["prior_dialogue"] = history
            state["current_transcript"] = transcript
            request = json.dumps(state, ensure_ascii=False, indent=2)
            prompt = (
                f"<|startoftext|><|im_start|>user\n{request}\n\n\n"
                f"QUESTION:\n{_QUESTION}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
            rows.append((route, prompt))
    return rows


def suite_digest() -> str:
    """Bind every formatted prompt, expected route and answer slot order."""
    encoded = json.dumps([ROUTES, prompts()], separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def measure(
    model: Path, cfg: text.Config, weights: types.Parameters
) -> dict[str, object]:
    """Score native single-question answer slots with active trained weights."""
    if any(".lora_" in name for name in weights):
        raise ValueError("Expected merged weights for decision scoring")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    rows = prompts()
    encoded = [
        tokenizer.encode(prompt, add_special_tokens=False).ids
        for _, prompt in rows
    ]
    width = max(map(len, encoded))
    codes = [
        tokenizer.encode(letter, add_special_tokens=False).ids
        for letter in "ABCDEF"
    ]
    if any(len(code) != 1 for code in codes):
        raise ValueError("Expected single-token routing codes")
    choices = jnp.asarray(codes, jnp.int32).reshape(-1)

    @jax.jit
    def predict(
        base: types.Parameters, tokens: jax.Array, slot: jax.Array
    ) -> jax.Array:
        return text.logits(
            cfg, base, {}, text.embed(base, tokens), slot, choices
        )

    expected = [route for route, _ in rows]
    predicted = []
    for ids in encoded:
        tokens = np.zeros((1, width), np.int32)
        tokens[0, : len(ids)] = ids
        slot = jnp.asarray([[len(ids) - 1]], jnp.int32)
        logits = np.asarray(predict(weights, jnp.asarray(tokens), slot))
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite decision scores")
        predicted.append(ROUTES[int(np.argmax(logits))])
    return {
        "task": "six-route-transcript-v1",
        "suite_sha256": suite_digest(),
        "expected": expected,
        "predicted": predicted,
        "correct": sum(
            a == b for a, b in zip(expected, predicted, strict=True)
        ),
        "count": len(rows),
    }
