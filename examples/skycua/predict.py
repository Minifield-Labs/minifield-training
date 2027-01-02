"""Read one screenshot and prompt with a verified SkyCUA policy."""

import argparse
import dataclasses
from pathlib import Path

import jax
import numpy as np
from PIL import Image
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from examples.skycua import batch
from examples.skycua import full
from examples.skycua import images
from examples.skycua import learn
from examples.skycua import persist
from examples.skycua import policy
from examples.skycua import records
from minifield_training.core import json_io
from minifield_training.kernels import types
from minifield_training.models.d1_omni import pretrained
from minifield_training.models.d1_omni import text
from minifield_training.models.d1_omni import vision


def observation(
    image: Image.Image, prompt: str, tokenizer: Tokenizer, recipe: learn.Recipe
) -> types.HostBatch:
    """Build the 3 input tensors independently of any training record."""
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    visible, _, _ = batch.window(tokens.ids, recipe.length)
    ids = np.zeros((1, recipe.length), np.int32)
    ids[0, : len(visible)] = visible
    return {
        "pixels": images.canvas(image, recipe.size)[None],
        "ids": ids,
        "lengths": np.array([len(visible)], np.int32),
    }


@dataclasses.dataclass(frozen=True)
class Predictor:
    """Reuse one verified checkpoint across observations of either shape."""

    tokenizer: Tokenizer
    encoder: learn.Encoder
    learner: learn.Learner
    params: types.Parameters
    base: types.Parameters

    def __call__(self, inputs: types.HostBatch) -> types.HostBatch:
        """Apply all heads to prepared observations."""
        encoded = self.encoder(inputs)
        result: types.HostBatch = jax.device_get(
            self.learner.predict(self.params, self.base, encoded)
        )
        return result


def reprompt(
    engine: Predictor, encoded: types.DeviceBatch, tokens: types.HostBatch
) -> types.HostBatch:
    """Replace only the prompt while keeping the projected pixels."""
    inputs = {
        "grid": encoded["grid"],
        "images": encoded["images"],
        "ids": jax.device_put(tokens["ids"]),
        "lengths": jax.device_put(tokens["lengths"]),
    }
    result: types.HostBatch = jax.device_get(
        engine.learner.predict(engine.params, engine.base, inputs)
    )
    return result


def load(model: Path, snapshot: Path) -> Predictor:
    """Load model weights and verify every required tensor and layout."""
    identity, weights = persist.adapter(snapshot)
    masters, params = policy.split(weights)
    if identity["version"] != 1 or identity["base"] != pretrained.BASE.revision:
        raise ValueError("Expected a SkyCUA adapter for the pinned D1 revision")
    recipe = learn.Recipe(**identity["recipe"])
    cfg = text.Config()
    expected = jax.eval_shape(
        lambda key: policy.init(cfg, key, recipe.rank), jax.random.key(0)
    )
    if "matcher" in identity:
        if identity["matcher"] != "four-head-v1":
            raise ValueError("Unknown prompt matcher")
        expected.update(
            jax.eval_shape(
                lambda key: policy.init_match(cfg, key), jax.random.key(0)
            )
        )
    types.validate_parameter_masters(
        params, {k: v.shape for k, v in expected.items()}
    )
    tower = vision.Config()
    pixels, base = policy.load(model, tower)
    if identity.get("continuation", {}).get("mode") == "full":
        types.validate_parameter_masters(
            masters, {k: v.shape for k, v in (pixels | base).items()}
        )
        pixels, base = full.compute(masters)
    elif masters:
        raise ValueError("Unexpected backbone in an adapter snapshot")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    frame = policy.layout(tokenizer)
    if json_io.digest(dataclasses.asdict(frame)) != json_io.digest(
        identity["layout"]
    ):
        raise ValueError("Tokenizer layout differs from training")
    learner = learn.Learner(cfg, frame, recipe, identity["steps"])
    return Predictor(
        tokenizer, learn.Encoder(tower, pixels), learner, params, base
    )


def predict(
    model: Path, snapshot: Path, image: Image.Image, prompt: str
) -> dict[str, object]:
    """Return all parallel head values from one label-free forward pass."""
    engine = load(model, snapshot)
    pred = engine(
        observation(image, prompt, engine.tokenizer, engine.learner.recipe)
    )
    result: dict[str, object] = {
        name: value[0].tolist() for name, value in pred.items()
    }
    for key, vocab in (
        ("action", records.ACTIONS),
        ("key", records.KEYS),
        ("direction", records.DIRECTIONS),
        ("amount", records.AMOUNTS),
    ):
        result[key] = vocab[int(pred[key][0])]
    return result


def main() -> None:
    """Print a prediction and leave all execution decisions to the caller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = predict(args.model, args.snapshot, image, args.prompt)
    print(json_io.canonical(result))


if __name__ == "__main__":
    main()
