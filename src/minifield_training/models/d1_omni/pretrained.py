"""Immutable release for the d1-Omni text and audio paths."""

from minifield_training.models import contracts

BASE = contracts.PretrainedSource(
    model_id="LiquidAI/d1-Omni-2B",
    revision="a0b7ef8eb06a45718a171cf08ac774a5d34432b8",
    config_sha256=(
        "cebf53b6bb8835cefe9b415d9619c23398ab8326d6385ee80f98fef0caad7169"
    ),
    tokenizer_sha256=(
        "41927bd314d17d7d7fadb44e10cd0919f7b71528d7741596d8cbd15c6945ec44"
    ),
    weights_sha256=(
        "1553fff04c54377ff527d2016fc479425ef60a0b3bc7a2e61d32f80a75c32aaf"
    ),
)

# SHA-256 of canonical JSON {filename: sha256} for every top-level Python,
# JSON and Jinja file in the pinned reference snapshot.
REFERENCE_METADATA_SHA256 = (
    "d34cbae8984135a8f79d83bb2ae56bdefe81265ae251d9a6efd1499f90dc7d27"
)
