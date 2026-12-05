from sae_lens.analysis.cross_seed_consistency import (
    CrossSeedConsistencyResult,
    DictionaryMatch,
    coefficient_consistency,
    cross_seed_consistency,
    dictionary_consistency,
    match_dictionaries,
)
from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer

__all__ = [
    "HookedSAETransformer",
    "CrossSeedConsistencyResult",
    "DictionaryMatch",
    "coefficient_consistency",
    "cross_seed_consistency",
    "dictionary_consistency",
    "match_dictionaries",
]

try:
    from sae_lens.analysis.compat import has_transformer_bridge

    if has_transformer_bridge():
        from sae_lens.analysis.sae_transformer_bridge import (  # noqa: F401
            SAETransformerBridge,
        )

        __all__.append("SAETransformerBridge")
except ImportError:
    pass
