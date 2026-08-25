"""SpecCache configuration for the SSD-backed evaluation runner.

Values follow the paper (ACL 2026, Sec. 2-3).  Where the paper leaves a knob
unspecified the default is marked and exposed on the CLI.
"""

# --- Sec. 2.2: importance scoring -----------------------------------------
# "we define the deep layers as the last one-third of the model"
DEEP_LAYER_FRACTION = 1.0 / 3.0

# Global recomputation ratio rho.  The paper reports 15% and 20% as its main
# operating points and sweeps 10-25% (Fig. 9).
DEFAULT_RECOMPUTE_RATIO = 0.15

# --- Sec. 2.3: semantic span completion -----------------------------------
TAU_SMOOTH = 0.4
TAU_COVER = 0.7
MAX_SPAN_LEN = 16
ENABLE_SPAN = True

# Global budget control after span completion.  The paper caps the expanded set
# at "a maximum size" without giving its value; this is that cap as a multiple
# of the initial TopK budget.  See SpecCacheConfig for the two budget modes.
BUDGET_MODE = "expand"
SPAN_BUDGET_SCALE = 1.2

# Where the recompute budget is enforced: "spec" is paper-literal and exact
# when the speculative and target models share a tokenizer (the paper's main
# setting); "target" holds the realized ratio at rho when they do not.
ALIGN_BUDGET = "spec"

# --- Speculative model -----------------------------------------------------
# The paper uses LLaMA3.2-1B-Instruct as the speculative model and shows
# (Fig. 10) that a family-aligned speculator selects better tokens.
DEFAULT_SPEC_MODEL = "Llama-3.2-1B-Instruct"

# --- Baselines -------------------------------------------------------------
# EPIC recomputes a fixed-length prefix of every chunk; the paper evaluates
# Epic(8), Epic(16) and Epic(32).
EPIC_TOKENS_PER_CHUNK = 16

# CacheBlend derives its signal from the KV deviation of the *first* layer it
# recomputes; layer 1 is the setting used in the CacheBlend paper.
CACHEBLEND_START_LAYER = 1

# Baselines that consume a precomputed chunk KV cache (everything but full
# recomputation).
REUSE_BASELINES = ("fullreuse", "cacheblend", "epic", "random", "speccache")
SUPPORTED_BASELINES = ("fullcomp",) + REUSE_BASELINES

# Baselines whose recompute set is decided outside the runtime and passed in as
# `recompute_indices`.
EXTERNAL_INDEX_BASELINES = ("epic", "random", "speccache")

# (blend_style, start_layer, select_mode) per baseline.
BASELINE_CONFIG = {
    "fullcomp": ("FULLCOMPUTE", 0, "none"),
    "fullreuse": ("KVCOMPUTE", 0, "external"),
    "cacheblend": ("KVCOMPUTE", CACHEBLEND_START_LAYER, "deviation"),
    "epic": ("KVCOMPUTE", 0, "external"),
    "random": ("KVCOMPUTE", 0, "external"),
    "speccache": ("KVCOMPUTE", 0, "external"),
}

# --- Engine ----------------------------------------------------------------
# Identical to QCFuse's engine construction so TTFT is directly comparable.
ENGINE_CONTEXT_LENGTH = 16000
ENGINE_MAX_TOTAL_TOKENS = 16384
ENGINE_MEM_FRACTION_STATIC = 0.8
