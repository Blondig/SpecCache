#!/usr/bin/env bash
# Install the SpecCache runtime overlay.
#
# SpecCache runs on the same runtime as QCFuse so the two are measured under
# identical conditions. This script applies SpecCache's 8-file overlay on top of
# an SGLang install that already carries QCFuse's blend code.
#
#   ./scripts/install.sh                       # auto-detect the installed sglang
#   ./scripts/install.sh /path/to/sglang/python/sglang
#
# Idempotent: re-running on an already-patched install is a no-op.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OVERLAY="${REPO_DIR}/srt_overlay"

FILES=(
  entrypoints/engine.py
  managers/io_struct.py
  managers/schedule_batch.py
  managers/scheduler.py
  managers/tokenizer_manager.py
  utils/cache_blender.py
  utils/cache_blender_info.py
  utils/indice_select.py
)

# --- locate the sglang package ---------------------------------------------
PKG_DIR="${1:-}"
if [[ -z "${PKG_DIR}" ]]; then
  PKG_DIR="$(python -c 'import sglang,os;print(os.path.dirname(sglang.__file__))' 2>/dev/null || true)"
  if [[ -z "${PKG_DIR}" ]]; then
    echo "error: could not import sglang. Activate the right env, or pass the" >&2
    echo "       package directory explicitly:" >&2
    echo "       ./scripts/install.sh /path/to/sglang/python/sglang" >&2
    exit 1
  fi
  echo "==> detected sglang at ${PKG_DIR}"
fi

if [[ ! -d "${PKG_DIR}/srt" ]]; then
  echo "error: ${PKG_DIR}/srt not found — is that an sglang package dir?" >&2
  exit 1
fi

# --- require QCFuse's blend runtime to be present already -------------------
if [[ ! -f "${PKG_DIR}/srt/utils/cache_blender.py" ]] \
   || [[ ! -f "${PKG_DIR}/srt/utils/kv_ssd_manager.py" ]]; then
  echo "error: this sglang install does not carry QCFuse's blend runtime." >&2
  echo "       SpecCache builds on it (KV cache pool, SSD streaming, positional" >&2
  echo "       recovery, sparse reconstruction attention)." >&2
  echo "       Install QCFuse first: copy QCFuse's package files over" >&2
  echo "       ${PKG_DIR}/ and 'pip install -e python' in the sglang checkout." >&2
  exit 1
fi

# --- already installed? -----------------------------------------------------
if grep -q 'EXTERNAL = "external"' "${PKG_DIR}/srt/utils/cache_blender_info.py" 2>/dev/null; then
  echo "==> SpecCache overlay already present; refreshing it"
fi

# --- warn if a target differs from the QCFuse version we built against -------
python - "$PKG_DIR" "$OVERLAY" <<'PY'
import hashlib, json, os, sys
pkg, overlay = sys.argv[1], sys.argv[2]
base = json.load(open(os.path.join(overlay, "BASE_VERSIONS.json")))["base_files"]
drift = []
for rel, want in base.items():
    target = os.path.join(pkg, "srt", rel)
    if not os.path.exists(target):
        drift.append((rel, "missing"))
        continue
    got = hashlib.sha256(open(target, "rb").read()).hexdigest()
    if got == want:
        continue
    # An already-installed overlay is expected drift, not a problem.
    if open(target, "rb").read() == open(os.path.join(overlay, rel), "rb").read():
        continue
    drift.append((rel, "differs"))
if drift:
    print("")
    print("WARNING: these files differ from the QCFuse version this overlay was")
    print("built against. Overwriting them would discard those changes:")
    for rel, why in drift:
        print(f"  - srt/{rel} ({why})")
    print("")
    print("If your QCFuse differs, apply patches/speccache_runtime.diff by hand")
    print("instead:  cd <sglang>/python/sglang && patch -p1 < .../speccache_runtime.diff")
    print("")
PY

# --- back up, then overlay --------------------------------------------------
STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP="${PKG_DIR}/srt/.speccache_backup_${STAMP}"
mkdir -p "${BACKUP}"
for f in "${FILES[@]}"; do
  mkdir -p "${BACKUP}/$(dirname "$f")"
  cp "${PKG_DIR}/srt/${f}" "${BACKUP}/${f}"
done
echo "==> backed up 8 original files to ${BACKUP}"

for f in "${FILES[@]}"; do
  cp "${OVERLAY}/${f}" "${PKG_DIR}/srt/${f}"
done
echo "==> overlaid 8 files"

# --- verify -----------------------------------------------------------------
python - <<'PY'
import sys
try:
    from sglang.srt.utils.cache_blender_info import SelectMode
except Exception as exc:  # pragma: no cover
    sys.exit(f"FAILED: cannot import SelectMode after install: {exc}")
names = {m.name for m in SelectMode}
missing = {"EXTERNAL", "DEVIATION"} - names
if missing:
    sys.exit(f"FAILED: SelectMode is missing {sorted(missing)}; found {sorted(names)}")
print(f"OK: SelectMode = {sorted(names)}")
PY

echo
echo "==> installing evaluation dependencies"
pip install -r "${REPO_DIR}/requirements.txt"

echo
echo "Done. Extract the data and run a smoke test:"
echo "  unzip -o data/eval_data.zip -d data"
echo "  python speccache/sglang_speccache_ssd.py --model <name> --model_dir <dir> \\"
echo "      --data_dir data --dataset hotpotqa --baseline fullreuse --size 5 --offline_only"
