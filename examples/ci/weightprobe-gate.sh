#!/usr/bin/env bash
# weightprobe-gate.sh -- block a model artifact from promotion unless it is
# the artifact you approved.
#
# Run it wherever a model enters your system: a PR that bumps a model
# revision, a registry promotion, a deploy pipeline. It runs the weightprobe
# checks in two tiers and writes a CycloneDX 1.6 AIBOM for the artifact.
#
#   fast tier  (always; about a minute on an 8B model -- see README)
#     inventory       no executables or loader scripts beside the weights
#     verify          structural hash equals the pinned, approved one
#     files-pin       every file's SHA-256 equals the pinned list  (with --files-pin)
#     payload-shape   no adapter-shaped tensors
#     verify-signed   publisher signature is valid           (with --pubkey)
#     diff-base       no added / removed / modified tensors   (with --baseline-dir)
#
#   deep tier  (--deep; scan loads the model and needs MLX, i.e. Apple Silicon)
#     scan            activation drift from the pinned baseline, localised
#     spectral        numerical fingerprint of every tensor (slow: ~15 min / 8B)
#
# Fail-closed: a stage that crashes blocks the artifact exactly like a
# detection does. The report distinguishes the two (FAIL vs ERROR).
#
# Exit codes:  0  every stage that ran passed
#              1  at least one stage FAILED or ERRORED -- do not promote
#              2  bad invocation or missing prerequisites
#
# Usage:
#   weightprobe-gate.sh MODEL_DIR --pin PIN_FILE_OR_DIGEST
#                       [--files-pin FILES_PIN] [--pubkey PUBLISHER.pub]
#                       [--baseline-dir DIR] [--deep] [--out DIR]
#   weightprobe-gate.sh --write-files-pin MODEL_DIR > model.files
#
# Pin an approved model once, at ingestion, and commit the result so that
# changing a pin goes through code review:
#   weightprobe hash /path/to/approved-model | awk '{print $2}' > model.pin
#   weightprobe-gate.sh --write-files-pin /path/to/approved-model > model.files
#
# model.pin is weightprobe's structural hash: it sees safetensors structure.
# model.files is the SHA-256 of every file, in any format, kept in your own
# repository. With the signature (which covers every file from 0.4.0), it is
# one of two checks that notice a changed .onnx, .gguf or .bin: the structural
# hash and payload-shape ignore them.
set -uo pipefail

MIN_VERSION="0.5.0"   # <0.5.0: spectral and diff-base need mlx (crash on Linux)
                      # <0.4.0: sign skips non-safetensors weights
                      # <0.3.0: scan crashes on quantised models

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2; }
die()   { echo "weightprobe-gate: $*" >&2; exit 2; }

MODEL="" PIN="" FILES_PIN="" PUBKEY="" BASELINE_DIR="" DEEP=0 OUT="weightprobe-gate-out"
WRITE_FILES_PIN=""
WP="${WEIGHTPROBE:-weightprobe}"
PY="${PYTHON:-python3}"

# SHA-256 of every file under a model directory, one "<hex>  <path>" line
# each, sorted. Tool directories are skipped (a download client's .cache
# differs from machine to machine) and so is the signing manifest, which
# verify-signed already covers and which re-signing would otherwise change.
# The single definition is used both to write a pin and to check one.
files_digest() {
  "$PY" - "$1" <<'PYF'
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
SKIP_DIRS = {".cache", ".git"}
SKIP_FILES = {"weightprobe-manifest.json", "weightprobe-manifest.sig"}
for p in sorted(root.rglob("*")):
    rel = p.relative_to(root)
    if rel.parts[0] in SKIP_DIRS or p.name in SKIP_FILES or not p.is_file():
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print(f"{h.hexdigest()}  {rel.as_posix()}")
PYF
}

# Compare the model's files against a pinned list. Exit 1 on any added,
# removed or changed file, naming each one.
files_pin_check() {
  # The heredoc is the Python program, so it occupies stdin; the current
  # digest list goes through a file. (Piping it in as well would be
  # silently discarded, and every pinned file would read as removed.)
  local cur rc
  cur="$(mktemp)" || return 2
  files_digest "$1" > "$cur" || { rm -f "$cur"; return 2; }
  "$PY" - "$2" "$cur" <<'PYC'
import sys
def load(lines):
    out = {}
    for line in lines:
        line = line.rstrip("\n")
        if line:
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out
pinned = load(open(sys.argv[1]))
current = load(open(sys.argv[2]))
added   = sorted(set(current) - set(pinned))
removed = sorted(set(pinned) - set(current))
changed = sorted(p for p in set(pinned) & set(current) if pinned[p] != current[p])
if not (added or removed or changed):
    print(f"files-pin MATCH  ({len(current)} files)")
    sys.exit(0)
print(f"files-pin MISMATCH  +{len(added)} -{len(removed)} ~{len(changed)}")
for tag, paths in (("added", added), ("removed", removed), ("changed", changed)):
    for p in paths:
        print(f"  {tag:7s} {p}")
sys.exit(1)
PYC
  rc=$?
  rm -f "$cur"
  return $rc
}

[ $# -gt 0 ] || usage
while [ $# -gt 0 ]; do
  case "$1" in
    --pin)          PIN="${2:-}";          shift 2 ;;
    --files-pin)    FILES_PIN="${2:-}";    shift 2 ;;
    --write-files-pin) WRITE_FILES_PIN="${2:-}"; shift 2 ;;
    --pubkey)       PUBKEY="${2:-}";       shift 2 ;;
    --baseline-dir) BASELINE_DIR="${2:-}"; shift 2 ;;
    --out)          OUT="${2:-}";          shift 2 ;;
    --deep)         DEEP=1;                shift ;;
    -h|--help)      usage ;;
    -*)             die "unknown option: $1" ;;
    *)              [ -z "$MODEL" ] || die "more than one MODEL_DIR given"
                    MODEL="$1"; shift ;;
  esac
done

if [ -n "$WRITE_FILES_PIN" ]; then
  [ -d "$WRITE_FILES_PIN" ] || die "not a directory: $WRITE_FILES_PIN"
  files_digest "$WRITE_FILES_PIN"
  exit $?
fi

# ---- prerequisites ---------------------------------------------------------
[ -n "$MODEL" ]   || die "MODEL_DIR is required"
[ -d "$MODEL" ]   || die "not a directory: $MODEL"
[ -n "$PIN" ]     || die "--pin is required (a digest, or a file containing one)"
command -v "$WP" >/dev/null 2>&1 || die "weightprobe not found (pip install 'weightprobe>=$MIN_VERSION')"

if [ -f "$PIN" ]; then PIN_DIGEST="$(tr -d ' \t\r\n' < "$PIN")"; else PIN_DIGEST="$PIN"; fi
[[ "$PIN_DIGEST" =~ ^[0-9a-f]{64}$ ]] || die "pin is not a 64-hex-character structural hash: '$PIN_DIGEST'"

[ -z "$FILES_PIN" ] || [ -f "$FILES_PIN" ]       || die "--files-pin file not found: $FILES_PIN"
[ -z "$PUBKEY" ] || [ -f "$PUBKEY" ]             || die "--pubkey file not found: $PUBKEY"
[ -z "$BASELINE_DIR" ] || [ -d "$BASELINE_DIR" ] || die "--baseline-dir not a directory: $BASELINE_DIR"
[ "$DEEP" = 0 ] || [ -n "$BASELINE_DIR" ]        || die "--deep needs --baseline-dir (scan compares against it)"

WP_VERSION="$("$WP" --version 2>/dev/null | awk '{print $NF}')"
"$PY" - "$WP_VERSION" "$MIN_VERSION" <<'PYV' || die "weightprobe $WP_VERSION is older than $MIN_VERSION"
import sys
def v(s): return tuple(int(x) for x in s.split(".")[:3])
sys.exit(0 if v(sys.argv[1]) >= v(sys.argv[2]) else 1)
PYV

mkdir -p "$OUT" || die "cannot create output directory: $OUT"

# ---- stage runner ----------------------------------------------------------
NAMES=() STATUS=() WHY=()
run_stage() {
  local name="$1"; shift
  local log="$OUT/$name.log"
  "$@" >"$log" 2>&1
  local rc=$?
  local st
  # An uncaught Python exception also exits 1, which would read as a
  # detection. Look for the traceback so a crash is reported as a crash.
  if grep -q '^Traceback (most recent call last)' "$log"; then st=ERROR
  elif [ "$rc" -eq 0 ];                                    then st=PASS
  elif [ "$rc" -eq 1 ];                                    then st=FAIL
  else                                                          st=ERROR
  fi
  NAMES+=("$name"); STATUS+=("$st")
  WHY+=("$(grep -vE '^\s*$' "$log" | head -1 | cut -c1-90)")
  printf '  %-14s %-5s  %s\n' "$name" "$st" "${WHY[${#WHY[@]}-1]}"
}

echo "weightprobe-gate  (weightprobe $WP_VERSION)"
echo "  model:  $MODEL"
echo "  pin:    $PIN_DIGEST"
echo

# ---- fast tier -------------------------------------------------------------
run_stage inventory     "$WP" inventory "$MODEL"
run_stage verify        "$WP" verify "$MODEL" --baseline "$PIN_DIGEST"
[ -z "$FILES_PIN" ]    || run_stage files-pin files_pin_check "$MODEL" "$FILES_PIN"
run_stage payload-shape "$WP" payload-shape "$MODEL"
[ -z "$PUBKEY" ]       || run_stage verify-signed "$WP" verify-signed "$MODEL" --pubkey "$PUBKEY"
[ -z "$BASELINE_DIR" ] || run_stage diff-base     "$WP" diff-base "$MODEL" --baseline "$BASELINE_DIR"

# ---- deep tier -------------------------------------------------------------
if [ "$DEEP" = 1 ]; then
  run_stage scan     "$WP" scan "$MODEL" --baseline "$BASELINE_DIR"
  run_stage spectral "$WP" spectral "$MODEL"
fi

# ---- verdict ---------------------------------------------------------------
VERDICT=PASS
for st in "${STATUS[@]}"; do [ "$st" = PASS ] || VERDICT=BLOCK; done

# ---- AIBOM, bound to this gate run -----------------------------------------
# weightprobe emits the CycloneDX document; the gate adds what it alone
# knows: the pin it checked against, each stage's result, and the SHA-256 of
# the signed manifest. Recording that digest commits the AIBOM to one
# specific signature, so the two cannot be swapped independently. This is a
# binding by digest, not a Sigstore transparency-log entry.
run_stage aibom "$WP" aibom "$MODEL" --fast --out "$OUT/aibom.cdx.json"

STAGES_JSON="$(for i in "${!NAMES[@]}"; do printf '%s=%s\n' "${NAMES[$i]}" "${STATUS[$i]}"; done)"
if [ -f "$OUT/aibom.cdx.json" ]; then
  "$PY" - "$OUT/aibom.cdx.json" "$MODEL" "$PIN_DIGEST" "$VERDICT" "$STAGES_JSON" "$FILES_PIN" <<'PYB' || { echo "  aibom-bind     ERROR  could not annotate the AIBOM"; VERDICT=BLOCK; }
import hashlib, json, sys
from pathlib import Path
bom_path, model, pin, verdict, stages, files_pin = sys.argv[1:7]
bom = json.loads(Path(bom_path).read_text())
comp = bom["components"][0]
props = comp.setdefault("properties", [])
def prop(k, v): props.append({"name": k, "value": v})
prop("weightprobe-gate.verdict", verdict)
prop("weightprobe-gate.pinned_structural_hash", pin)
for line in stages.strip().splitlines():
    name, st = line.split("=", 1)
    prop(f"weightprobe-gate.stage.{name}", st)
if files_pin:
    prop("weightprobe-gate.files_pin_sha256",
         hashlib.sha256(Path(files_pin).read_bytes()).hexdigest())
manifest = Path(model) / "weightprobe-manifest.json"
if manifest.exists():
    prop("weightprobe-gate.signed_manifest_sha256",
         hashlib.sha256(manifest.read_bytes()).hexdigest())
Path(bom_path).write_text(json.dumps(bom, indent=2))
PYB
fi
# aibom itself may have failed; re-derive the verdict including it.
for st in "${STATUS[@]}"; do [ "$st" = PASS ] || VERDICT=BLOCK; done

# ---- report ----------------------------------------------------------------
"$PY" - "$OUT/gate-report.json" "$MODEL" "$PIN_DIGEST" "$WP_VERSION" "$VERDICT" "$STAGES_JSON" <<'PYR'
import json, sys
out, model, pin, ver, verdict, stages = sys.argv[1:7]
json.dump({
    "verdict": verdict, "model": model, "pinned_structural_hash": pin,
    "weightprobe_version": ver,
    "stages": dict(l.split("=", 1) for l in stages.strip().splitlines()),
}, open(out, "w"), indent=2)
PYR

echo
echo "  verdict: $VERDICT"
echo "  report:  $OUT/gate-report.json"
echo "  aibom:   $OUT/aibom.cdx.json"
echo "  logs:    $OUT/<stage>.log"
[ "$VERDICT" = PASS ]
