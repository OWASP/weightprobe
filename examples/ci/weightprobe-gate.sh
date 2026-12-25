#!/usr/bin/env bash
# weightprobe-gate.sh: block a model artifact from promotion unless it is
# the artifact you approved.
#
# Run it wherever a model enters your system: a PR that bumps a model
# revision, a registry promotion, a deploy pipeline. It runs the weightprobe
# checks in two tiers and writes a CycloneDX 1.6 AIBOM for the artifact.
#
#   fast tier  (always, about a minute on an 8B model, see README)
#     inventory       no executables or loader scripts beside the weights
#     verify          structural hash equals the pinned, approved one
#     files-pin       every file's SHA-256 equals the pinned list  (with --files-pin)
#     payload-shape   no adapter-shaped tensors
#     verify-signed   publisher signature is valid           (with --pubkey)
#     diff-base       no added, removed, reshaped or changed tensors, where
#                     changed means any value difference     (with --baseline-dir)
#
#   deep tier  (--deep: scan loads the model and needs MLX, i.e. Apple Silicon)
#     scan            activation drift from the pinned baseline, localised
#     spectral        numerical fingerprint of every tensor (slow: ~15 min / 8B).
#                     Calibrated on full-precision layouts: it flags clean
#                     MLX-quantised models, see README.
#
# Fail-closed: a stage that could not complete blocks the artifact exactly
# like a detection does. The report tells them apart: a stage is FAIL when
# weightprobe exits 1 (it ran and found something) and ERROR for any other
# non-zero exit (2 is weightprobe's "could not complete"). On a 0.5.0 build
# without that exit-2 boundary, an uncaught Python exception exits 1 with a
# traceback, and the gate reports that as ERROR too. A missing AIBOM blocks.
# Each run first removes the files it writes from --out, so a reused
# directory never shows the previous run's results.
#
# Exit codes:  0  every stage that ran passed
#              1  at least one stage FAILED or ERRORED: do not promote
#              2  bad invocation or missing prerequisites
#
# Usage:
#   weightprobe-gate.sh MODEL_DIR --pin PIN_FILE_OR_DIGEST
#                       [--files-pin FILES_PIN] [--pubkey PUBLISHER.pub]
#                       [--baseline-dir DIR] [--deep] [--out DIR]
#   weightprobe-gate.sh --write-files-pin MODEL_DIR > model.files
#   weightprobe-gate.sh -h | --help
#
#   --out DIR   where the stage logs, gate-report.json and aibom.cdx.json go.
#               Default: weightprobe-gate-out, in the current directory.
#
# Environment:
#   WEIGHTPROBE   the weightprobe command to run (default: weightprobe on PATH)
#   PYTHON        the Python 3.8+ interpreter for the gate's own helpers,
#                 which need only the standard library (default: python3 on
#                 PATH). It does not have to be the one weightprobe runs on.
#
# Pin an approved model once, at ingestion, and commit the result so that
# changing a pin goes through code review:
#   weightprobe hash /path/to/approved-model | awk '{print $2}' > model.pin
#   weightprobe-gate.sh --write-files-pin /path/to/approved-model > model.files
#
# model.pin is weightprobe's structural hash: it sees safetensors structure.
# model.files is the SHA-256 of every file, in any format, kept in your own
# repository. It leaves out only the top-level .cache and .git directories
# and the top-level weightprobe-manifest.json and weightprobe-manifest.sig.
# With the signature (which covers every file from 0.4.0), it is one of two
# checks that notice a changed .onnx, .gguf or .bin: the structural hash and
# payload-shape ignore them.
set -uo pipefail

MIN_VERSION="0.5.0"   # <0.5.0: spectral and diff-base need mlx (crash on Linux)
                      # <0.4.0: sign skips non-safetensors weights
                      # <0.3.0: scan crashes on quantised models

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
die()   { echo "weightprobe-gate: $*" >&2; exit 2; }

# Every value-taking option goes through this before "shift 2". A failing
# "shift 2" shifts nothing, so without it a trailing option loops forever.
# A value that looks like another option is refused too: "--out --deep"
# would otherwise drop the deep tier without a word.
need_value() {
  if [ $# -lt 2 ] || [ -z "$2" ]; then die "$1 needs a value"; fi
  case "$2" in --*) die "$1 needs a value (got the option $2)" ;; esac
}

MODEL="" PIN="" FILES_PIN="" PUBKEY="" BASELINE_DIR="" DEEP=0 OUT="weightprobe-gate-out"
WRITE_FILES_PIN=""
WP="${WEIGHTPROBE:-weightprobe}"
PY="${PYTHON:-python3}"

# SHA-256 of every file under a model directory, one "<hex>  <path>" line
# each, sorted. Skipped, at the top level of the directory only: the tool
# directories .cache and .git (a download client's .cache differs from
# machine to machine) and the signing manifest and signature, which
# verify-signed already covers and which re-signing would otherwise change.
# The same names anywhere below the top level are hashed like any other file.
# Directory symlinks are followed. Anything that cannot be listed or read,
# a dangling symlink, a symlink loop, a fifo, socket or device, or a
# directory with no files at all, is an error (exit 2), never a shorter list.
# The single definition is used both to write a pin and to check one.
files_digest() {
  "$PY" - "$1" <<'PYF'
import hashlib, os, stat, sys

root = sys.argv[1]
SKIP_TOP = {b".cache", b".git", b"weightprobe-manifest.json", b"weightprobe-manifest.sig"}
MAX_ENTRIES = 1_000_000

def fail(msg):
    sys.stderr.write(f"weightprobe-gate: files-pin: {msg}\n")
    sys.exit(2)

def show(b):
    return b.decode("utf-8", "backslashreplace")

out = []
count = 0

# Iterative, so a very deep tree is not a RecursionError. The output is
# sorted at the end, so the visiting order does not matter.
top = os.fsencode(root)
try:
    if not stat.S_ISDIR(os.stat(top).st_mode):
        fail(f"not a directory: {root}")
except OSError as err:
    fail(f"cannot read {root}: {err.strerror or err}")
stack = [(top, (), frozenset([os.path.realpath(top)]))]
while stack:
    dir_path, rel_parts, ancestors = stack.pop()
    try:
        with os.scandir(dir_path) as it:
            entries = list(it)
    except OSError as e:
        fail(f"cannot list {show(dir_path)}: {e.strerror or e}")
    for e in entries:
        count += 1
        if count > MAX_ENTRIES:
            fail(f"more than {MAX_ENTRIES} entries under {root}")
        name = e.name
        if not rel_parts and name in SKIP_TOP:
            continue
        parts = rel_parts + (name,)
        rel = b"/".join(parts)
        if b"\n" in rel or b"\r" in rel:
            fail(f"a path contains a line break and cannot be pinned: {show(rel)!r}")
        try:
            st = os.stat(e.path)
        except OSError as err:
            fail(f"cannot read {show(e.path)}: {err.strerror or err} "
                 "(a dangling symlink or a symlink loop?)")
        if stat.S_ISDIR(st.st_mode):
            real = os.path.realpath(e.path)
            if real in ancestors:
                fail(f"symlink loop at {show(e.path)}")
            stack.append((e.path, parts, ancestors | {real}))
        elif stat.S_ISREG(st.st_mode):
            h = hashlib.sha256()
            try:
                with open(e.path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
            except OSError as err:
                fail(f"cannot read {show(e.path)}: {err.strerror or err}")
            out.append((parts, h.hexdigest().encode() + b"  " + rel + b"\n"))
        else:
            fail(f"not a regular file or directory: {show(e.path)}")
if not out:
    fail(f"no files to pin under {root}")
out.sort(key=lambda x: x[0])
sys.stdout.buffer.write(b"".join(line for _, line in out))
PYF
}

# Compare the model's files against a pinned list. Exit 1 on any added,
# removed or changed file, naming each one. Exit 2 when the pin cannot be
# read or is malformed, or the model's files cannot be hashed.
files_pin_check() {
  # The heredoc is the Python program, so it occupies stdin. The current
  # digest list goes through a file. (Piping it in as well would be
  # silently discarded, and every pinned file would read as removed.)
  local cur res rc
  cur="$(mktemp)" || return 2
  res="$(mktemp)" || { rm -f "$cur"; return 2; }
  files_digest "$1" > "$cur" || { rm -f "$cur" "$res"; return 2; }
  if ! [ -s "$cur" ]; then
    echo "files-pin ERROR  $PY produced no file list for $1"
    rm -f "$cur" "$res"; return 2
  fi
  "$PY" - "$2" "$cur" > "$res" <<'PYC'
import sys

def fail(msg):
    print(f"files-pin ERROR  {msg}")
    sys.exit(2)

def load(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        fail(f"cannot read {path}: {e.strerror or e}")
    out = {}
    for n, line in enumerate(data.split(b"\n"), 1):
        line = line.rstrip(b"\r")
        if not line:
            continue
        digest, sep, rel = line.partition(b"  ")
        if not sep or not rel or len(digest) != 64 or digest.strip(b"0123456789abcdef"):
            fail(f"{path} line {n} is not '<sha256>  <path>'")
        if rel in out:
            fail(f"{path} line {n} repeats {rel.decode('utf-8', 'backslashreplace')}")
        out[rel] = digest
    return out

pinned = load(sys.argv[1])
if not pinned:
    fail(f"{sys.argv[1]} lists no files")
current = load(sys.argv[2])
added   = sorted(set(current) - set(pinned))
removed = sorted(set(pinned) - set(current))
changed = sorted(p for p in set(pinned) & set(current) if pinned[p] != current[p])
if not (added or removed or changed):
    print(f"files-pin MATCH  ({len(current)} files)")
    sys.exit(0)
print(f"files-pin MISMATCH  +{len(added)} -{len(removed)} ~{len(changed)}")
for tag, paths in (("added", added), ("removed", removed), ("changed", changed)):
    for p in paths:
        print(f"  {tag:7s} {p.decode('utf-8', 'backslashreplace')}")
sys.exit(1)
PYC
  rc=$?
  cat "$res"
  # The verdict must be stated, not just implied by an exit code: 0 needs
  # the MATCH line and 1 the MISMATCH line, or the check did not really run.
  if { [ "$rc" -eq 0 ] && ! grep -q '^files-pin MATCH  (' "$res"; } ||
     { [ "$rc" -eq 1 ] && ! grep -q '^files-pin MISMATCH  ' "$res"; }; then
    echo "files-pin ERROR  the check exited $rc without its verdict line ($PY)"
    rc=2
  fi
  rm -f "$cur" "$res"
  return $rc
}

if [ $# -eq 0 ]; then usage >&2; exit 2; fi
while [ $# -gt 0 ]; do
  case "$1" in
    --pin)             need_value "$@"; PIN="$2";             shift 2 ;;
    --files-pin)       need_value "$@"; FILES_PIN="$2";       shift 2 ;;
    --write-files-pin) need_value "$@"; WRITE_FILES_PIN="$2"; shift 2 ;;
    --pubkey)          need_value "$@"; PUBKEY="$2";          shift 2 ;;
    --baseline-dir)    need_value "$@"; BASELINE_DIR="$2";    shift 2 ;;
    --out)             need_value "$@"; OUT="$2";             shift 2 ;;
    --deep)            DEEP=1;                                shift ;;
    -h|--help)         usage; exit 0 ;;
    -*)                die "unknown option: $1" ;;
    *)                 [ -z "$MODEL" ] || die "more than one MODEL_DIR given"
                       MODEL="$1"; shift ;;
  esac
done

# The gate's own helpers (files-pin, the AIBOM binding, the report) run on
# this interpreter, in every mode. Check it before its first use. The check
# reads the version the interpreter prints, so a program that merely exits 0
# (PYTHON=/usr/bin/true) is refused rather than taken for Python.
command -v "$PY" >/dev/null || die "python interpreter not found: $PY (install python3 or set PYTHON to a Python 3 interpreter)"
PY_VERSION_OUT="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY_VERSION_RC=$?
PY_OK=0
if [ "$PY_VERSION_RC" -eq 0 ] && [[ "$PY_VERSION_OUT" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
  PY_MAJOR=$(( 10#${BASH_REMATCH[1]} )) PY_MINOR=$(( 10#${BASH_REMATCH[2]} ))
  if [ "$PY_MAJOR" -gt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -ge 8 ]; }; then PY_OK=1; fi
fi
[ "$PY_OK" = 1 ] || die "$PY is not a usable Python 3.8 or newer (exit $PY_VERSION_RC, reported '${PY_VERSION_OUT:0:40}'): set PYTHON to a Python 3 interpreter"

if [ -n "$WRITE_FILES_PIN" ]; then
  [ -z "$MODEL" ] || die "--write-files-pin takes the model directory as its value, not a second MODEL_DIR"
  [ -d "$WRITE_FILES_PIN" ] || die "not a directory: $WRITE_FILES_PIN"
  # 0 or 2 only: any failure to produce the full list is "could not complete".
  # The list is checked before it is printed: an empty list, or a line that
  # is not "<sha256>  <path>", means the helper did not do its job.
  PIN_TMP="$(mktemp)" || die "cannot create a temporary file"
  if ! files_digest "$WRITE_FILES_PIN" > "$PIN_TMP"; then rm -f "$PIN_TMP"; exit 2; fi
  if ! [ -s "$PIN_TMP" ] || LC_ALL=C grep -qvE '^[0-9a-f]{64}  .' "$PIN_TMP"; then
    rm -f "$PIN_TMP"
    die "files-pin: $PY did not produce a file list for $WRITE_FILES_PIN"
  fi
  cat "$PIN_TMP" || { rm -f "$PIN_TMP"; exit 2; }
  rm -f "$PIN_TMP"
  exit 0
fi

# ---- prerequisites ---------------------------------------------------------
[ -n "$MODEL" ]   || die "MODEL_DIR is required"
[ -d "$MODEL" ]   || die "not a directory: $MODEL"
[ -n "$PIN" ]     || die "--pin is required (a digest, or a file containing one)"
command -v "$WP" >/dev/null || die "weightprobe not found: $WP (pip install 'weightprobe>=$MIN_VERSION', or set WEIGHTPROBE)"

if [ -f "$PIN" ]; then PIN_DIGEST="$(tr -d ' \t\r\n' < "$PIN")"; else PIN_DIGEST="$PIN"; fi
[[ "$PIN_DIGEST" =~ ^[0-9a-f]{64}$ ]] || die "pin is not a 64-hex-character structural hash: '$PIN_DIGEST'"

[ -z "$FILES_PIN" ] || [ -f "$FILES_PIN" ]       || die "--files-pin file not found: $FILES_PIN"
[ -z "$PUBKEY" ] || [ -f "$PUBKEY" ]             || die "--pubkey file not found: $PUBKEY"
[ -z "$BASELINE_DIR" ] || [ -d "$BASELINE_DIR" ] || die "--baseline-dir not a directory: $BASELINE_DIR"
[ "$DEEP" = 0 ] || [ -n "$BASELINE_DIR" ]        || die "--deep needs --baseline-dir (scan compares against it)"

# ---- version floor ---------------------------------------------------------
# Only "weightprobe X.Y.Z..." is accepted. A pre-release or dev suffix is
# compared by its numeric part (0.5.1rc1 counts as 0.5.1). Anything else,
# or a non-zero exit, means the version could not be read. stderr of
# --version is left on the gate's stderr so a broken install shows why.
VERSION_RE='^weightprobe ([0-9]+)\.([0-9]+)\.([0-9]+)([^[:space:]]*)'
WP_VERSION_OUT="$("$WP" --version)"
WP_VERSION_RC=$?
if [ "$WP_VERSION_RC" -ne 0 ] || ! [[ "$WP_VERSION_OUT" =~ $VERSION_RE ]]; then
  die "could not read weightprobe --version (exit $WP_VERSION_RC, output: '${WP_VERSION_OUT:0:80}')"
fi
WP_VERSION="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.${BASH_REMATCH[3]}${BASH_REMATCH[4]}"
WP_NUM=$(( 10#${BASH_REMATCH[1]} * 1000000 + 10#${BASH_REMATCH[2]} * 1000 + 10#${BASH_REMATCH[3]} ))
IFS=. read -r MIN_A MIN_B MIN_C <<EOF
$MIN_VERSION
EOF
MIN_NUM=$(( 10#$MIN_A * 1000000 + 10#$MIN_B * 1000 + 10#$MIN_C ))
[ "$WP_NUM" -ge "$MIN_NUM" ] || die "weightprobe $WP_VERSION is older than $MIN_VERSION"

mkdir -p -- "$OUT" || die "cannot create output directory: $OUT"
# A reused output directory (a local re-run, a cached CI workspace) still
# holds the previous run's results. Remove every file this gate writes, so
# that a stage or an AIBOM that writes nothing this time cannot be mistaken
# for one that did. Other files in the directory are left alone.
GATE_FILES=(aibom.cdx.json gate-report.json)
for s in inventory verify files-pin payload-shape verify-signed diff-base scan spectral aibom; do
  GATE_FILES+=("$s.log")
done
for f in "${GATE_FILES[@]}"; do
  rm -f -- "$OUT/$f" || die "cannot remove the previous run's $OUT/$f"
  if [ -e "$OUT/$f" ] || [ -L "$OUT/$f" ]; then die "cannot remove the previous run's $OUT/$f"; fi
done

# ---- stage runner ----------------------------------------------------------
# The exit code decides a stage: 0 PASS, 1 FAIL (the check ran and found
# something), anything else ERROR (2 is weightprobe's "could not complete",
# 126 or 127 a command that could not run, 128+ a signal).
#
# One exception keeps that split true on weightprobe 0.5.0 wheels built
# before the exit-2 error boundary, which the gate cannot tell apart by
# version: an uncaught Python exception exits 1. A log with the
# interpreter's "Traceback (most recent call last):" header at column 0 that
# ends in an exception line ("ModuleNotFoundError: ...") is ERROR, not FAIL.
# A report that merely quotes such text does not end that way. Both block.
EXC_RE='^([A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*(Error|Exception|Interrupt|Exit)(: .*)?$'
NAMES=() STATUS=() WHY=()
run_stage() {
  local name="$1"; shift
  local log="$OUT/$name.log"
  "$@" >"$log" 2>&1
  local rc=$?
  local st why last
  if   [ "$rc" -eq 0 ]; then st=PASS
  elif [ "$rc" -eq 1 ]; then st=FAIL
  else                       st=ERROR
  fi
  why="$(grep -vE '^[[:space:]]*$' "$log" | head -1 | cut -c1-90)"
  [ "$st" != ERROR ] || why="(exit $rc) $why"
  if [ "$st" = FAIL ] && grep -q '^Traceback (most recent call last):$' "$log"; then
    last="$(grep -vE '^[[:space:]]*$' "$log" | tail -1)"
    if [[ "$last" =~ $EXC_RE ]]; then
      st=ERROR
      why="(exit 1, uncaught Python exception) $(printf '%s' "$last" | cut -c1-70)"
    fi
  fi
  NAMES+=("$name"); STATUS+=("$st"); WHY+=("$why")
  printf '  %-14s %-5s  %s\n' "$name" "$st" "$why"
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
# weightprobe emits the CycloneDX document. The gate adds what it alone
# knows: the pin it checked against, each stage's result, and the SHA-256 of
# the signed manifest. Recording that digest commits the AIBOM to one
# specific signature, so the two cannot be swapped independently. This is a
# binding by digest, not a Sigstore transparency-log entry.
run_stage aibom "$WP" aibom "$MODEL" --fast --out "$OUT/aibom.cdx.json"
# aibom itself may have failed. Re-derive the verdict including it, before
# the verdict is written into the AIBOM.
for st in "${STATUS[@]}"; do [ "$st" = PASS ] || VERDICT=BLOCK; done

STAGES_JSON="$(for i in "${!NAMES[@]}"; do printf '%s=%s\n' "${NAMES[$i]}" "${STATUS[$i]}"; done)"
if [ -f "$OUT/aibom.cdx.json" ]; then
  # The binding counts only if the annotation is in the file afterwards,
  # not merely because the helper exited 0.
  BIND_RC=0
  "$PY" - "$OUT/aibom.cdx.json" "$MODEL" "$PIN_DIGEST" "$VERDICT" "$STAGES_JSON" "$FILES_PIN" <<'PYB' || BIND_RC=$?
import hashlib, json, os, sys
bom_path, model, pin, verdict, stages, files_pin = sys.argv[1:7]
with open(bom_path, encoding="utf-8") as f:
    bom = json.load(f)
comp = bom["components"][0]
props = comp.setdefault("properties", [])
def prop(k, v): props.append({"name": k, "value": v})
def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
prop("weightprobe-gate.verdict", verdict)
prop("weightprobe-gate.pinned_structural_hash", pin)
for line in stages.strip().splitlines():
    name, st = line.split("=", 1)
    prop(f"weightprobe-gate.stage.{name}", st)
if files_pin:
    prop("weightprobe-gate.files_pin_sha256", sha256(files_pin))
manifest = os.path.join(model, "weightprobe-manifest.json")
try:
    digest = sha256(manifest)
except FileNotFoundError:
    digest = None
if digest is not None:
    prop("weightprobe-gate.signed_manifest_sha256", digest)
with open(bom_path, "w", encoding="utf-8") as f:
    json.dump(bom, f, indent=2)
PYB
  if [ "$BIND_RC" -ne 0 ] || ! grep -q '"weightprobe-gate.verdict"' "$OUT/aibom.cdx.json"; then
    echo "  aibom-bind     ERROR  could not annotate the AIBOM (exit $BIND_RC)"
    VERDICT=BLOCK
  fi
else
  # aibom may have exited 0 without writing the document. The gate
  # promises an AIBOM, so a missing one blocks.
  echo "  aibom-bind     ERROR  no AIBOM was written to $OUT/aibom.cdx.json"
  VERDICT=BLOCK
fi

# ---- report ----------------------------------------------------------------
# Checked by its effect too: the report must exist and carry this verdict.
# The previous run's report was removed above, so it cannot stand in.
REPORT_RC=0
"$PY" - "$OUT/gate-report.json" "$MODEL" "$PIN_DIGEST" "$WP_VERSION" "$VERDICT" "$STAGES_JSON" <<'PYR' || REPORT_RC=$?
import json, sys
out, model, pin, ver, verdict, stages = sys.argv[1:7]
with open(out, "w", encoding="utf-8") as f:
    json.dump({
        "verdict": verdict, "model": model, "pinned_structural_hash": pin,
        "weightprobe_version": ver,
        "stages": dict(l.split("=", 1) for l in stages.strip().splitlines()),
    }, f, indent=2)
PYR
if [ "$REPORT_RC" -ne 0 ] || ! grep -q "\"verdict\": \"$VERDICT\"" "$OUT/gate-report.json"; then
  echo "weightprobe-gate: could not write $OUT/gate-report.json (exit $REPORT_RC)" >&2
  exit 1
fi

echo
echo "  verdict: $VERDICT"
echo "  report:  $OUT/gate-report.json"
if [ -f "$OUT/aibom.cdx.json" ]; then echo "  aibom:   $OUT/aibom.cdx.json"; else echo "  aibom:   (not written)"; fi
echo "  logs:    $OUT/<stage>.log"
[ "$VERDICT" = PASS ]
