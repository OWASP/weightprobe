# Model-artifact gate

A CI gate that refuses to promote a model unless it is the artifact you
approved: same structure, no smuggled executables, no adapter-shaped
tensors, signed by the publisher you trust. It writes a CycloneDX 1.6 AIBOM
for every artifact it checks.

| File | What it is |
|---|---|
| [`weightprobe-gate.sh`](weightprobe-gate.sh) | The gate. Portable bash; runs in any CI system |
| [`model-gate.yml`](model-gate.yml) | A GitHub Actions workflow that runs it |

## Adopt it

Install, then pin and sign the model you approve:

```bash
pip install "weightprobe[signing]==0.5.0"
mkdir -p ci .github/workflows
cp weightprobe-gate.sh ci/ && cp model-gate.yml .github/workflows/

# 1. Pin the approved model. Commit both files: changing a pin should take
#    a code review. model.pin is the structural hash; model.files is the
#    SHA-256 of every file, in any format.
weightprobe hash /path/to/approved-model | awk '{print $2}' > ci/model.pin
ci/weightprobe-gate.sh --write-files-pin /path/to/approved-model > ci/model.files

# 2. Say where the model comes from. Pin the revision to a commit SHA -- a
#    branch name lets the artifact change underneath the pin.
cat > ci/model.env <<'EOF'
MODEL_REPO=your-org/your-model
MODEL_REVISION=<40-hex commit sha>
BASELINE_REPO=your-org/your-model
BASELINE_REVISION=<commit sha of the approved baseline>
EOF

# 3. Commit the publisher's public key.
cp publisher.pub ci/publisher.pub
```

The publisher signs before publishing, and ships the manifest with the model:

```bash
weightprobe keygen --priv publisher.key --pub publisher.pub
weightprobe sign ./model --key publisher.key --publisher '{"name":"your-org"}'
# writes weightprobe-manifest.json and weightprobe-manifest.sig into ./model
```

`sign` hashes every file in the directory except its own manifest and
signature, `.DS_Store`, and the contents of `.git`, `.cache`, `__pycache__`
and `.ipynb_checkpoints`. Before 0.4.0 it signed only five file suffixes, so
an edited `.onnx`, `.gguf` or `.bin` still verified as `VALID`: that is why
the gate requires 0.5.0. Sign a clean directory. `--files-pin` is an
independent record of every file, kept in your repository.

Then run the gate anywhere:

```bash
ci/weightprobe-gate.sh ./candidate --pin ci/model.pin --files-pin ci/model.files \
    --pubkey ci/publisher.pub
echo $?   # 0 = promote, 1 = block, 2 = bad invocation
```

## What each stage catches

Measured against 21 trained architectural-backdoor adapters (three model
families, 21–264 KB) and 5 clean production models:

| Stage | Tier | Catches | Backdoors caught | False positives | Cost, 8B model |
|---|---|---|---:|---:|---:|
| `inventory` | fast | executables and loader scripts beside the weights | 0/21 † | 0/5 | 0.2 s |
| `verify` | fast | any structural change from the pinned hash | 21/21 | 0/5 | 0.2 s |
| `files-pin` | fast, needs `--files-pin` | any added, removed or changed file, in any format | 21/21 § | 0/5 § | 10 s |
| `payload-shape` | fast | adapter-shaped tensors | 21/21 | 0/5 | 0.2 s |
| `verify-signed` | fast | any signed file changed since the publisher signed it | — ‡ | — | 9 s |
| `diff-base` | fast, needs `--baseline-dir` | added, removed, reshaped or modified tensors | 21/21 | 0/5 | 40 s |
| `scan` | deep | activation drift, localised to the insertion layer | 21/21 | 0/5 | ~90 s |
| `spectral` | deep | numerical fingerprint of every tensor | 20/21 | 0/5 | ~15 min |

† `inventory` is built for the other half of the supply chain — a repo whose
weights are clean but whose `loader.py` is not. An architectural backdoor is
just another `.safetensors` file, which it allows.

‡ Not part of the backdoor corpus. In the gate's own tests it caught a
wrong publisher key, a missing signature, and a tokenizer edited after
signing — a change `verify` doesn't see, because the tokenizer isn't part of
the structural hash.

§ Any adapter adds files, so this is true by construction rather than a
measured detection rate. Its real value is what the other checks miss: in
the gate's tests it caught an edited `.onnx` that every other stage — the
signature included — passed.

Measured on a 15 GB model. `inventory`, `verify` and `payload-shape` read
only safetensors headers. `verify-signed` and the AIBOM (~10 s) hash every
file in full, and `diff-base` compares every tensor, so the fast tier is
about a minute end to end — cheap enough for every pull request. The deep
tier loads the model into memory; run it on a schedule or at ingestion.

## Where it stops working

- **`spectral` can't see a rank-1 adapter.** A 21 KB adapter scores 0.220,
  inside the clean band of 0.215–0.248, so no threshold separates it.
  `payload-shape`, `verify` and `diff-base` still catch it. Don't run
  `spectral` alone.
- **`scan` detects drift, not backdoors.** A 4-bit re-quantisation scored
  against its bf16 original reads 1.000, the same as a real insertion. Pin the
  baseline in the format you deploy.
- **The pin proves the artifact is the one you approved, not that the
  approval was right.** A backdoor that was already present when you pinned
  passes `verify`. `payload-shape`, `scan` and `spectral` are the checks that
  inspect content.
- **Only safetensors is inspected.** `files-pin` catches any change to an
  `.onnx`, `.gguf` or `.bin` file, but nothing here looks *inside* those
  formats for a backdoor — if one was present when you pinned, it passes.
  For pickled `.bin` / `.pt` weights, add `weightprobe pickle-deep`.
- **Signing is ed25519 over the OpenSSF Model Signing data model, without
  Sigstore.** There is no transparency log and no keyless identity. The gate
  binds the signature to the AIBOM by recording the signed manifest's SHA-256
  in it, so the two can't be swapped independently, but key distribution is
  yours to manage.
- **The gate is only as trustworthy as its own code.** Put `ci/` and the
  workflow under `CODEOWNERS` and branch protection: a pull request that
  edits the gate can make it pass anything.

## The AIBOM

The gate emits `gate-out/aibom.cdx.json`, a CycloneDX 1.6 document with a
`machine-learning-model` component, per-file SHA-256 hashes and weightprobe's
structural hash. It adds the gate's own results as properties:

```
weightprobe-gate.verdict                  PASS | BLOCK
weightprobe-gate.pinned_structural_hash   the pin it checked against
weightprobe-gate.stage.<name>             PASS | FAIL | ERROR, per stage
weightprobe-gate.signed_manifest_sha256   when the artifact is signed
```

## Fail-closed

A stage that crashes blocks the artifact exactly as a detection does. The
report marks it `ERROR` instead of `FAIL`, so you can tell a missing
dependency from an attack. The gate refuses weightprobe older than 0.5.0.
Before 0.4.0, `sign` skipped non-safetensors weights. Before 0.5.0,
`spectral` and `diff-base` needed mlx and crashed on Linux. Before 0.3.0,
`scan` crashed on quantised models and reported the layer after an insertion.

## Requirements

- **Fast tier:** Python 3.10+, `weightprobe[signing]>=0.5.0`. The `[signing]`
  extra is required for `verify-signed`; without it that stage errors and the
  gate blocks everything.
- **Deep tier:** Apple Silicon and `weightprobe[full]`, because `scan` runs on
  MLX. `spectral` runs on any platform from 0.5.0, and is in the deep tier
  only because it is slow. An 8B model in bf16 needs about 16 GB of memory, which standard
  hosted macOS runners don't have; use a larger or self-hosted runner.
- **Disk:** the model has to be on disk for every tier, so budget for its
  full size on the runner.
