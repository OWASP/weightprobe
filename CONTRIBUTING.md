# Contributing to weightprobe

Thanks for helping. weightprobe is a defensive tool that people put in front of
production model pipelines, so the bar for a change is that its claims are
true and tested. This file says what that means in practice.

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs, gaps and security issues

- **Ordinary bugs and feature requests:** open a GitHub issue.
- **A vulnerability in weightprobe, or a crafted artifact that evades a
  detection mode:** do not open a public issue. Follow
  [security.md](security.md). weightprobe runs as a CI gate, so a working
  bypass is a security report even when no code is broken.
- **A blind spot that is already documented** (in a module docstring or the
  [H5\* report](tests/corpus/v0.3/h5_adversarial/H5_REPORT.md)) is fine to
  discuss in a public issue.

## Development setup

Python 3.10 or newer.

```bash
git clone https://github.com/OWASP/weightprobe.git
cd weightprobe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core modes + pytest
pip install -e ".[dev,signing]"    # + keygen / sign / verify-signed
pip install -e ".[dev,full]"       # + scan / live-probe (MLX, Apple Silicon only)
pytest
```

The end-to-end tests that load real models are skipped unless you point them
at one:

| Variable | Enables |
|---|---|
| `WEIGHTPROBE_TEST_MODELS_DIR` | `scan` and `live-probe` end-to-end on a real model directory |
| `WEIGHTPROBE_TEST_QUANT_MODEL_DIR` | `scan` on a real quantised model |

Run them if your change touches `scan` or `live-probe`.

Every pull request also runs the [tests workflow](.github/workflows/tests.yml):
the base install with no extras on Linux (Python 3.10 to 3.14) and macOS, the
`signing` extra on Linux, everything on Apple Silicon, and the built wheel.
Each job checks that it has exactly the extras it claims, and fails if a test
was skipped for an extra it installed. A change that only passes with mlx
installed fails the base-install jobs.

## What a change must include

### Every detection claim has a test

If a change says a mode catches something, a test in `tests/` must show it
catching it. If a change adds or alters a mode's verdicts, the corpus tests
(`tests/test_*_corpus.py`) must still pass their true-positive and
false-positive gates.

### Every bug fix ships with a test that failed before the fix

Write the test first, run it against the unfixed code, and confirm it fails
for the reason you expect. Say so in the pull request. A test that would have
passed against the broken code does not prove the fix.

### Every mode says what it does not catch

A new mode must document its blind spots in a "does NOT catch" section of its
module docstring. Several existing modes already have one (`mcp`,
`pickle-deep`, `deser-scan`, `spectral`, `diff-base`, `payload-shape`), and
adding one to the
modes that do not is a welcome contribution. If your change narrows or widens a
blind spot, update the docstring in the same pull request.

### New evasions go in the H5\* report

If you find a crafted input that a mode should flag and does not, and it is
not fixed in the same change, add it to
`tests/corpus/v0.3/h5_adversarial/` with a test that pins the current
behaviour, and document it in `H5_REPORT.md`. A known gap with a pinned test
is better than an unknown one.

### Absence is not the same as "could not tell"

A scanner that cannot read a file, parse a header or open an archive must
report that, not return a clean result. Do not swallow exceptions in code
whose job is to decide whether something is present. A file that fails to
parse is a finding, not an empty file.

### Every mode follows the exit-code contract

| Code | Meaning |
|---|---|
| `0` | pass: the check completed and found nothing |
| `1` | flagged or mismatch: the check completed and found something |
| `2` | could not complete: a usage error, unreadable or malformed input, a missing extra, or an internal error |
| `130` | interrupted |
| `141` | closed pipe |

A new mode, or a change to an existing one, must keep to it. A check that
could not complete must never exit `0`, and must not exit `1` either
unless it reports what it could not analyse as a named finding. Raise
`weightprobe.errors.CouldNotRead` (or another `WeightprobeError`) and let
`cli.main`, the single error boundary, turn it into one stderr line, the
JSON error document under `--json`, and exit `2`. Do not print a traceback,
call `sys.exit` from a mode, or catch an error only to return a clean
result. Defined in `src/weightprobe/errors.py`.

### Files are listed only through `weightprobe/_fs.py`

Every mode enumerates and reads files through `weightprobe._fs` (`walk`,
`list_dir`, `safetensors_files` and the `read_*` helpers). Do not use
`Path.glob`, `Path.rglob`, `Path.iterdir`, `os.walk`, `os.scandir` or
`os.listdir` in a mode. `Path.glob` and `Path.rglob` swallow
`PermissionError`, so a directory that cannot be listed looks empty, and
five modes once reported such a directory as clean. `_fs` raises
`CouldNotRead` instead, and reports dangling symlinks, symlink loops, fifos
and devices so each mode can decide what they mean for its verdict.

## Corpus samples

Samples under `tests/corpus/` are public. They must be safe to download,
open and run.

- **Attack samples are inert.** They reproduce the *shape* of an attack with a
  harmless payload, for example `echo SIMULATED_ATTACK_TEST_MARKER` in place of
  real code execution (see `tests/corpus/v0.3/pickle/generate.py`). Never
  commit live malware, working exfiltration endpoints or real credentials.
- **No working backdoored model weights.** Do not contribute trained adapters
  or weight edits that actually change a model's behaviour. Build structural
  stand-ins instead.
- **Use fictional hosts.** URLs in samples should use reserved domains such as
  `example.com` (RFC 2606).
- **Generate, don't hand-edit,** where a generator script exists, and commit the
  generator change with the samples.

After changing a mode or the corpus, regenerate the detection matrix by hand.
Nothing runs it automatically:

```bash
python tests/corpus/v0.3/generate_gauntlet_matrix.py
```

and commit the updated `data/gauntlet_matrix_v0.3.{json,md}`.

## Compatibility

- **Structural hash changes are breaking.** Anything that changes the output of
  `weightprobe hash` for an unchanged model must bump `fingerprint_kind`
  (currently `structural-v2`) and be marked **BREAKING** in the changelog,
  because users pin these digests.
- **Signing manifest changes are breaking** for the same reason. Say whether
  existing manifests must be regenerated.
- Keep CLI exit codes stable: `0` for pass, `1` for a finding or mismatch,
  `2` for could not complete (see the contract above). CI gates depend on
  them.

## Changelog

Add an entry under an `Unreleased` heading in [CHANGELOG.md](CHANGELOG.md),
following [Keep a Changelog](https://keepachangelog.com/). Describe what was
wrong and how you measured it, not only what changed. Releases follow
[Semantic Versioning](https://semver.org/).

## Cutting a release

The version number appears in three files and they must agree:
`pyproject.toml`, `CITATION.cff` and `.zenodo.json`.

`.zenodo.json` is the one that is easy to forget, and forgetting it is silent.
Zenodo resolves a release's metadata in priority order: `.zenodo.json` first,
then `CITATION.cff`, then the licence GitHub detects, then a Zenodo default.
Because `.zenodo.json` exists here, **`CITATION.cff` is ignored entirely** for
the Zenodo record. It still drives GitHub's own citation box, so the two files
have to be kept in step by hand. A stale `.zenodo.json` does not fail the
release, it just archives the wrong version number under a new DOI.

Enable the repository in Zenodo **before** creating the release. Zenodo's own
help pages do not state whether it imports releases that already existed when
the repository was enabled, and we have not tested it, so treat that as unknown.
Enabling first is safe under either answer and costs nothing, whereas enabling
afterwards may need a throwaway version bump to trigger an archive.

### Steps

1. Set the version in `pyproject.toml`, `CITATION.cff` and `.zenodo.json`,
   move the `Unreleased` CHANGELOG entries under `## [X.Y.Z] - YYYY-MM-DD`,
   and set `date-released` in `CITATION.cff` to the same date. Then check
   that they agree:

   ```bash
   python .github/scripts/ci_check.py versions vX.Y.Z
   ```

   It exits `0` when every file names the same version and date and the tag
   matches, and `1` naming the file that does not.
2. Write `RELEASE_NOTES_vX.Y.Z.md`: what a user must do before upgrading,
   then what changed and the known limits.
3. Merge to `main` with the test workflow green.
4. Dry run: start the release workflow by hand (Actions, "Release", "Run
   workflow") on `main`. It builds, checks and tests the wheel, then
   uploads to TestPyPI. Install it from there in a clean environment:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ weightprobe==X.Y.Z
   weightprobe --version
   ```

5. Tag the merge commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "weightprobe X.Y.Z"
   git push origin vX.Y.Z
   ```

   The workflow runs the same checks on the tag, fails if the tag does not
   match the three version files, and waits for a maintainer to approve the
   `pypi` environment before it uploads.
6. Create the GitHub release from the tag, with the release notes as its
   body. Zenodo archives it from there.

### One-time setup

- On PyPI and on TestPyPI, add a trusted publisher for the project:
  owner `OWASP`, repository `weightprobe`, workflow `release.yml`, and
  environment `pypi` (PyPI) or `testpypi` (TestPyPI). The workflow then
  uploads with a short-lived OIDC token, so no API token is stored in the
  repository.
- In the repository settings, create the `pypi` and `testpypi`
  environments. Give `pypi` required reviewers and limit it to `v*` tags, so
  an upload to PyPI always needs a maintainer's approval.

## Pull requests

- Keep each pull request to one change.
- Make sure `pytest` passes, and say which optional extras and end-to-end
  tests you ran.
- Say in the description which claims the change makes and which test backs
  each one.

## Sign your commits (DCO)

Every commit must carry a Developer Certificate of Origin sign-off. It
certifies that you wrote the change, or otherwise have the right to submit it
under the project's license. Read the certificate at
<https://developercertificate.org/>, then sign off with `-s`:

```bash
git commit -s -m "Fix the thing"
```

This adds a line like `Signed-off-by: Your Name <you@example.com>` to the
commit message. It must use your real name and an email address you can be
reached at. If you forgot, `git commit --amend -s` fixes the last commit, and
`git rebase --signoff main` fixes a whole branch.

## License

weightprobe is licensed under the [Apache License 2.0](LICENSE). By
submitting a contribution you agree that it is licensed under the same terms,
as section 5 of the license sets out.

Keep the [NOTICE](NOTICE) file intact. If your contribution includes
third-party code, say so in the pull request, and add any attribution its
license requires to NOTICE.
