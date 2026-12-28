# weightprobe v0.5.0

**Release date:** 2026-12-28
**Tag:** `v0.5.0`
**Install:** `pip install weightprobe==0.5.0`

> **The first release from the OWASP repository, and a fail-closed release.** A pre-release audit and a functional QA sweep of the 0.5.0 build found many ways a tampered model or archive could pass a weightprobe gate, or be scored on a measurement that was never taken. They are fixed here. A check that could not complete now says so with exit `2`, and input weightprobe did not analyse is never reported as clean.

## Action required

Read these before upgrading a CI gate. The full list, with the reasons, is
under "Action required" in [CHANGELOG.md](CHANGELOG.md).

- **Exit code `2` now means "could not complete".** Before, an error ended
  in a Python traceback with exit `1`, the same code as a detection.
  Scripts that read `1` as "error" must read `2`.
- **`diff-base` reports any value difference.** `--cosine-threshold` no
  longer acts as a tolerance. One edited value or a scaled tensor now
  prints `DIFFERENCES FOUND` and exits `1`.
- **Re-pin `hash` digests** of directories with `.safetensors` files in
  subdirectories, upper-case weight file names, or a `dtype` key in
  `config.json`. Flat directories with lowercase names keep their digest.
- **Re-sign** directories that contain a directory symlink, a nested file
  named like weightprobe's own manifest or signature, or files added after
  signing.
- **Upgrade `py7zr` to 1.1.4 or later.** Older releases read a 7z header of
  any size into memory, and `pickle-deep` now reports a 7z it cannot unpack
  as HIGH.
- **PyYAML is a new hard dependency.** Environments installed with
  `--no-deps` must add `pyyaml>=6.0`.
- **Expect `pickle-deep` to flag every TorchScript archive** as HIGH, and
  any archive that carries Python source. This is deliberate: a member of
  Python source parses as a pickle import, and no module name can be
  cleared. Scan the pickles of such an archive on their own, or accept the
  finding after review.
- **Expect new findings on input earlier versions passed**, among them
  protocol 0 and 1 pickles that import something, archives with no pickle
  stream, `.git` hooks in a model directory, dot-files, and more executable
  formats in `inventory`.

## TL;DR

- **One exit-code contract for every mode.** `0` pass, `1` flagged or
  mismatch, `2` could not complete, `130` interrupted, `141` closed pipe.
  Errors are one line on stderr, with no traceback unless
  `WEIGHTPROBE_DEBUG=1` is set. With `--json`, an error prints one JSON
  document.
- **Nothing analysed is never clean.** A directory weightprobe cannot list,
  a file it cannot parse, or an archive member it cannot scan is an error
  or a HIGH finding, never `CLEAN`, `MATCH`, `VALID` or a score of zero.
- **Signing covers what a runtime would load.** `verify-signed` reports
  files added after signing, pins symlinked layouts such as a HuggingFace
  cache snapshot, and fails on bytecode or hooks planted in directories it
  does not pin.
- **`pickle-deep` fails closed across loaders.** It scans protocols 0 to 5,
  raw and inside zip, tar, 7z, gzip, bzip2, xz and zstd, bounds members by
  the bytes actually read rather than the declared size, and bounds its own
  total work. It reports HIGH wherever a modelled loader could run bytes
  the scan did not walk.
- **`spectral` and `diff-base` run on any platform.** They no longer need
  mlx, so they work on Linux and Intel Macs.
- **Every change is tested on Linux and macOS**, on Python 3.10 to 3.14,
  with and without the optional extras, and against the built wheel.
- **Releases are built and uploaded by a workflow** with PyPI Trusted
  Publishing. No API token is stored, and each file carries a PEP 740
  attestation.

## How the defects were found

A pre-release audit of 0.5.0 found the first set (see Security in the
CHANGELOG). A functional QA sweep of the built wheel then ran 539 checks:
325 passed, 205 failed and 9 could not be determined. Every failure was
re-run by an independent reviewer who was given the method and not the
expected result, and all 205 were confirmed. They came from about 40 root
causes, each fixed with a test that failed on the previous code first. The
QA suite was then re-run on the rebuilt wheel, and every result that changed
was checked against the CHANGELOG.

`pickle-deep` took several further rounds of adversarial review, each
followed by an independent re-check of every hole it reported, until a
review of the final change found no blocking issue.

## Known limitations

These are listed in full under "Known limits" in the README. The ones most
likely to affect a gate:

- `spectral` flags clean MLX-quantised models and very small models.
- `payload-shape` misses an adapter stored under standard tensor names and
  shapes.
- `pickle-deep` flags every TorchScript archive, and sometimes flags random
  tensor storage whose bytes happen to read as a pickle. It parses pickle
  after pickle only until one fails, so a pickle placed after bytes that do
  not parse is not reached.
- `rev-trigger`'s exit code is inverted: `0` when it found a trigger.
- The signing manifest does not record whether an entry is a symlink.
- The same tensors in one file and in shards hash differently.
