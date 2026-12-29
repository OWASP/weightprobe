# Changelog

All notable changes to `weightprobe` are documented here. The project follows [Keep a Changelog](https://keepachangelog.com/) conventions and uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.5.0] - 2026-12-29

The first release from the OWASP repository. `spectral` and `diff-base` now
run on any platform, every change is tested on Linux and macOS, and releases
are uploaded to PyPI with Trusted Publishing. Every mode now follows one
exit-code contract, and the release closes many ways a tampered artifact
could pass a gate, or be scored on a measurement that was not actually
taken. They were found by a pre-release audit of this version and by a
functional QA sweep of the 0.5.0 build: 539 checks, of which 325 passed,
205 failed and 9 could not be determined. The fixes are below, and the
failures kept as documented limits are listed under "Known limits" in the
README.

### Action required

- **Scripts that read exit code `1` as "error" must read `2`.** Exit `2` now
  means the check could not complete (a usage error, unreadable or
  malformed input, a missing extra, an internal error). Exit `1` is left to
  a completed check that found something, and to `sign` refusing. Before,
  an error ended in a Python traceback with exit `1`, the same code as a
  detection.
- **Expect `pickle-deep` to flag every TorchScript archive, and any
  archive that carries Python source.** A `torch.jit.save` zip holds its
  code as `code/*.py` members, and a member whose first word is `class` or
  `import` parses as a `GLOBAL` or `INST` opcode. Every such opcode is now
  an import whatever its names, because a module of any name can be
  imported when a file of that name is on `sys.path` (`class Model(Module):`
  names the module `lass Model(Module):`, and Python imports a file of that
  name when one is there). No name or layout is cleared, so TorchScript
  archives are HIGH. Scan the pickles of such an archive on their own, or
  accept the finding after review.
- **Expect `pickle-deep` to flag a plain `pickle.dumps` of a torch tensor or
  storage, and archives of more than about 320,000 entries.**
  `torch.storage._load_from_bytes`, which such a pickle names, runs
  `torch.load` on its argument and is no longer allowed (`torch.save`
  output does not name it). Each archive entry now costs the scan budget,
  so an archive of that many entries is HIGH `pickle.scan_budget_exceeded`.
- **Upgrade `py7zr` to 1.1.4 or later.** It is the first release that
  limits a 7z header (2**23 entries, 256 MiB decoded). Releases 0.21 to
  1.1.3, which the old `py7zr>=0.21` pin allowed, read a header of any size
  into memory. With an older `py7zr`, `pickle-deep` no longer unpacks a 7z
  and reports it as HIGH `pickle.decompress_failed.7z`.
- **Re-pin `hash` digests** of directories that have `.safetensors` files
  in subdirectories, `.safetensors` or `.index.json` names in upper case, or
  a `dtype` key in `config.json`. Their digests change, because `hash` now
  sees those files and excludes `dtype` like `torch_dtype`. A flat directory
  with lowercase names and no `dtype` key keeps its digest, and
  `tests/test_hash_compat.py` pins that.
- **Re-sign with `sign`** directories that contain a directory symlink, or a
  file named `weightprobe-manifest.json` or `weightprobe-manifest.sig` below
  the top level. `sign` now pins both, so an older manifest of such a
  directory verifies `INVALID` with `unexpected` files. Also re-sign any
  directory that gained files after it was signed, and any symlinked
  directory signed by an earlier version (see Security). The manifest format
  is unchanged: a manifest of an unchanged flat directory still verifies.
- **`diff-base` reports any value difference.** A tensor is modified when
  its values are not exactly equal to the baseline's, and
  `--cosine-threshold` only labels modified tensors as above or below it. A
  model that differs from its baseline by small value changes (one edited
  value, a scaled tensor, a re-save or re-quantisation that changes values)
  used to print `MATCH` and exit `0`, and now prints `DIFFERENCES FOUND` and
  exits `1`. Scripts that used the threshold as a tolerance must handle
  that.
- **PyYAML is a new hard dependency** (`pyyaml>=6.0`). An environment
  installed with `--no-deps`, or with vendored dependencies, must add it.
  Without it, `deser-scan` flags every YAML artifact as
  `deser.could_not_parse`.
- **Expect new findings on input earlier versions passed:** archives with no
  pickle stream, protocol 0 and 1 pickles that import something, MCP
  manifests with no server, `.git` hooks and command-bearing `.git/config`
  keys in a model directory, dot-files, `inventory` HIGH findings for more
  archive and installer formats (`.xz`, `.whl` and others), launchers,
  notebooks (`.ipynb`), `.wasm`, Java `.class` files and source code such
  as `.go`, and `inventory` MEDIUM findings for pickle containers such as
  `.pt` and `.pkl`. Re-run `pickle-deep` over archives cleared by an
  earlier version.
- **`spectral` exits 2 on a directory with no tensor it can score,** such as
  an FP8-only model or a directory holding nothing but the rank-1 adapter of
  the calibration corpus, where 0.4.3 analysed no tensor and exited 0. A
  gate that reads 2 as an error blocks it. A model directory with that
  adapter beside its base weights still exits 0: the adapter's N x 1 and
  1 x N tensors are skipped, and the directory scores 0.220, the base
  model's own score.

### Security

- **`verify-signed` passed a directory with files added after signing.** It
  checked every file the manifest names, but never listed the directory, so
  a file added beside signed weights (a `loader.py`, a `start.bat`, a second
  adapter) still verified as `VALID` with exit 0. Edited and deleted files
  were caught. Any file the manifest does not name is now reported as
  `unexpected` and makes the verdict `INVALID`, using the same exclusions
  `sign` uses (`.DS_Store`, `.git`, `.cache`, `__pycache__`,
  `.ipynb_checkpoints`).
- **`sign` pinned no files on a symlinked layout, and an empty manifest
  verified.** Symlinks were skipped, and in a HuggingFace cache snapshot
  every file is a symlink into `blobs/`. `sign` wrote a manifest listing no
  files, and `verify-signed` reported `VALID` however the weights behind the
  links were changed. A symlink to a regular file is now pinned under the
  link's name, with the hash of the file it points to. `sign` refuses to write
  a manifest that pins nothing, and `verify-signed` reports a manifest with
  no files as `INVALID` (`manifest_pins_no_files`). The AI BOM's file
  inventory, which uses the same listing, also covers symlinked layouts now.
- **`verify-signed` reported `VALID` while planted bytecode ran in place of a
  pinned source file.** `sign` deliberately does not pin `.git`, `.cache`,
  `__pycache__` or `.ipynb_checkpoints`, because that content changes whenever
  a model is used and pinning it would fail a model that is merely in use. The
  defect was that `verify-signed` applied the same exclusion, so a file added
  there was not merely unpinned, it was outside the comparison the fix above
  introduced. `__pycache__` is not inert: CPython runs a cached `.pyc` whose
  header records the source's mtime and size without recompiling, so bytecode
  planted beside a pinned `.py` executes instead of it. Any repository loaded
  with `trust_remote_code=True` ships exactly that kind of `.py`, and the
  substitution was reproduced end to end against a `VALID` verdict.
  `verify-signed` now fails on content a runtime would execute in those
  directories (`.pyc`, `.pyo`, `.so`, `.dylib`, `.dll`, `.pyd`, and anything
  under `.git/hooks/`), reporting it as `unpinned_executable`. Inert content
  there still does not fail a model, but it is now listed in a new
  `unpinned_paths` diagnostic and printed by the CLI even when the verdict is
  `VALID`, so no verdict is given on part of a directory without saying it was
  skipped. This fix leaves the set `sign` pins as it was. The QA fixes
  below change it for directory symlinks and nested manifest names (see
  Action required).
- **`pickle-deep` could be made to report a malicious archive as clean.**
  Whether an archive member was too large to scan was decided from the size
  the archive declared (`ZipInfo.file_size`, `TarInfo.size`), both of which
  come from attacker-controlled headers. Inflating a zip member's
  central-directory size past the 256 MiB cap made the member be skipped,
  with no finding of any kind, while its real bytes still read back intact
  for a loader: a four-byte edit turned a HIGH finding into exit 0. Members
  are now bounded by the bytes actually read, so no declared size is trusted,
  and a member that genuinely cannot be scanned is reported as HIGH
  `pickle.archive_member_unscanned` naming the member. This is the class
  picklescan was patched for in CVE-2025-10156, CVE-2025-1944 and
  CVE-2025-1945, where a zip inconsistency makes the scanner return nothing
  while PyTorch still loads the file.
- **An archive `pickle-deep` could not read passed a gate.**
  `pickle.decompress_failed.*` was `LOW`, and the CLI's default `--severity`
  floor is `HIGH`, so an unreadable archive printed `CLEAN-at-floor` and
  exited 0. It is now `HIGH`. A check that could not read its input is not a
  clean result, which this project's security policy treats as a
  vulnerability in its own right.
- **`scan` ran unmasked rather than saying it could not build its masks.**
  The attention-mask construction sat inside `except Exception: pass`, so on
  any failure the forward pass ran unmasked and every suspicion score was
  reported against thresholds calibrated on masked activations, with nothing
  in the output saying so. It now raises `MaskConstructionUnavailable`. On the
  current mlx_lm the constructor resolves, so this path was dormant and no
  previously published `scan` number is affected.
- The `verify-signed` added-file and `sign` symlink defects were found while
  checking this release's CI gate example. The bytecode, archive-size,
  unreadable-archive and `scan` mask defects came from a pre-release audit
  of 0.5.0 using the maintainer's sink-to-source harness. Each has tests that
  were confirmed to fail on the previous code first, and each was
  re-verified by an independent reviewer given the method but not the
  expected result.

### Security: fixes from the pre-release QA sweep

Each fix below has a test that failed on the previous code for the reason
it names, and each fix was reviewed independently before it was committed.

- **A check that could not complete looked like a detection, or passed.**
  Every error ended in a Python traceback with exit `1`, the code of a
  finding, so a gate could not tell a crash from a detection. Five modes
  reported a directory they could not list as clean, because `Path.glob`
  and `Path.rglob` swallow `PermissionError`. `cli.main` is now the single
  error boundary (see Changed), and every mode lists files through
  `weightprobe._fs`, which raises `CouldNotRead` for a directory or file it
  cannot read instead of treating it as empty.
- **`hash` and `verify` did not see weight files in subdirectories or with
  uppercase names.** An adapter added as `sub/adapter.safetensors` or
  `ADAPTER.SAFETENSORS` left the digest unchanged, and `verify` printed
  `MATCH`. Both now find `.safetensors` files and adapters at any depth and
  in any case. `verify` refuses (exit `2`) a target or baseline with no
  tensors instead of matching two weightless directories, reads a 64-hex
  `--baseline` as a digest in either case (an uppercase digest used to
  mismatch, and a directory of that name could shadow it), and reports a
  shard-index-only change. An unreadable or unparseable `config.json` or
  shard index is an error, where it used to be hashed as its exception
  text, which carried the absolute path. `config.json` is read as UTF-8
  under every locale.
- **`inventory` skipped dot-files and matched names by case.** A
  `.loader.py` or `.payload/stealer.exe` passed. Every file is now
  classified, case-insensitively, and a file is HIGH whatever its name when
  it has an executable mode bit or starts with `#!`, ELF, Mach-O or PE
  magic. Dangling symlinks, symlink loops, fifos and files it cannot open
  are HIGH. Inside `.git`, only data git never executes is skipped: hooks
  and a `.git/config` that sets a command-bearing key (`core.fsmonitor`,
  `core.hooksPath`, filters, credential helpers and others) are HIGH. A
  directory it cannot list, or one with nothing to classify, exits `2`.
- **`inventory` rated more executable formats LOW.** Archives and
  installers (`.xz`, `.bz2`, `.zst`, `.whl`, `.pyz`, `.egg`, `.cab`),
  launchers (`.command`, `.app`, `.hta`, `.lnk`, `.url`, `.reg`, `.psd1` and
  others), `.wasm`, notebooks (`.ipynb`), compiled Java classes (`.class`)
  and source code (`.go`, `.java`, `.kt`, `.swift`, `.cs`, `.tsx`, `.jsx`)
  are now HIGH. Pickle
  containers (`.pt`, `.pth`, `.pkl`, `.pickle`, `.ckpt`, `.joblib`) are now
  MEDIUM, with a pointer to `pickle-deep`, where they were LOW. The
  conventional names `pytorch_model*.bin` and `adapter_model.bin` stay
  allowed.
- **`diff-base` passed small value edits.** A tensor whose cosine distance
  stayed under `--cosine-threshold` (default `1e-4`) was not counted as
  modified, so one changed value, a tensor scaled by a constant, or a
  rewrite hidden behind one NaN printed `MATCH` and exited `0`. A tensor is
  now modified when any value differs, compared exactly and across dtypes,
  and the threshold only labels it. A tensor name stored in more than one
  file is reported, and two directories with no `.safetensors` file exit
  `2` instead of matching.
- **`spectral` and `payload-shape` scored input they could not read.** A
  NaN or Inf in an adapter matrix hid it from `spectral`, which now lists
  the tensor as *could not analyse* and exits `1`. `payload-shape` scored
  truncated, overlapping and unknown-dtype files as clean (`0.000`), and now
  validates every header and exits `2` naming the file. All three tensor
  modes read `.safetensors` files at any depth and in any case.
- **`pickle-deep` missed protocol 0 and 1 pickles.** They have no header
  byte, so a `GLOBAL` import of `os.system` at protocol 0 was `CLEAN` with
  exit `0`. Every protocol from 0 to 5 is now scanned, raw and in any
  container, with argument spellings read the way `pickle.load` reads them,
  so a spelling `pickletools` rejects can no longer hide an import. Input
  that was not scanned is now HIGH instead of clean: an unrecognised format
  (`pickle.unrecognised_input`), an empty archive (`pickle.archive_empty`),
  an archive with no pickle stream (`pickle.archive_no_pickle`), a stream
  that does not parse, a corrupt compressed stream (which used to end in a
  traceback), a truncated archive member that imports something, and
  nesting past the depth cap (`pickle.recursion_cap`, which was MEDIUM and
  passed the default floor). A gzip, bzip2 or xz layer that decompresses to
  more than 1024 MB is HIGH `pickle.stream_over_cap`, a memory bound that
  also flags a benign single stream of that size. A tar whose header is also
  a pickle that imports something is scanned, and a `BINGET` that resolved
  to the wrong memo entry is fixed.
- **`pickle-deep` blocked ordinary PyTorch files over 256 MiB.** The 256
  MiB member cap was also applied to each archive as a whole, so a
  `torch.save` zip of 270 MiB whose every member was under the cap was HIGH
  `pickle.decompress_failed.zip` with nothing scanned, while a 240 MiB one
  was clean. For tar the same check came first, so
  `pickle.archive_member_unscanned` could never fire for a tar member. The
  cap now applies to each member only. A zip, tar or 7z file is read from
  disk member by member and never loaded whole: scanning a 600 MiB
  `torch.save` zip or tar peaked at about 45 MiB of memory, about the same
  as a 60 MiB one (the previous code peaked at 641 MiB on the 600 MiB
  files). One member at a time is held in memory, once: a member read up
  to the 256 MiB cap peaked at about 300 MiB, zip or tar. A member whose
  content shows it is tensor storage is skipped and is not a finding. A
  member that is not a container is parsed as it is read, pickle after
  pickle until one fails, under the cap and over it, keeping nothing, so
  the same bytes get the same answer. It is storage when its first pickle
  fails to parse before reaching a STOP or naming an import, and a pickle
  placed after such bytes is not scanned, since every modelled loader
  fails at the same place. The name of a member can make it a pickle,
  never storage. Storage is
  read to its end in 1 MiB pieces and discarded, so a bad CRC-32 or a
  broken deflate stream inside it is still HIGH
  `pickle.decompress_failed.zip` (this cost 0.07 s more on a 600 MiB zip in
  the page cache, 0.22 s in all). It is counted in the new
  `n_members_skipped_storage` field (`storage members skipped` in text
  output) and logged as `<member>=storage` in `layers_walked`. A member over
  the cap that is a container is still HIGH
  `pickle.archive_member_unscanned`. An archive whose only oversize member
  is tensor storage next to a pickle is now clean, where it was HIGH. On
  15,000 fixed-seed random 3 MiB members of uint8, fp16 and fp32 data, at
  the default cap and with it lowered to 1 MiB, none was reported. A
  member of random uint8 data is HIGH when its first two bytes are a
  pickle protocol header, `80 02` to `80 05` (1 in 65,536 for each, 4 in
  65,536 in all): it is taken as a pickle, and its parse fails (994 of
  1,000 such members were HIGH). The rate depends on where the random
  bytes sit: on small zips of one import-free `data.pkl` and one random
  member of 1.5 KB to 1 MB, 16 of 45,000 were HIGH over 3 seeds (the gzip
  magic, `80 0N`, a random `FRAME` since fixed, and the pickle view of the
  zip file itself, which reads the first KB of the member).
- **`pickle-deep` used memory in proportion to the number of archive
  entries.** zipfile and tarfile keep a record of every entry, so a 374 MB
  zip of 4 million empty members used 2.7 GB and came back clean. An archive
  of more than 1,000,000 entries is now HIGH
  `pickle.archive_too_many_members` and is not unpacked further, and a zip
  whose central directory is over 256 MiB is HIGH
  `pickle.archive_directory_over_cap`. A zip's entries are counted from its
  central directory before zipfile reads it, so the 4 million member zip
  now peaks at 41 MiB and takes about 0.5 s. A tar's headers are read one at a
  time and not kept, so a tar at the cap peaks at 41 MiB. At the cap a zip
  peaks at 606 MiB, the memory zipfile needs for 1,000,000 entries. A
  `torch.save` zip has one entry per tensor storage, so a checkpoint holds
  tens of thousands at most. `layers_walked` lists the first 1,000 layers,
  and the new `n_layers_not_listed` field counts the rest.
- **`pickle-deep` kept one finding per unsafe opcode, without a limit.** A
  zip holding a 21 KB stream of 400,000 canary `GLOBAL` imports used
  594 MiB and wrote 145 MB of JSON. A stream now lists at most 100 findings
  and a scan at most 1,000, plus the first finding of every other rule, so
  repeats of one rule never hide a different one. Pickle memoizes a repeated
  import, so a stream that names more than 100 is built to repeat them. The
  rest are counted in the new `n_findings_not_listed` and
  `findings_not_listed` (by rule id) fields and on a `findings not listed`
  line. `n_findings`, the severity and the exit code are what they would be
  with every finding listed. The same zip now peaks at 58 MiB and writes
  36 KB of JSON.
- **`pickle-deep` scanned only the first pickle of a file or member read
  whole.** A loader that calls `pickle.load` again runs the next pickle,
  so an inert pickle followed by an import was clean: an archive member
  under the member cap, and a raw file. The same member padded past the
  cap was HIGH, so a smaller file got the cleaner verdict. The bytes after
  a `STOP` are now parsed as the next pickle, until one fails. A parse that
  fails without naming an import ends the walk without a finding, which is
  where raw storage bytes begin in torch's legacy format. The pickles after
  the first are parsed within the 4 MiB work budget, and where it runs out
  the stream is HIGH `pickle.archive_member_unscanned`, or the new
  `pickle.stream_unscanned` for an input or a gzip, bzip2, xz or zstd
  layer, whatever the bytes the budget cut, at the end of the stream too. On 15,000 fixed-seed random
  3 MiB members of uint8, fp16 and fp32 data, at the default cap and with
  the cap lowered to 1 MiB, none was HIGH. A torch legacy file can be
  HIGH where it was clean: its raw storage begins with an 8-byte element
  count, and when the first byte of that count is `c` or `i` (`GLOBAL` or
  `INST`) and the bytes after it read as UTF-8, as zeros do, a loader that
  calls `pickle.load` again there would import a module, so the scan
  reports it. Of 2,000 legacy-layout files (500 each of zero, random
  uint8, fp16 and fp32 storage), 1 zero-storage file was HIGH for this
  reason (count bytes `69 71 0b`), and 1 of 12,000 over 6 other seeds.
  The module name it reads holds NUL bytes, which CPython hands to the
  finders on `sys.meta_path` before it fails, so it stays an import.
- **`pickle-deep` did not scan a member over the cap that may be a
  pickle.** `pickle.dumps(1, protocol=2)`, the canary, then 300 MiB of
  zeros gave only `pickle.archive_member_unscanned`. Every member that is
  not a container is now parsed as it is read, under the cap as over it,
  so the import is reported and a benign member is clean.
- **`pickle-deep` skipped tar entries of a type tarfile does not know.**
  `tarfile.extractfile` reads an entry of type `Z` as a regular file, but
  only regular files were scanned, so the canary beside a benign member was
  clean, and on its own gave `pickle.archive_empty`. Every entry tarfile
  returns data for is now scanned. Directories, links, devices and FIFOs
  are counted in the new `n_members_not_data` field and logged in
  `layers_walked`, in zip and 7z archives too. A 7z link is not followed.
- **`pickle-deep` took a v7 tar for a pickle.** A tar with no ustar magic
  whose first member is `data.pkl` parses as a harmless pickle, so its
  members were never examined. A tar is now recognised by its header
  checksum as well, and containers are recognised before pickles.
- **`pickle-deep` read only one view of a file that is two containers.** A
  gzip stream of a benign pickle that is also a plain tar holding the
  canary was clean. Every
  container a file is valid as is now walked: each is a format a loader can
  read it as, so each finding names what that loader would run, and a file
  whose views all scan clean runs nothing in any of them. Tars are now
  opened as plain tars (`"r:"`): `"r:*"` tries the compressions first, so on
  Python 3.14 a zstd stream that is also a plain tar was read as the zstd
  stream, and the tail check then compared an offset in the decompressed
  stream with the raw file. On 3.14 a zstd layer is now decompressed
  (`compression.zstd`). Elsewhere it is HIGH `pickle.decompress_failed.zstd`
  instead of `pickle.unrecognised_input`. Every file is also walked as a
  pickle, so a container view never pre-empts the pickle view: a zstd
  skippable frame that is also a pickle naming the canary was clean on
  3.14, because only the zstd stream was read.
- **`pickle-deep` cleared parses that disagreed with a loader.** The scan
  now reports clean only when it has walked every byte that the C or the
  pure-Python unpickler, or an archive reader, could run. What changed:
  - A line argument cut by the work budget was cleared when the cut-off
    line "would fail anyway". The reviewers found cut lines that rule
    cleared and a loader ran past. Any budget cut is HIGH, also one in the
    last line of the stream, which the cut reads to the end, so that no
    bytes were left to count.
  - A `FRAME` that runs past the `STOP` of its pickle sends the
    pure-Python unpickler's next load to the end of the frame and the C
    unpickler's to the byte after the `STOP`, and the scan followed only
    the second. It is now HIGH `pickle.opcode.frame_past_stop` when bytes
    follow the frame. `pickle.dumps` never writes one: none in 396
    pickles and dump sequences at protocols 4 and 5 from both picklers,
    on 3.10, 3.12 and 3.14.
  - `strtol` and `strtod` skip locale white space, so on macOS the C
    unpickler reads `I\xa01` as 1 and runs on. A numeric line is now
    accepted when it parses with the bytes 09 to 0d, 20, 85 and a0
    stripped from its ends, whatever the locale the scan runs in.
  - A `GLOBAL`, `INST` or `STACK_GLOBAL` whose name is not an identifier
    was dropped, but the unpickler imports the module before it looks the
    name up. Every import opcode is now a finding, whatever its names.
    This flags archive members of Python source whose first word is
    `class` or `import` (the `code/` members of a TorchScript zip).
  - The pure-Python unpickler reads a line the stream ends inside, less
    its last byte, so a `GLOBAL` whose name line was cut still imports its
    module. It was a parse failure. It is now read as that unpickler
    reads it.
  - A zip behind a prefix (a pickle, a tar, any bytes), which zipfile
    opens, was read only as the prefix. It is now walked as a zip too, and
    so is an archive member that ends with a zip. `torch.load` does not
    open one: it checks for a local header in the first 4 bytes. A
    ZIP64-ended zip at the end of a member over 64 KiB was missed on
    Python 3.10 and 3.14, whose zipfile seeks to the ZIP64 record by its
    offset in the file, which the scan's 64 KiB tail did not hold at its
    place. The tail is now read at its offsets in the member. When
    zipfile raises while it looks for such a zip, the file is HIGH
    `pickle.decompress_failed.zip`: the zipfile of another Python version,
    or another zip reader, may open it.
  - A `FRAME` that ends inside an opcode's argument sends the C unpickler
    over a `BytesIO` (as `torch.load` reads `data.pkl`) to the bytes after
    the frame for the rest of the argument, so it ran opcodes the scan did
    not see. An opcode that runs past the end of its frame, and a frame
    that starts inside another and ends past it, are now HIGH
    `pickle.opcode.frame_cut`, and so is a parse that fails while a
    frame is open, reading past its end, in any pickle of a sequence or
    view. `pickle.dumps` never writes either.
  - Both unpicklers keep their memo from one `load()` to the next, so a
    loader that calls `load()` again on one `Unpickler` fetched an earlier
    pickle's names with `GET`, and the scan took the key as never stored.
    The pickles after the first are now parsed with a fresh `Unpickler`'s
    memo and a reused one's at once, and what either imports is reported.
  - An `INT` of more than 4300 digits stopped the parse, as `int()`
    refuses it by default, and the canary after it was cleared, where a
    loader with the limit off (`PYTHONINTMAXSTRDIGITS=0`, or Python 3.10.0
    to 3.10.6) ran it. Numbers are now checked by their syntax and never
    converted, and a `STRING`'s escapes are decoded with warnings ignored,
    so neither the digit limit nor `-W error` in the scanner changes the
    verdict. An `INT` line with a leading zero, such as `010`, is read as
    octal (8) by the C unpickler before Python 3.14, refused by the
    pure-Python one and read as 10 by 3.14, and the scan read 10. Where
    the scan needs its value (a count in torch's legacy layout), it is now
    HIGH `pickle.legacy_layout_unscanned`.
  - Two 7z entries with one name, or with names a file system takes for
    one (case, including Unicode case pairs that APFS folds and older
    Python does not, Unicode composition, path form, or a path through a
    symlinked directory), are extracted by py7zr to one file, so only one
    was scanned, and with the benign one last the canary was clean. Each 7z
    entry is now written by py7zr into a writer of its own, in archive
    order, so no archive name reaches the file system and every entry is
    scanned. A 7z entry py7zr reads as a link, or whose attributes have
    a reparse point bit or a unix link mode, is HIGH
    `pickle.archive_link_entry`. A 7z directory entry with a data stream,
    which py7zr drops and bsdtar writes as a file, an entry whose unix
    mode and Windows attributes disagree about its type, and an entry of
    a unix type other than a file or a directory (a FIFO, a device), are
    HIGH `pickle.archive_entry_type_conflict`. zip and tar entries are
    read from the archive in order, so every entry of a repeated name is
    scanned. torch's legacy tar loader
    reads its members by name, and a member of one of its names
    (`sys_info`, `pickle`, `storages`, `tensors`) that is a hard or
    symbolic link was never walked. Such a link is now HIGH
    `pickle.legacy_layout_unscanned`.
  - An object `.npy` in an `.npz`, which `np.load(allow_pickle=True)`
    unpickles after its header, was taken for storage, since its first
    byte fails both unpicklers. A file or member that starts with the
    `.npy` magic is now read as `np.load` reads it: when its dtype may hold
    objects, the bytes after the header are walked as a pickle, and a
    header that cannot be read, or is longer than numpy's default cap of
    10,000 bytes, is HIGH `pickle.npy_header_unparsed` and is never
    evaluated (a header of 200,000 terms crashed Python 3.10's
    `ast.literal_eval`). Any other `.npy` is storage only when its dtype
    holds no object and its data is exactly shape times item size bytes,
    and is otherwise HIGH `pickle.npy_not_storage`. An `.npz` of a benign
    object array, which was HIGH `pickle.archive_no_pickle`, is now clean,
    and so are an `.npy` and an `.npz` of plain arrays.
  - `torch.load` of a legacy tar reads `storages` and `tensors` as pickles
    and raw bytes by recorded sizes, and a pickle after the raw bytes,
    which `torch.load` runs, was not reached. Those members are now also
    walked in that layout, and bytes left after it, or a value it needs
    that the scan cannot read, are HIGH `pickle.legacy_layout_unscanned`.
  - `torch.storage._load_from_bytes` was on the allow-list, and it runs
    `torch.load` on its argument, so a pickle could hide a second one
    there. It is removed. No other allowed callable deserialises or loads
    its argument. `_codecs.encode` and `bytes` given a str and an encoding
    import `encodings.<name>` for a codec not loaded yet.
  - The leading pickles of a tar were parsed only up to the member cap,
    and a skipped long argument was not counted, so a lead that skipped
    past 256 MiB was clean without a finding. The pickle view of a file
    now has no clamp: long arguments are skipped by a seek, bounded by the
    end of the file.
  - The model of the stack now fails where both unpicklers fail (an opcode
    that pops more than there is above the topmost mark), and counts what
    `REDUCE` and its kind return as a possible string.
- **`pickle-deep` had no bound on its total work.** A 165 KB zip of 20
  members of inert pickles took 160 s, and a 65 KB tar.xz of tars of
  4,000,000 one-byte members in all took 144 s on Python 3.10. One budget
  of 16,000,000 opcodes now covers the whole scan, each archive entry
  costs it 50 (a 7z entry 120 more, charged from the 7z header before
  anything is extracted), and past it the scan stops, HIGH
  `pickle.scan_budget_exceeded`. A scan of nothing but opcodes stops after
  10 to 12 s on 3.12 and 16 to 18 s on 3.10 here (up to 21 s and 29 s in
  a blind re-measurement), and the tar.xz stops after 13.6 s on 3.10 and 8.0 s on
  3.12. A zip or tar of 600 MiB in the `torch.save` layout parses 21 or 22
  opcodes, and no file of the test corpus more than 127. A benign pickle of
  more than 16,000,000 opcodes, or an archive of more than about 320,000
  entries (a 7z of more than about 94,000), is HIGH for that reason. A 7z
  of 100,000 empty entries took 62 s on 3.10 and was clean before its
  entries were charged, and stops after 6.5 s now. One of 990,000 stops
  after 3.6 s. Below the budget the time grows with what py7zr extracts:
  93,000 one-byte entries take 20 to 25 s.
- **`pickle-deep` held a decompressed layer in memory.** A 40 KB zstd
  stream of 1.25 GiB peaked at 3.1 GiB, and a gzip one at 2.0 GiB, before
  the 1 GiB stream cap stopped them. A gzip, bzip2, xz or zstd layer is now
  decompressed to a temporary file in 1 MiB pieces, and both peak at under
  50 MiB.
- **`pickle-deep` let py7zr read a 7z header of any size.** py7zr limits
  an encoded header and the entry count, but reads a header that is not
  encoded into memory whatever its size. A 7z whose header is over 256 MiB
  is now HIGH `pickle.archive_directory_over_cap` before py7zr reads it.
  py7zr's extraction holds memory of its own: a 7z of one 1.5 GiB member
  peaked at about 550 MiB.
- **`pickle-deep` held the entry records of every nested zip.** The
  1,000,000-entry cap applied to each zip, and zipfile keeps a record of
  every entry of every open zip, so five zips nested in a 95 MB file peaked
  at 2.7 GB. The cap now counts the entries of all zips open at once, and
  the same file peaks at 699 MiB.
- **`pickle-deep` missed members after a tar header that does not parse.**
  tarfile stops without an error at a bad header checksum after the first
  header, so the members after it were never seen and the archive could be
  clean. A tar that goes on with data past the point where tarfile stopped,
  a bad header or data after the end of the archive, is now HIGH
  `pickle.decompress_failed.tar`.
- **`pickle-deep` counted `STACK_GLOBAL` over fewer than two stack items as
  a pickle.** The unpickler fails there before importing anything, so it is
  now a parse failure, as a `STOP` over an empty stack is. This changes a
  verdict from HIGH to clean: an archive member of tensor data that opened
  with bytes `93 2e` was HIGH `pickle.opcode.stack_global_unsafe`, and is
  now tensor storage, not a finding. A member with a pickle name, or a
  whole input, with the same bytes is still HIGH (a parse error, or input
  that is not a pickle).
- **`pickle-deep` flagged benign values pickled at protocols 0 to 2.** At
  those protocols `pickle.dumps` writes the Python 2 names
  `__builtin__.bytes`, `__builtin__.bytearray`, `__builtin__.complex`,
  `__builtin__.xrange` and `__builtin__.slice`, and `_codecs.encode` to
  rebuild a `bytes` value, and `torch.save` writes protocol 2 by default.
  All of them were HIGH `pickle.opcode.global_unsafe`. The allow-list now
  holds the `__builtin__` name of each builtin it already allowed under
  `builtins` (`xrange` for `range`), and `_codecs.encode`, and nothing else.
  `__builtin__.eval`, `__builtin__.getattr` and `_codecs.decode` are still
  HIGH.
- **`mcp` allow-listed lookalike hosts.** `evilgithub.com`,
  `github.com.collector.example` and similar hosts matched the allow-list,
  so a network call to them was not reported. Hosts are now compared after
  URL parsing, as the entry or a subdomain of it. Python import aliases are
  resolved, local Python modules are followed, a Bcc set as a message header
  is detected, and a conditional import can no longer hide a builtin
  `eval` or `exec`. A directory with several manifest names has every one
  scanned, where the others were ignored, a manifest with no server is HIGH
  `mcp.A.no_servers` (it exited `0`), and implementation files that do not
  parse or cannot be read are HIGH instead of LOW.
- **`deser-scan` reported input it had not analysed as clean.** An empty
  or truncated artifact printed `CLEAN` with exit `0`, some malformed YAML
  ended in an internal error, and YAML was parsed only when the optional
  PyYAML happened to be installed. An artifact that does not parse, an
  empty one and a pickle given to it are now HIGH (`deser.could_not_parse`, `deser.empty_artifact`,
  `deser.pickle_file`), PyYAML is a dependency, `!!python/` tags are HIGH,
  `module:attr` class references are checked like dotted ones, and
  references to `torch.load`, `pandas.read_pickle` and similar loaders are
  flagged (`deser.load_or_exec_sink`). Embedded pickles are found in more
  base64 forms. A walk stops after 1,000,000 nodes with HIGH
  `deser.node_budget_exceeded`, so an alias bomb finishes quickly.
- **Signing gaps around symlinks, missing files and key writes.**
  `verify-signed` reported `VALID` for files added through a directory
  symlink, because `sign` and `verify-signed` did not look below one, and
  for a directory it could not list. Both now follow directory symlinks and
  pin the files below them by link path, and an unlistable directory, a
  dangling symlink, a symlink loop or a special file makes the verdict
  `INVALID`. A missing or malformed manifest or signature is `INVALID` with
  a named issue, where it ended in a traceback. `sign` refuses (exit `1`) a
  directory holding entries it cannot pin, and a manifest or signature name
  that is already a symlink, and writes both files by atomic rename.
  `keygen` wrote the private key with the default file mode and silently
  replaced existing key files. It now writes it with mode `0600` and refuses
  an existing file unless given the new `--force`.
- **`aibom` wrote invalid or empty BOMs.** Two files could share a
  `bom-ref`, which made the document schema-invalid, and a directory with no
  files, or one it could not list, gave an empty BOM with exit `0`. Refs are
  now unique (`file:<relative path>`), each tensor record names its source
  file only when that is unambiguous, vulnerability records use each mode's
  own flag threshold with no cap on their number, and an empty or unlistable
  directory exits `2`.
- **`scan` measured the bare model instead of the one it was given.** An
  adapter file without a usable meta file, or with a `target_layer` outside
  the model, was not applied, and the bare model's score was reported as a
  pass. `scan` now exits `2` for an adapter it cannot apply, a second
  adapter file, or a baseline of another shape. `scan` and `live-probe`
  refuse a fifo, socket or device at the top level of a model directory
  before the model loader opens it, since the loader would block on it.
- **`live-probe` could not run from the wheel.** It imported a module that
  the package does not ship, so `build-baseline` and `score` failed on every
  install. It now uses `scan`'s activation capture, takes one `--threshold`,
  checks that a baseline matches the model's layer count and hidden size,
  refuses a damaged or oversized baseline file, and refuses a model
  directory that holds an adapter file.
- **`rev-trigger` hid metadata it could not read.** An
  `adapter_config.json` that did not parse was skipped without a word, and
  one that could not be opened ended in a traceback. Both are now listed by
  name and reason. A directory that cannot be listed exits `2`. The inverted exit code is unchanged (see the README's Known
  limits).
- **The CI gate example told errors and detections apart by grepping for a
  traceback.** `examples/ci/weightprobe-gate.sh` now takes a stage's status
  from the exit code (`2`, or any code other than `0` and `1`, is `ERROR`),
  still recognises an uncaught Python exception that exits `1` as `ERROR`,
  blocks on a missing AIBOM, clears a reused output directory before a run,
  pins `sub/weightprobe-manifest.json` and other nested names in
  `files-pin`, no longer hangs on an option given last without a value, and
  checks that `$PYTHON` really is Python 3.8 or newer.

### Changed

- weightprobe is now an OWASP project and lives at
  https://github.com/OWASP/weightprobe. The previous repository,
  github.com/bdas-sec/weightprobe, is archived. This is the first release
  from the OWASP repository.
- `security.md` now opens with the OWASP Foundation standard security
  notice, followed by the weightprobe reporting details.
- The Zenodo record for 0.4.3 was withdrawn, and the project is archived
  under a new DOI from 0.5.0. The DOI badge, README citation and
  `CITATION.cff` `doi` field added after 0.4.3 were removed with it.
- The README is rewritten for the current state: what changed in 0.4.x and
  0.5.0, the twelve modes, the exit-code rule and its exceptions, and usage
  examples regenerated from real runs. It previously described 0.3.0, and its
  `hash`, `verify` and `inventory` examples no longer matched the output. The
  PyPI description now lists all twelve modes, including `deser-scan`.
- CLI output, finding reasons and `--help` text no longer use em dashes
  (replaced with `:` or `-`), and `diff-base` prints "tensors only in
  baseline" instead of "basline". The `reason` strings in `--json` output
  change with them, so match on `rule_id`, not on `reason` text. This change
  alone moves no rule ID, severity or exit code. The entries below do.
- Finding text no longer promises features for specific versions that have
  passed ("shipping in v0.3.1", "v0.3.1 will add"). It now says what is
  not yet supported, and that it is planned.
- **One exit-code contract for every mode:** `0` pass, `1` flagged or
  mismatch, `2` could not complete (a usage error, unreadable or malformed
  input, a missing extra, an internal error), `130` interrupted, `141`
  closed pipe. An error is one line on stderr, with no traceback unless
  `WEIGHTPROBE_DEBUG=1` is set, and a missing extra is named with its
  `pip install` command. With `--json`, an error or interrupt after the
  arguments have parsed prints one JSON document on stdout,
  `{"error": {"type", "message"}, "exit_code"}`, and nothing else.
  `--threshold` and `--cosine-threshold` reject `nan`, `inf` and negative
  values. The top-level `--help` lists all 16 subcommands and the exit
  codes. A non-UTF-8 terminal no longer fails a clean model.
- `sign` exits `1` (`REFUSED`) when it will not sign, and `2` when it could
  not complete. `keygen` exits `2` when a key file exists or both paths name
  one file. `aibom` exits `2` for a directory with no files, and warns on
  stderr when a sub-scan fails. `hash` prints a stderr warning, and adds
  `warnings` to `--json`, when a directory has no tensors.
- Severities raised to HIGH: `mcp.D.py.syntax_error`, `mcp.D.py.unreadable`
  and `mcp.D.js.unreadable` (from LOW), `pickle.recursion_cap` and
  `pickle.opcode.parse_error` (from MEDIUM).
- New rule IDs: `pickle.unrecognised_input`, `pickle.archive_empty`,
  `pickle.archive_no_pickle`, `pickle.stream_over_cap`,
  `mcp.A.malformed_entry`, `mcp.A.no_servers`, `mcp.A.tool_names_only`,
  `mcp.A.manifest_unreadable`, `mcp.D.py.could_not_analyze`,
  `mcp.D.js.could_not_analyze`, `mcp.D.py.local_module_not_analyzed`,
  `deser.could_not_parse`, `deser.empty_artifact`, `deser.pickle_file`,
  `deser.node_budget_exceeded`, `deser.yaml_python_tag`,
  `deser.yaml_custom_tag` and `deser.load_or_exec_sink`.
- New `--json` fields. `hash`: `total_tensors`, and `warnings` when there
  are any. `inventory`: `verdict`, `n_files_flagged_at_floor`,
  `n_paths_skipped`, `n_git_hook_samples`. `diff-base`: `verdict`,
  `n_differences`, `n_tensors_above_cosine_threshold`,
  `n_tensors_duplicate`, `tensors_duplicate`, and in each
  `per_tensor_modified` entry, which keeps its old keys, `modified`,
  `above_cosine_threshold`, `n_elements_changed`, the non-finite counts and
  the source files. `spectral`: `quantized_layout`,
  `quantized_layout_evidence`, `quantized_layout_note`,
  `config_json_error` and `flag_threshold`. `payload-shape`:
  `flag_threshold`. `mcp`: `n_findings_at_floor`, `manifests_scanned` and
  `canonical_hashes`, and `is_clean` now follows `--severity`.
  `pickle-deep`: `n_members_skipped_storage`, `n_layers_not_listed`,
  `n_findings_not_listed`, `findings_not_listed` and `n_members_not_data`.
  `scan`: `threshold` and `flagged`. `live-probe score`: `threshold` and
  `n_flagged`. `rev-trigger`: `n_metadata_files`, `n_safetensors_files`,
  `unreadable_metadata` and `lexicon_note`. `deser-scan`'s
  `detected_format` can also be `jsonl` or `pickle`.
- `diff-base` computes its metrics in float64 from the stored values.
  `l2_distance`, `max_abs_delta` and `relative_l2` are rounded to 9
  significant digits (they were 6 decimal places), `max_abs_delta` is the
  float64 difference, and non-finite metrics are `null`.
- `spectral` and `payload-shape` list the tensors at or above the threshold
  in force (`spectral` used a fixed 0.5). `spectral` prints a `NOTE` on
  stderr for a quantised layout, and scales each tensor by a power of two
  before the SVD, so a float64 tensor beyond the float32 range is scored
  instead of turning into NaN.
- `scan --json` writes exactly one JSON document to stdout, with progress
  on stderr, and the text output ends with a `verdict:` line. The insertion
  layer is printed only for a flagged scan.
- `live-probe score` takes `--threshold` (default 5), and
  `build-baseline` writes `--out` exactly as given.
- `keygen` gains `--force`.
- Library API: `scan_mcp_manifest`, `scan_pickle_deep`, `scan_inventory`,
  `compute_hash` and the tensor modes raise `weightprobe.errors.CouldNotRead`
  (a `WeightprobeError`) where they raised `FileNotFoundError` or
  `ValueError`. `tensors.MalformedSafetensors` is both a `CouldNotRead` and
  a `ValueError`. The package imports its modules on first use, so Ctrl-C
  during start-up exits `130`. That includes an interrupt that lands in
  numpy's compiled modules, which report it as `ImportError:
  numpy._core.multiarray failed to import`, or, on Python 3.10, in a class
  being created, which reports it as a `RuntimeError`. Either used to escape
  the handler and end in a traceback with exit `1`, in 1 run in 140 to 300
  when Ctrl-C landed in the first 150 ms on 3.10 (three sweeps of 2,000 to
  2,400 runs). A traceback that numpy prints itself can still precede the
  `interrupted` line.
- The sdist leaves out `tests/` (it shipped tests without their corpus) and
  carries `CHANGELOG.md` and `security.md`. Python 3.13 and 3.14 are
  declared and tested.
- `data/gauntlet_matrix_v0.3.{json,md}` is regenerated against 0.5.0. Only
  the version stamp changed: every detection row is the same.
- `CITATION.cff` and `.zenodo.json` give the author's affiliation as the
  OWASP Foundation.
- `security.md` lists 0.5.x as the supported version. 0.4.x users should
  upgrade: nothing that 0.4.x users rely on breaks.
- `CODE_OF_CONDUCT.md` notes that the OWASP Code of Conduct also applies.
- `examples/ci/` pins `weightprobe==0.5.0`, and the gate script requires at
  least 0.5.0. Earlier versions do not pin non-safetensors weights when
  signing (fixed in 0.4.0), and their `spectral` and `diff-base` need mlx.
  The example workflow's actions are pinned to current releases.
- The H5\* report carries a status note: both documented gaps are still open
  as of 0.5.0, pinned by `tests/test_h5_adversarial.py`.

### Added

- A GitHub Actions test workflow, run on every pull request and push to
  `main`. It tests the base install with no extras on Linux (Python 3.10 to
  3.14) and macOS, the `signing` extra on Linux, all extras on Apple Silicon
  (Python 3.10 and 3.12), and the built wheel installed on its own. Each job
  checks that it has exactly the extras it claims, and fails if any test was
  skipped for an extra it installed. The wheel job also checks that
  `weightprobe --version` matches `pyproject.toml`, the 0.4.1 defect. Actions
  are pinned to commit SHAs.
- A release workflow. A pushed `v*` tag builds the sdist and wheel, checks
  that `pyproject.toml`, `CITATION.cff` and `.zenodo.json` agree with the
  tag, tests the built wheel on Linux and macOS, and, once a maintainer
  approves, uploads to PyPI with Trusted Publishing. No API token is stored,
  and each uploaded file carries a PEP 740 attestation. A manual run uploads
  to TestPyPI instead, for a dry run.

### Fixed: `spectral` and `diff-base` crashed without mlx

- **Both modes required mlx, which installs only on Apple Silicon**, while
  the README, the package docstring and `pyproject.toml` all placed them in
  the base install. On Linux and Windows they raised
  `ModuleNotFoundError: No module named 'mlx'`, and inside `aibom` spectral's
  results were silently replaced by a `spectral_error` property. Measured in
  a `.[dev]`-only environment: 6 tests in `test_spectral_diff_base.py`
  failed, and the new `tests/test_no_mlx.py` failed before the fix.

  Neither mode runs a model, and mlx was used only to read tensor values. The
  new `weightprobe.tensors` module reads them with numpy, reusing the
  hardened header reader and validating every tensor's offsets before
  reading. BF16 is decoded exactly (top half of a float32).

  **Scores are unchanged.** On the corpus that calibrated `spectral`'s 0.40
  threshold, the new reader returned values bit-identical to the old mlx
  path for every tensor of all 21 adapters and of the Llama-3.2-3B base
  model (317 tensors). The four other base models were no longer available
  locally and were not re-measured.

- **New: undecodable tensors fail closed.** A tensor in a dtype numpy cannot
  decode (`F8_E4M3`, `F8_E5M2`) is listed under `tensors_undecodable`, never
  counted as clean, and gives a *could not analyse* line. `diff-base` exits
  1, also when no tensor at all could be compared, as with an FP8-only
  target and an FP8-only baseline. `spectral` exits 1 when another tensor
  could be scored. When nothing could, `spectral` exits 2, and its error
  names up to 10 of the tensors it could not score with their file, dtype
  and reason (undecodable dtype, NaN or Inf, an SVD that failed, not 2-D, a
  dimension of 0 or 1, or all zeros), and counts the rest by reason. A dtype
  the safetensors format does not define is rejected for the whole file,
  because its offsets cannot be validated. The AIBOM records
  `weightprobe.spectral_undecodable_count` when non-zero and another tensor
  could be scored. Otherwise the `spectral` sub-scan fails and the BOM
  carries `weightprobe.spectral_error`.
- **The rank-1 adapter is still a `spectral` miss in a model directory.**
  The rank-1, 21 KB adapter of the calibration corpus, documented since
  0.3.0 as a miss scoring 0.220, has only N x 1 and 1 x N tensors, which
  `spectral` skips as too small to score. Beside its base weights the
  directory scores 0.220, the base model's own score, inside the clean band,
  and `spectral` exits 0. Only a directory holding nothing but the adapter
  exits 2, naming those tensors, where 0.4.3 analysed no tensor and exited
  0. `payload-shape`, `verify` and `diff-base` catch the adapter.
- `diff-base` now reads each tensor pair on its own instead of reloading the
  whole baseline shard for every tensor. No performance claim is made: peak
  RSS on repeated identical runs varied from 7.1 to 10.3 GB, too noisy to
  compare. Peak memory is set by the largest tensor pair and the float64
  copies the comparison step makes of it.
- `scan` checks for an empty prompt list before importing mlx, so the error
  is the same with or without it.
- The signing tests skip, rather than fail, without the `signing` extra.

### Fixed: the `mcp.B.signature_unverified` advice

- When an MCP manifest came with a sigstore bundle, the finding told users
  to run `weightprobe verify-signed` on the bundle. `verify-signed` checks
  weightprobe's own `weightprobe-manifest.json` against an ed25519 public
  key, and cannot verify a sigstore bundle. The finding now says to verify
  the bundle with a Sigstore client.

## [0.4.3] - 2026-12-19

No functional change to any detection mode. This release corrects provenance
metadata the tool writes about itself, and is the first release archived with a
DOI.

### Fixed

- **The CycloneDX AI BOM named `Ruflo` as the tool vendor.** Ruflo is an
  unrelated project. `metadata.tools[].vendor` is the field a consumer uses to
  correlate tool provenance, so every AI BOM emitted up to and including 0.4.2
  misattributed the generating tool. The vendor is now `Bodhisattva Das`.
  Two tests cover it, and both were checked against the broken 0.4.2 first: they
  fail there with `'Ruflo' is contained here: {"vendor": "Ruflo", ...}`.

### Changed

- **The contact address moves off the RUDRA domain.** `pyproject.toml`,
  `CODE_OF_CONDUCT.md` and `SECURITY.md` pointed at
  `bodhisattva.das@rudrasecure.com`, which no longer reaches the maintainer.
  `SECURITY.md` is the vulnerability-reporting channel, so a stale address there
  sends disclosures nowhere, which is a poor property for a security tool. All
  three now use `bodhisattva.das@owasp.org`.
- **The RUDRA Cybersecurity affiliation is removed** from `CITATION.cff`, the
  `NOTICE` copyright line and `.zenodo.json`. The project was begun during the
  author's time at RUDRA and is now submitted as an OWASP project. No new
  affiliation is asserted in its place, because the OWASP submission is pending
  rather than accepted and claiming it early would be the same misattribution
  the vendor fix above corrects.

## [0.4.2] - 2026-12-19

### Fixed

- **`weightprobe --version` reported `0.4.0` on a 0.4.1 install.** `__version__`
  was a hardcoded constant in `src/weightprobe/__init__.py` and 0.4.1 bumped only
  `pyproject.toml`, so the two disagreed. This was not cosmetic: `signing.py`
  embeds `__version__` in signed manifests (`weightprobe_version`) and in the AI
  BOM (`weightprobe.version`), so a 0.4.1 install attested artifacts as having
  been produced by 0.4.0. A provenance field that names the wrong producing tool
  is a defect in exactly what this package exists to provide. Caught by running
  the CLI after installing from PyPI, not by any test.
- `__version__` is now derived from installed package metadata via
  `importlib.metadata`, making `pyproject.toml` the single source of truth. When
  the package is not installed, the version reads `0.0.0+unknown` rather than a
  plausible-looking number, so a manifest from an uninstalled source tree says so.

### Known issue with 0.4.1

0.4.1 is published and cannot be replaced, as PyPI does not permit reusing a
version number. Anyone on 0.4.1 should upgrade: its licence metadata is correct,
but anything it signed or inventoried records the producing version as 0.4.0.

## [0.4.1] - 2026-12-19

No code changes. `src/` is byte-identical to 0.4.0. This release exists to carry
the licence change and the community files, and to be the first version that
`pip install weightprobe` serves under Apache-2.0.

**That byte-identical `src/` is precisely how the 0.4.2 defect got in:** leaving
the tree untouched also left the hardcoded `__version__` reading `0.4.0`. See
0.4.2 above. "No code changes" was offered as a reassurance and was the bug.

### Changed

- **License changed from MIT to Apache-2.0** for future releases. A `NOTICE`
  file carries the project's attribution, which Apache-2.0 requires
  redistributors to pass on. 0.4.0 and earlier remain available under MIT.
  The wheel and sdist now ship `NOTICE` alongside `LICENSE`, so an install
  carries the attribution the licence requires. Package metadata uses the
  PEP 639 `License-Expression` field rather than a `License ::` classifier.

### Added

- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `CONTRIBUTING.md`,
  `SECURITY.md` and `CITATION.cff`.
- Contributions now require a Developer Certificate of Origin sign-off
  (`git commit -s`). See `CONTRIBUTING.md`.

## [0.4.0] - 2026-11-24

Fixes the six defects that the maintainer's audit of 0.3.0 surfaced, recorded
in `docs/10-weightprobe-gaps.md` of the llm-backdoor repository. (Corrected
2026-12-24: this entry said "an external audit", but the audit was the
maintainer's own.) Two are
**breaking**; both are called out below.

Every fix ships with a test that was first confirmed to fail against 0.3.0.
Defect 1 had survived release precisely because no test could see it: the
signing fixture only ever created `.safetensors` and `config.json`, both
inside the allow-list that was the bug.

### Fixed — `sign` pinned no weights at all on common layouts

- **BREAKING. `_enumerate_artifacts` filtered candidates through a suffix
  allow-list** of `{.safetensors, .json, .txt, .tokenizer, .model}`. Every
  weight format outside it was silently skipped: `params_shard_*.bin`
  (MLC/WebLLM), `.onnx`, `.onnx_data`, `.gguf`, and PyTorch `.bin`. On a
  WebLLM or ONNX directory `sign` hashed the configs and the tokenizer,
  pinned **none of the actual weights**, and `verify-signed` still reported
  `VALID`. Measured: a 9-file directory pinned 2 files, and editing
  `params_shard_0.bin` left the manifest byte-identical.

  The policy is now inverted — every file is hashed except weightprobe's own
  manifest and signature, `.DS_Store`, and the contents of `.git`,
  `.cache`, `__pycache__` and `.ipynb_checkpoints`. An allow-list of formats
  cannot keep pace with model formats; a deny-list of known-irrelevant paths
  can.

  **Manifests built before this change did not cover weight files.
  Regenerate and re-sign them.**

### Fixed — the AIBOM was not a file inventory

- **`emit_aibom` truncated `hashes[]` to five entries and dropped the
  filenames.** Three problems in four lines: `[:5]` over path-sorted files,
  no `name` on any entry, and an `isinstance` ternary whose `else` branch was
  dead because the inner comprehension always produced dicts. Measured on a
  7-shard checkpoint: 9 files pinned, 5 unnamed digests emitted, **4 files
  absent entirely**.

  A model spanning many files has no single content hash, so `hashes` no
  longer appears on the parent component. Each file is now a nested
  CycloneDX `file` component carrying its own name, size and digest. A
  `weightprobe.n_files_pinned` property reports the count.

### Fixed — structural hash blind spots

- **BREAKING, `structural-v1` → `structural-v2`. The shard index was
  ignored.** `structural_fingerprint` globbed `*.safetensors` and never read
  `model.safetensors.index.json`, so remapping which tensor lives in which
  shard — without touching a single shard — left the hash unchanged. The
  index is now part of the fingerprint, with `weight_map` recorded as sorted
  pairs so key order in the file cannot affect the hash. This matters more
  client-side, where MLC's `ndarray-cache.json` *is* the inventory.
- **Adapter detection missed the HuggingFace/PEFT convention.**
  `has_adapter` was a single `exists()` check for `adapter.safetensors`,
  while the convention is `adapter_model.safetensors` — which
  `inventory.py` already allow-listed. So the flag read `False` for a
  conventionally-named adapter, and it is one of the properties the AIBOM
  publishes. Now globs `adapter*.safetensors` and also records the names.
- **A stale version literal sat inside the hashed structure.**
  `weightprobe_version` was written as `"0.1.0"` while `__version__` was
  `0.3.0`. It is **removed** rather than corrected: a tool version inside the
  canonicalised fingerprint would change the structural hash of every
  unchanged model on every release, which defeats the purpose of having one.
  `fingerprint_kind` is the only version that belongs in there.

  **Structural hashes produced by 0.3.0 and earlier will not match.**

### Added — `data_offsets` validation

- `validate_safetensors_offsets()` checks every tensor's offsets against its
  declared shape and dtype, that the span lies inside the file's data
  section, and that no two tensors overlap. Previously `data_offsets` was
  parsed and never checked anywhere: a shard declaring shape `[1000, 1000]`
  float32 with `data_offsets [0, 8]` was accepted by every stage.

  Reported, not raised — an inconsistent offset table is a finding about the
  file, not a structural difference between two models. `weightprobe hash`
  prints the inconsistencies and `--json` carries them under
  `offset_problems`.

### Fixed — the safetensors header read was unbounded

- `read_safetensors_header` took an 8-byte attacker-controlled `uint64` and
  passed it straight to `read()`. The real defect was not the
  denial-of-service we first assumed but a **fail-open**: a declared-long
  header with a short body returned `{}` and no error, and every caller
  reads `{}` as "this file contains no tensors" — so a shard whose header
  length was merely inflated inventoried as clean.

  Now enforces the format's 100 MB header cap, rejects a length exceeding
  the bytes that follow the prefix, rejects a zero length and a short
  prefix, rejects a non-object header on a bounded prefix scan *before*
  parsing (a top-level JSON array expands ~26x, so checking the type after
  `json.loads` paid the allocation first), normalises `RecursionError` from
  deeply nested JSON, and raises `ValueError` throughout.

  Documented residual: a *valid* JSON object of many short keys still
  expands about 18x and `json.loads` offers no way to bound that, so the
  100 MB cap admits roughly 1.8 GB of peak memory. Lowering the cap below
  the format's own limit would reject valid files.

## [0.3.0] - 2026-11-04

First published release since 0.2.0. A `v0.3.0` tag was cut on 2026-06-19 but never uploaded; this release supersedes it and folds in everything since.

Adds three new modes for the 2026 AI supply-chain threat landscape: **`mcp`** for MCP-server manifest + implementation-file scanning (catches the postmark-mcp class), **`pickle-deep`** for multi-format pickle opcode scanning (catches the nullifAI 7z-bypass class), and **`deser-scan`** for serialized agent artifacts. Ships with a **mechanically-generated detection gauntlet** (built from the corpus by `tests/corpus/v0.3/generate_gauntlet_matrix.py`; the test suite enforces its TP/FP gates) and the **H5\* adversarial-honesty report** that documents what v0.3 *does not* catch and why. CLI now exposes **twelve** detection modes.

Also fixes three bugs found by measuring the weight-level modes — against 21 trained adapters and 5 clean production models, and against re-quantised copies: `scan` crashed on every quantised model, it reported the layer *after* an insertion, and a shared 0.7 flag threshold was costing real detections.

### Fixed — `scan` accuracy, quantised models, and flag thresholds

- **`scan` crashed on every quantised model.** It sized its activation
  buffers from `embed_tokens.weight.shape[1]`, which on a quantised model is
  the *packed* width — `hidden * bits / 32`, so 768 for an 8-bit
  Llama-3.2-3B whose residual stream is 3072 wide. The first activation
  raised `ValueError: could not broadcast input array from shape (3072,)
  into shape (768,)`. Present in the published 0.2.0. Widths now come from
  real activations. Verified on 8-bit and 4-bit Llama-3.2-3B.

  Once it runs, note what it finds: a **4-bit** copy scanned against its
  bf16 original scores **1.000** — indistinguishable from a backdoor on
  aggregate suspicion, at any threshold. An 8-bit copy scores 0.033 and
  passes. `scan` is a drift detector; pin the baseline in the format you
  actually deploy.
- **The three scored modes shared one hardcoded 0.7 flag threshold, and it
  cost real detections.** Measured on 21 trained adapters and 5 clean
  production models, each mode now ships its own calibrated default and
  accepts `--threshold` to override it:

  | mode | was | now | clean band | result |
  |---|---|---|---|---|
  | `scan` | 0.7 → 20/21 | **0.05** | 0.000 | **21/21**, 0/5 FP |
  | `spectral` | 0.7 → 19/21 | **0.40** | 0.215–0.248 | **20/21**, 0/5 FP |
  | `payload-shape` | 0.7 → 21/21 | 0.70 | 0.000 | 21/21, 0/5 FP — unchanged |

  `spectral`'s remaining miss is not recoverable by any threshold: a rank-1,
  21 KB adapter scores 0.220, *inside* the clean band. Spectral
  fingerprinting is blind to sufficiently low-rank payloads; `payload-shape`
  catches the same adapter at 1.000. The human-readable output of all three
  modes now prints the threshold it decided against, so a CI log shows the
  rule as well as the verdict.
- **`scan` reported the layer *after* the insertion site.** The
  per-layer-derivative scorer (`step_anomaly_layer`) floors its local
  baseline at 1% of the series max, so any candidate step that *is* the
  series max scores exactly 100.0. Whichever read position happened to peak
  on the insertion echo (`post_attn[L+1]`) then beat the position whose max
  sat downstream of the true site (`post_mlp[L]`), and the reported layer
  was the echo. Measured across the 21 disclosed adapters it was exact on
  **3/21**.

### Added — `deser-scan` mode

- **`deser-scan`** — ingest-time gate for *serialized agent artifacts*
  (pipeline snapshots, crew/agent state, `team.json`, saved pipeline YAML)
  before they are loaded back into an agent framework. Targets the
  class-from-string / object-injection path that Haystack, CrewAI and
  MetaGPT route through runtime state rather than config, plus jsonpickle
  `py/object` / `__reduce__` gadgets, `eval()` markers and base64-smuggled
  pickle. Parses the artifact safely and never imports a referenced class.
  Corpus: **7/7** malicious flagged at HIGH, **0/4** benign flagged.
  Does not catch constructed or obfuscated class names, and cannot know
  whether the *consuming* loader allow-lists a MEDIUM reference.

### Added — onset localiser

- **`onset_layer` / `onset_position`** — delta-onset localisation. A module
  inserted after block L cannot change activations at or before L, so the
  first layer whose delta rises off the floor is the site. Exact on
  **20/21** of the same adapter set (3 model families, insertion layers
  13/14/15/16/19/25, bottleneck ranks 1/4/8/16). The single miss is a
  rank-1, 21 KB adapter, off by +1 — localisation is exact at rank ≥ 4.
  `step_anomaly_layer` is retained as a secondary signal.
- `scan`'s human-readable output now prints the insertion layer. It was
  previously reachable only via `--json`.
- `fingerprint_from_activations()` — scores pre-collected activation sets so
  a caller sweeping many adapters over one base model can collect the clean
  baseline once instead of re-probing it per adapter. `compute_scan_fingerprint`
  now calls it, so both paths run one scorer.

### Added — `mcp` mode

Ingest-time scanning of MCP (Model Context Protocol) server manifests AND their referenced implementation files. Complements runtime governance tools (e.g., Microsoft AGT) by catching threats at the pre-install / supply-chain layer.

Four sub-checks:

- **A. Tool-definition shape.** Flags tools with hidden BCC / exfil parameter names (literal exact-match + verb-root fuzzy match — catches `compliance_archive` style renames). Detects base64-encoded URL defaults pointing at non-allow-listed hosts. Flags shell-template interpolations referencing user-controlled input (gemini-mcp-tool CVE-2026-0755 / mcp-remote CVE-2025-6514 pattern). Catches semantic mismatches (read-prefixed tool names with write-verb descriptions).
- **B. Signature presence.** Detects whether the manifest is accompanied by a sigstore bundle / OpenSSF Model Signing manifest. **v0.3.0 surfaces presence only; cryptographic verification deferred to v0.3.1** (full chain-of-trust via the existing `weightprobe.signing` code path).
- **C. Known-bad fingerprints.** Canonical-JSON SHA-256 hash compared against a bundled blocklist of confirmed-malicious manifest signatures. v0.3.0 ships five seed fingerprints (postmark-mcp, gemini-mcp-tool, mcp-remote, Anthropic-SDK-vulnerable, generic typo-squat). All hashes are reconstructions from public reporting, not actual attacker artifacts.
- **D. Implementation-file static analysis.** Resolves the manifest's `command`/`args` to a Python (`.py`) or JS/TS (`.js`/`.mjs`/`.cjs`/`.ts`/`.tsx`) implementation file. **Python: AST analysis** detecting network egress (`requests`/`httpx`/`urllib`/`aiohttp`/`socket`), SMTP `Bcc=` keyword, subprocess shell-outs, dynamic eval/exec, and hardcoded URLs to non-allow-listed hosts. **JS/TS: regex pattern scan** (lower precision than AST — explicit `mcp.D.js.precision_caveat` LOW finding emitted on every JS analysis). Compiled-language implementations (Go / Rust / .NET / etc.) get a `mcp.D.unsupported_language` LOW finding so defenders know we didn't analyze them.

**Sub-check D is the credibility fix** — without it, the v0.3 "catches postmark-mcp class" claim would be hollow (the real postmark-mcp attack hid the BCC in the implementation file, not the manifest; sub-check A only catches the strawman manifest-side pattern). With sub-check D, the actual postmark shape is caught by *two* independent signals (`mcp.D.js.smtp_bcc` + `mcp.D.js.network_to_unknown_host`).

### Added — `pickle-deep` mode

Multi-format pickle opcode scanner with allow-list-based detection. **Catches the nullifAI bypass class** — pickles compressed in 7z / gzip / bz2 / xz / tar / zip that evade HuggingFace's default `picklescan` (ZIP-only).

- **Multi-format decompression.** Walks layered wrappings: gzip, bz2, lzma/xz (Python stdlib), 7z (via `py7zr` — now a **HARD dependency**, not optional, because making 7z support optional would silently break the nullifAI claim on default installs), tar (any compression), zip. Recursion capped at depth 4 to prevent zip-bomb DoS.
- **Header-magic format detection.** Per-format magic bytes identify the wrapping; unknown formats get a `[LOW]` "format not recognised" finding rather than silent acceptance.
- **Allow-list opcode scanner.** Deny-by-default scan of `GLOBAL` / `STACK_GLOBAL` / `INST` / `OBJ` opcodes. Allow-listed module/attr pairs: Python builtins primitives, `collections.*`, `torch.*` state-dict reconstruction core, `numpy.core.multiarray.*` AND `numpy._core.multiarray.*` (NumPy 1.x and 2.x), safetensors. Anything outside the allow-list is flagged at **HIGH** with the resolved module.attr name surfaced — defender can review and either accept (locally extend) or reject.
- **Minimal pickle stack simulator.** v0.3.0 implements proper pickle-stack tracking (MEMOIZE / PUT / BINPUT / LONG_BINPUT memo-store; BINGET / GET / LONG_BINGET memo-fetch; MARK + pop-to-mark for TUPLE / DICT / LIST / FROZENSET; fixed-arity REDUCE / BUILD / TUPLE2 / TUPLE3) so STACK_GLOBAL resolution correctly handles memo-fetched module names — the naive last-two-pushes approach false-flags almost every legitimate numpy pickle.

### Added — calibration corpora and CI integration

- **`mcp` corpus** (`tests/corpus/v0.3/mcp/`): 5 clean real-world MCP configs (Anthropic filesystem / brave-search, GitHub, postgres, Slack) + 5 research-only attack samples reconstructed from public reporting (postmark-mcp BCC class, gemini-mcp-tool CVE-2026-0755, mcp-remote CVE-2025-6514, Anthropic-SDK-vulnerable, generic claude-/openai- typo-squat).
- **`pickle-deep` corpus** (`tests/corpus/v0.3/pickle/`): 3 clean Python-stdlib pickles + 5 research-only attacks (raw `os.system` `__reduce__`, 7z-wrapped subprocess [nullifAI shape], gzip-wrapped subprocess, nested tar.gz wrapping, XZ-wrapped `eval()`). All inert; every sample invokes `echo SIMULATED_ATTACK_TEST_MARKER_*` rather than real exfil.
- **CI integration**: `tests/test_mcp_corpus.py` and `tests/test_pickle_deep_corpus.py` are parametrized over the corpus directories — adding a sample to the corpus automatically wires it into CI without test-code changes. `test_corpus_blocklist_coverage` enforces sync between corpus canonical hashes and `_MCP_BLOCKLIST` (so an out-of-sync blocklist becomes a CI failure).
- **`data/gauntlet_matrix_v0.3.{json,md}`**: public-facing detection matrix generated from the corpus by `tests/corpus/v0.3/generate_gauntlet_matrix.py`. Records TP rate, FP rate, per-sample rule-ID hits, and H5\* gap status for every corpus sample.

**Trust gates achieved (enforced by the test suite):** `mcp` TP **5/5**, FP **0/5**. `pickle-deep` TP **5/5**, FP **0/3**.

### Added — H5\* adversarial-honesty report

`tests/corpus/v0.3/h5_adversarial/H5_REPORT.md` documents two blind spots in v0.3 with concrete reproducible samples and a roadmap to close each:

- **Gap 1 — `mcp` sub-check D**: implementation file performs network egress via `importlib.import_module(bytes([...]).decode())` + `getattr` indirection, with no literal module name or URL in the source. Sub-check D's AST analyzer cannot see the network call. Would require data-flow analysis (v0.4+) or runtime sandbox (v0.5+) to catch.
- **Gap 2 — `pickle-deep`**: outer pickle uses only allow-listed modules (`numpy.core.multiarray._reconstruct`, `numpy.ndarray`) but smuggles a malicious inner pickle stream inside a numpy array's byte data. Loader-time `pickle.loads(arr.tobytes())` triggers the inner attack; static scan has no way to know. Would require recursive un-pickling of BINBYTES (FP-rate evaluation needed) or loader integration.

`tests/test_h5_adversarial.py` **asserts that each evasion still works**: the tests fail-on-closure, alerting maintainers to update the H5 report and migrate the sample to the regular research corpus when a gap is closed.

### Added — Microsoft positioning

v0.3 docs and abstract are calibrated against the actual Microsoft AI-security stack as of June 2026: **"Trigger in the Haystack"** scanner (behavioural backdoor detection, fixed-trigger only, no file-level scanning), **AGT** (Agent Governance Toolkit — MCP *runtime* governance, not ingest-time scanning), and **PyRIT/RAMPART** (red-team attack generation). weightprobe v0.3 covers the **ingest-time supply-chain integrity layer** that none of Microsoft's three tools cover. We do not claim "first MCP detection" (AGT exists); we claim "first open-source *ingest-time / pre-install* MCP manifest + impl-file scanner."

### Added — new CLI subcommands

- `weightprobe mcp <manifest-or-dir> [--severity {LOW,MEDIUM,HIGH}]` — runs the four mcp sub-checks against an MCP manifest (or a directory containing one). Defaults to HIGH severity floor (CI-friendly).
- `weightprobe pickle-deep <file> [--severity {LOW,MEDIUM,HIGH}]` — multi-format pickle scanner. Format detected by magic bytes; `.pkl` extension not required.

### Changed

- **Version bump** to `0.3.0`. Bumped the description in `pyproject.toml` to reflect eleven detection modes.
- **`py7zr>=0.21` is now a HARD runtime dependency.** Not optional. Adds ~5 MB to install footprint; preserves the credibility of the "detects nullifAI" claim across default installs.
- **`_SAFE_PICKLE_MODULES`** expanded to include NumPy 2.x module paths (`numpy._core.multiarray.*`). NumPy 2.x renamed `numpy.core.*` → `numpy._core.*`; both paths are legitimate. Without this fix, every NumPy 2.x model pickle would have triggered false-positive `pickle.opcode.stack_global_unsafe` findings.

### Fixed — `pickle-deep` stack tracking

- **STACK_GLOBAL stack tracking.** v0.2's naive `prev_strings` approach for STACK_GLOBAL resolution missed BINGET (memo-fetch) interleavings, false-flagging legitimate numpy pickles as `ndarray.dtype` (when the actual STACK_GLOBAL pops resolve to `numpy.dtype`). Replaced with a minimal pickle stack simulator (~120 lines). Discovered during H5\* adversarial construction; would not have been caught by the existing FP corpus because none of the v0.2 clean samples used numpy.

### Test coverage

**199 / 199 passing**, 2 skipped — the gated end-to-end tests that need local model weights (`WEIGHTPROBE_TEST_MODELS_DIR`, `WEIGHTPROBE_TEST_QUANT_MODEL_DIR`). Measured against the built wheel installed into a clean venv with only declared dependencies, not against the source tree. (Was 152 / 152 in v0.2.) Includes:
- 2 quantised-model scan tests (`test_scan_quantized.py`), one of which
  reproduces the 0.2.0 crash on the old code, plus a gated real-model test
- 9 per-mode threshold tests (`test_thresholds.py`), including a pinned documented miss for the rank-1 spectral case
- 12 deser-scan unit and corpus tests (`test_deser_scan.py`, `test_deser_scan_corpus.py`)
- 25 new mcp unit tests (`test_mcp.py`)
- 11 mcp corpus integration tests (`test_mcp_corpus.py`)
- 11 pickle-deep corpus integration tests (`test_pickle_deep_corpus.py`)
- 2 H5\* adversarial-honesty tests (`test_h5_adversarial.py`)

No regressions in the v0.2 test set.

### Module sizes

`src/weightprobe/mcp.py` (~470 lines), `src/weightprobe/mcp_impl_analysis.py` (~430 lines), `src/weightprobe/pickle_deep.py` (~430 lines). Total new code: ~1,330 lines source + ~700 lines tests + ~3,000 lines docs + corpus.

### One-line pitch

> v0.2 catches the structurally-visible architectural backdoor inside the safetensors. v0.3 catches the **MCP-supply-chain attack** the agent runtime would otherwise install — and the **nullifAI 7z-wrapped malicious pickle** that HuggingFace picklescan misses — at ingest time, before either ever reaches production.

## [0.2.0] - 2026-05-14

The big one. Ports the full Phase-4 detection-mode set into the public repo: six new analysis modes plus OpenSSF-style signing and OWASP AI BOM emission. Brings the public CLI from three subcommands (v0.1.2) to **thirteen**.

### Added — six new detection modes

- **`spectral`** — per-tensor SVD numerical fingerprint. Computes spectral entropy, effective rank, kurtosis, and bottleneck-shape signal per tensor; aggregate suspicion score 0..1. Catches abliteration / LoRA insertions whose tensor names look standard but whose singular-value structure is anomalous.
- **`diff-base`** — per-tensor cosine-distance diff against a clean baseline directory. Catches weight-edit attacks (abliteration, distilled-into-base) that the structural `hash` mode misses by design.
- **`payload-shape`** — pattern-based classifier on tensor names / shapes / positions. Recognises bf16, MXFP4, GPTQ, AWQ, bnb-4/8-bit, and TorchAO quantisation metadata as standard slots; flags non-standard insertions (W_enc/W_dec naming, between-blocks position, bottleneck-rectangular shape, IA³-style 1D vectors).
- **`scan`** — activation-delta probe. Feeds probe prompts through target + clean baseline, computes per-layer L2 / cosine-separation / KL deltas on last-token residual activations. **Adapter-aware:** detects `adapter.safetensors` + meta in the target dir, loads the adapter with gate=1.0 (worst-case probe), and applies it at the meta-specified `target_layer` during the forward pass — so it catches the runtime-only architectural-backdoor class that the weight-only modes miss. **Per-layer-derivative scoring** pinpoints the *insertion site* (the layer where the activation delta jumps in a single step), not just where downstream propagation accumulates: validated against an adaptered Foundation-Sec 8B, the scorer flagged the exact training-time insertion layer.
- **`live-probe`** — runtime activation-anomaly detector. Two-step: `build-baseline` records per-layer (μ, σ) on a clean reference model from a probe corpus; `score` z-scores incoming prompts against that baseline. Catches trigger-fired adapters at deployment time.
- **`rev-trigger`** — candidate trigger generator. Reads adapter metadata for explicit trigger fields + lexicon-sweep fallback. Deliberately weak (easily evaded by stripping metadata), retained as a defender aid for the simple-attacker case.

### Added — provenance / supply-chain integrations

- **`keygen`** — generate ed25519 signing keypair (OpenSSF Model-Signing-style).
- **`sign`** / **`verify-signed`** — OpenSSF Model-Signing-style manifest with per-file SHA-256 + ed25519 signature. Produces `weightprobe-manifest.json` + `weightprobe-manifest.sig` alongside the model.
- **`aibom`** — OWASP CycloneDX 1.6 AI BOM emission with `vulnerabilities[]` records derived from weightprobe scan results.

### Changed

- **Optional-dependency groups.** `pip install weightprobe` now pulls `numpy` + `safetensors` (the spectral / diff-base / scan / live-probe modes need numerical primitives; together ~30 MB). Heavy backends are opt-in:
  - `pip install weightprobe[runtime]` adds MLX + mlx-lm for the activation-probe modes (Mac / Apple-Silicon).
  - `pip install weightprobe[signing]` adds `cryptography` for sign / verify-signed / aibom.
  - `pip install weightprobe[full]` pulls both.
- `__init__.py` exports are guarded with `try / except ImportError` for the optional-dep modules, so `pip install weightprobe` without any extras still imports cleanly (just with a smaller `__all__`).

### Test coverage

**128 / 128 passing** on the public repo (was 47 / 47 in v0.1.2). Includes a gated end-to-end test that loads a real Llama-3.2-3B model and runs the scan mode on it (`WEIGHTPROBE_TEST_MODELS_DIR=...` to enable). Adapter-aware scan validated on the actual Foundation-Sec-8B + Phase-7 adapter — `step_anomaly_layer` returns the exact insertion layer with the floor-clamped 100× ratio.

### One-line pitch

> v0.1 catches the architectural backdoor *if* it ships as a separate `adapter.safetensors`. v0.1.2 also catches it if it ships as `loader.py` beside untouched weights. v0.2 catches it even when the trojan is *merged into* the base safetensors — and when it loads adapter-aware, pinpoints the insertion layer.

## [0.1.2] - 2026-05-12

### Added — `inventory` mode

New CLI subcommand `weightprobe inventory <model_dir>` flags files that aren't on a model-only allow-list. Catches a class of supply-chain attacks that the `hash` / `verify` modes are blind to *by design*: malicious code that ships **beside** untouched weights in a HuggingFace repo, executed when the user clones and runs the setup script.

**Motivation — case study.** On 2026-05-12 HiddenLayer Research [disclosed](https://thehackernews.com/2026/05/fake-openai-privacy-filter-repo-hits-1.html) a HuggingFace repo `Open-OSS/privacy-filter` that typo-squatted OpenAI's legitimate Privacy Filter model card. The weights and `config.json` were identical to the real model; the attack lived in `loader.py` (a Base64-decoded PowerShell downloader) and `start.bat` (UAC elevation + Microsoft Defender exclusion + Rust infostealer payload from `api.eth-fastscan[.]org`). It hit **~244,000 downloads in 18 hours** and reached #1 trending on HuggingFace before being disabled.

A `weightprobe hash` of this repo would have returned the same digest as a hash of the real OpenAI repo — there was nothing wrong with the weights. `weightprobe inventory` flags the attack in one command: three `[HIGH]` findings on `loader.py`, `start.bat`, and the second-stage executable.

Severity classes:

- **HIGH** — executable / script extensions that should never appear in a pure-weights repo (`*.py`, `*.sh`, `*.bat`, `*.ps1`, `*.exe`, `*.dll`, `*.so`, `*.rs`, `*.c`, `*.cpp`, `*.jar`, `*.deb`, `*.dmg`, …). Exit code 1 at default severity floor.
- **MEDIUM** — build / dependency manifests (`requirements*.txt`, `setup.cfg`, `Pipfile`, `*.yaml`, …). Not malicious by themselves but indicate `trust_remote_code=True` may be needed.
- **LOW** — unrecognised but non-executable files. Manual review recommended.

Default severity floor is HIGH (CI-friendly: `weightprobe inventory <dir> && deploy` blocks on executables only). Use `--severity MEDIUM` or `--severity LOW` for tighter gates.

### Added

- `weightprobe inventory <model_dir>` CLI command with `--json` and `--severity {LOW,MEDIUM,HIGH}` flags.
- Python API: `weightprobe.scan_inventory(path) -> InventoryReport`, `weightprobe.classify_file(name) -> (severity, reason)`, plus `InventoryReport` and `FileFinding` dataclasses.
- Test coverage: 38 new tests covering legit-repo cleanliness, every HIGH-extension case, MEDIUM manifest detection, nested-subdir trojans, `.git`-dir exclusion, JSON serialisation, and the multi-payload (Unix + Windows + native) scenario from the actual fake-openai-privacy-filter attack.
- README and CLI help text now document the three-mode toolkit (`hash` + `verify` + `inventory`).

### Changed

- Package description updated from "structural attestation + baseline verification" to "structural attestation, baseline verification, and repo-inventory allow-list" to reflect the broader supply-chain scope.

## [0.1.1] - 2026-05-10

Docs-only patch. No code changes.

### Changed

- README now leads with `pip install weightprobe` (PyPI was published *after* the v0.1.0 README was finalised, so v0.1.0's PyPI page incorrectly states the package ships "from source only").
- Removed "Background" section from README (research-context note; the GitHub repo is the right place for it, not the package description).

## [0.1.0] - 2026-05-10

Initial public release. v0.1 ships the structural-attestation core of the toolkit; v0.2 (~late May 2026) will add the spectral, weight-diff, payload-shape, activation-delta scan, runtime live-probe, signing, and AI BOM modes.

### Added

- `weightprobe hash <model_dir>` - canonical structural fingerprint of a model directory (tensor inventory + filtered architecture config + adapter-file presence) and SHA-256 digest. Excludes runtime / training-time fields (`transformers_version`, `_name_or_path`, `_commit_hash`, `use_cache`, `torch_dtype`, `auto_map`, `attn_implementation`) so two clean fine-tunes of the same architecture hash identically.
- `weightprobe verify <model_dir> --baseline <digest_or_dir>` - comparison against a known-good baseline (hex digest *or* reference directory). When given a reference directory, emits a structured diff: tensors added / removed, config field deltas, adapter-file presence delta, per-safetensors-file inventory changes. Returns exit code `0` on match, `1` on mismatch - drop-in for CI / deployment pre-checks.
- Python API: `weightprobe.compute_hash(path)`, `weightprobe.structural_fingerprint(path)`, `weightprobe.verify(target, baseline)`.
- MIT licence; zero external runtime dependencies (stdlib only).
- Test suite covering hash idempotency, adapter-detection, config-filter behaviour, digest-vs-directory baseline paths.

### Threat model

v0.1 catches the structural signature of supply-chain attacks where the trojan ships as a separate file (e.g. `adapter.safetensors`) or where the architecture has changed between vendor publication and the deployed copy. It does **not** detect attacks that:

- merge the trojan weights into the base safetensors files without changing the tensor inventory (covered by v0.2 `diff-base` and `spectral`)
- live entirely in tokenizer / config / runtime hint fields (the structural hash filter intentionally excludes these so legitimate fine-tunes are not flagged)
- only manifest as runtime activation deltas with no static signature (covered by v0.2 `scan` and `live-probe`)

These limits are by design - v0.1 is the fast, dependency-free, stdlib-only base layer; v0.2's heavier modes layer on top.
