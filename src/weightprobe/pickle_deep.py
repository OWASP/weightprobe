"""weightprobe.pickle_deep: multi-format pickle opcode scanning (v0.3).

Catches the nullifAI bypass class: pickle files compressed in non-ZIP
formats (7z, gzip, bz2, lzma/xz, tar) that evade HuggingFace's default
`picklescan` (which only inspects ZIP-wrapped pickles). As of early 2026,
~21% of HuggingFace models still ship in pickle format, including ~29 of
the top-100 most-downloaded.

The scan fails closed for the loaders it models: it reports clean only
when it has walked every byte that one of them could execute. The loaders
it models are pickle.load with the C unpickler and with the pure-Python one
(as PyPy and pickle._Unpickler run it), with and without a persistent_load
(torch's loaders have one), called once or again and again on the same
file, with a fresh Unpickler for each load or one for all of them, the
archive readers zipfile, tarfile and py7zr, np.load(allow_pickle=True) of
an .npy or .npz, and torch.load of its legacy tar layout. Where two of them
could read the same bytes differently, the scan takes the reading that runs
further, or reports a HIGH finding. It never decides that bytes "would fail
anyway". It does not model other loaders: a loader that reads a pickle from
an offset of its own, or a zip reader that is not zipfile, can run bytes
this scan does not walk (see the limitations below).

Three-pass scan:
  1. Header inspection: identify file format by magic bytes, and a tar by
     its magic or its header checksum (a v7 tar has no magic). Every file
     is walked as a pickle (its pickle view) and as every container it is
     valid as (its container views): a container view never pre-empts the
     pickle view, since pickle.load reads the same bytes as a pickle. A
     file can be two containers at once (a gzip stream or a zstd skippable
     frame that is also the first header of a plain tar), and gzip.open
     and tarfile.open(mode="r:") read different archives from it. A tar is
     always opened as a plain tar ("r:"): compression layers are views of
     their own. A file that zipfile would open (an end record in its last
     64 KiB, and a central directory that reads) is walked as a zip too,
     wherever the zip starts in it, as zipfile opens a zip behind any
     prefix (torch.load does not: it opens a zip only when the file starts
     with a local header). When zipfile raises while it looks for such a
     zip, the file may still be one to the zipfile of another Python
     version or to another zip reader, so that is HIGH
     `pickle.decompress_failed.zip`, never taken for no zip. A file that
     starts with the .npy magic is also walked as np.load reads it (see
     below). The pickle view of a container is reported only where it
     names an import, under "<leading pickle>": the first bytes of a
     container are its header.
  2. Decompression: walk wrapped layers (e.g., tar.gz → gzip → tar →
     pickle). Recursion depth capped at 4 to prevent zip-bomb DoS. A gzip,
     bzip2, xz or zstd layer is decompressed to a temporary file in 1 MiB
     pieces, up to the stream cap (1 GiB), and walked from there, so it is
     never held in memory (a 40 KB zstd stream of 1.25 GiB peaked at
     3.1 GiB when it was, and peaks at 49 MiB). Archive members are read
     one at a time, each up to the member cap (256 MiB). The cap applies
     to each member, never to an archive as a whole: a zip, tar or 7z is
     unpacked from its file member by member. An archive may hold at most
     1,000,000 entries (the member-count cap) and a zip's central directory
     or a 7z's header at most 256 MiB, all checked before the archive
     reader keeps its record of each entry, so memory is bounded whatever
     the size of the archive. The reader's records are what remains: about
     600 bytes per zip entry (606 MiB measured at the member-count cap),
     none for a tar. The cap counts the entries of every zip open at once,
     so zips nested in each other share it (five nested zips of about
     1,000,000 entries each, in a 95 MB file, peaked at 2.7 GB before and at
     699 MiB now).
  3. Opcode scan: parse each pickle view opcode by opcode (the opcode table
     of `pickletools`, with argument readers that accept what `pickle.load`
     accepts, see `_genops`). Flag GLOBAL / STACK_GLOBAL / INST / OBJ
     opcodes whose targets are NOT in the conservative safe allow-list. A
     stream may hold pickle after pickle (torch's legacy format writes
     five, then raw storage bytes), and a loader that calls pickle.load
     again runs the next one, so the bytes after a STOP are parsed as the
     next pickle until one fails. The first pickle of a view is parsed to
     its end, however long it is. The pickles after it share a work budget
     of 4 MiB of opcode bytes, and a view whose parse runs out of it is
     HIGH (`pickle.stream_unscanned`, or `pickle.archive_member_unscanned`
     for a member), wherever it ran out, at the end of the stream too.
     One budget of 16,000,000 opcodes covers the whole scan, every member
     and every view, each archive entry costs it 50 more (and each 7z
     entry 120 more, charged from the 7z header before anything is
     extracted), and past it the scan stops, HIGH
     `pickle.scan_budget_exceeded`. A scan of nothing but opcodes reaches
     the budget after 16 to 18 s on Python 3.10, 10 to 12 s on 3.12 and
     about 9 s on 3.14, measured here over five opcode mixes
     (the blind verifier measured 29 s on 3.10 and 21 s on 3.12 for the
     tree before round 6, which parsed 5 to 17% faster than this one: the
     model of the stack and memo now runs per loader modelled). A scan of nothing but archive entries
     reaches it after 320,000 entries, 13.6 s on 3.10 and 8.0 s on 3.12
     (a 65 KB tar.xz of 4,000,000 one-byte members took 144 s on 3.10
     before entries were charged, and stops after 13.6 s now). A zip or tar
     of 600 MiB in the layout `torch.save` writes parses 21 or 22 opcodes,
     and no file of the test corpus more than 127. A benign pickle of more
     than 16,000,000 opcodes (a list of about 15 million Python ints, for
     example), or an archive of more than about 320,000 entries, is HIGH
     for that reason. A 7z of more than about 94,000 entries is HIGH for it
     too, and more than 133,000 stop before extraction (990,000 in 3.6 s,
     most of it py7zr reading the header, which peaked at 1.1 GB). Below
     that, the time grows with what py7zr extracts: 100,000 empty entries
     stop after 6.5 s on 3.10, and 93,000 one-byte entries take 22.8 s on
     3.10, 22.6 s on 3.12 and 20.2 s on 3.14 (24.6 s on 3.10 in review).

Where the parser and a loader could read the same bytes differently:
  - A numeric line argument (INT, LONG, FLOAT, PUT, GET) is read up to its
    first NUL, as the C unpickler reads it, and with the bytes some C
    library skips as white space in some locale (09 to 0d, 20, 85, a0)
    stripped from its ends. If any of these forms parses, the line is
    accepted and the walk goes on. A STRING line is read with the C
    unpickler's trailing strip (bytes up to 20 and from 80, as signed
    chars) too.
  - An INT, LONG, PUT or GET line is checked against the syntax int()
    accepts without being converted, so a number of any length is read
    on: int() refuses more than 4300 digits by default, a limit a loader
    can turn off (PYTHONINTMAXSTRDIGITS=0) and Python 3.10.0 to 3.10.6 do
    not have, and a conversion made the verdict depend on the scanner's
    own Python and environment. A STRING's escapes are decoded with
    warnings ignored, so -W error in the scanner does not stop the parse.
  - A line the stream ends inside is read as the pure-Python unpickler
    reads it, less its last byte, and the walk goes on: a GLOBAL whose
    name line the stream cuts still imports its module there. The C
    unpickler fails at it.
  - GLOBAL, INST and STACK_GLOBAL are imports whatever their names are:
    find_class imports the module before it looks the name up, and a
    module name that is not an identifier is still a file name on
    sys.path. Only an empty module name, which fails in both unpicklers,
    is not. This makes an archive member of Python source a finding when
    its first words parse as GLOBAL or INST (`class` or `import` at its
    start, as in the `code/` members of a TorchScript zip). A module name
    with a NUL byte in it is an import too: CPython hands it to every
    finder on sys.meta_path before anything refuses it (3.10, 3.12 and
    3.14), and on 3.12 and 3.14 "os\x00" imports os.
  - A FRAME that runs past the STOP of its pickle, with bytes after the
    frame, is HIGH `pickle.opcode.frame_past_stop`: the pure-Python
    unpickler's next load starts at the end of the frame, the C
    unpickler's right after the STOP. `pickle.dumps` never writes one
    (none in 396 pickles and dump sequences at protocols 4 and 5 from both
    picklers, nor in the corpus). A frame that reaches the end of the
    stream leaves the pure-Python unpickler at its end, and the C one
    fails at a frame longer than the stream, so the walk on from the STOP
    covers both.
  - An opcode that starts inside a FRAME and ends past it, and a FRAME
    that starts inside another with bytes of it left and ends past it, are
    HIGH `pickle.opcode.frame_cut`. The pure-Python unpickler fails there.
    The C unpickler over a stream with no peek (a BytesIO, as torch.load
    reads data.pkl) drops what is left of the frame and reads on from the
    bytes after it, so it runs opcodes a parse in order does not see.
    pickle.dumps never writes either: it ends a frame before an opcode
    that would not fit, and writes a large argument outside any frame. A
    frame inside a frame that ends inside it, or past the end of the
    stream, is read the same way by the C unpickler and the scan, or
    fails both unpicklers.
  - Both unpicklers keep their memo from one load() to the next, so a
    loader that calls load() again on one Unpickler fetches with GET what
    an earlier pickle stored, and its MEMOIZE writes after the earlier
    keys. The pickles after the first are parsed with two models of the
    memo at once, a fresh Unpickler's and a reused one's, and what either
    imports is reported.
  - PERSID and BINPERSID are parsed through, as an unpickler with a
    persistent_load reads them, so the 'PK' of a zip does not end its
    pickle view.
  - The model of the stack fails where both unpicklers fail: an opcode
    that pops more items than there are above the topmost mark, a slice
    with no mark, STACK_GLOBAL over fewer than two items. A value the
    opcode does not fix the type of (what REDUCE, BUILD or NEWOBJ
    returns) may be a string, so a STACK_GLOBAL over it counts as a
    possible import.

Nothing analysed is never clean. Each of these is a HIGH finding, so it
blocks a gate at the default floor:
  - the input (or a whole decompressed stream) is neither a recognised
    container nor a pickle stream (`pickle.unrecognised_input`)
  - a pickle stream does not parse (`pickle.opcode.parse_error`)
  - a container does not decompress (`pickle.decompress_failed.<fmt>`)
  - an archive member that is a container is over the member cap
    (`pickle.archive_member_unscanned`)
  - an archive holds more entries than the member-count cap
    (`pickle.archive_too_many_members`), or a zip's central directory or
    a 7z's header is over its cap (`pickle.archive_directory_over_cap`)
  - a tar goes on past the point where tarfile stopped reading headers
    (a header that does not parse, or data after the end of the archive,
    `pickle.decompress_failed.tar`)
  - a gzip, bzip2, xz or zstd layer is over the stream cap
    (`pickle.stream_over_cap`)
  - pickles follow one another past the work budget
    (`pickle.stream_unscanned`, `pickle.archive_member_unscanned`)
  - a FRAME runs past its STOP (`pickle.opcode.frame_past_stop`)
  - the scan parses more opcodes than its budget
    (`pickle.scan_budget_exceeded`)
  - layers are nested deeper than the cap (`pickle.recursion_cap`)
  - an archive holds no file members (`pickle.archive_empty`). Entries
    with no data of their own (directories, links, devices) are counted in
    `n_members_not_data` and logged, not scanned. A tar entry of a type
    tarfile does not know is read by tarfile.extractfile as a regular
    file, so it is scanned as one.
  - an archive holds no pickle stream at all (`pickle.archive_no_pickle`)
  - an opcode runs past the end of its FRAME (`pickle.opcode.frame_cut`)
  - an .npy header cannot be read, or is longer than numpy's default cap
    of 10,000 bytes (`pickle.npy_header_unparsed`)
  - an .npy whose data np.load does not read as an array of a dtype that
    holds no object, of exactly shape times item size bytes with nothing
    after it (`pickle.npy_not_storage`)
  - a tar member torch.load reads in its legacy layout ('storages',
    'tensors') goes on past the layout, or needs a value the scan cannot
    read from its pickles (`pickle.legacy_layout_unscanned`), or a tar
    member of a name that loader reads ('sys_info', 'pickle', 'storages',
    'tensors') is a hard or symbolic link, whose target tarfile reads
    under the link's name (`pickle.legacy_layout_unscanned`)
  - a 7z entry py7zr reads as a link, or whose attributes have a reparse
    point bit or a unix link mode (`pickle.archive_link_entry`)
  - a 7z directory entry with a data stream, or a 7z entry whose unix
    mode and Windows attributes disagree about its type or name a type
    other than a file or a directory (`pickle.archive_entry_type_conflict`)

Every archive entry is read from the archive itself, in archive order, so
every entry of a repeated name is scanned. A 7z entry is written by py7zr
into a writer of its own, so no archive name reaches the file system, and
the bytes of every entry py7zr writes are scanned. py7zr writes no bytes
for a directory or a socket, and an archive where it writes fewer entries
than it lists as holding data is HIGH pickle.decompress_failed.7z. A
7z link or an entry of a type extractors may disagree on is HIGH (above).
The one loader modelled that reads members by name is torch's legacy tar
loader, which takes the last member of a name, and a link in one of its
names is HIGH (above).

np.load. A file or member that starts with the .npy magic is read as
np.load reads it: the header (format 1.0, 2.0 or 3.0, a Python literal of
descr, fortran_order and shape, at most 10,000 bytes) is parsed, and when
the dtype may hold objects (descr has an O, or is not a plain dtype
string), the bytes after the header are walked as the pickle
np.load(allow_pickle=True) unpickles, and reported, whatever they hold
("<npy data>"). Otherwise the .npy is storage, counted in
`n_members_skipped_storage`, only when its dtype is a plain number, bytes,
string, void or datetime type of a size numpy gives it, and its data is
exactly shape times item size bytes. Any other .npy is HIGH, and the walk
of it as a pickle and as a zip goes on. The walk from the start ends at
its first byte, the magic's 0x93, which both unpicklers fail on.

torch's legacy tar. torch.load of a tar reads the members 'storages' and
'tensors' as pickles and raw bytes by recorded sizes (a count pickle, then
per storage an arguments pickle, an 8-byte element count and the elements,
then a storage views pickle, and per tensor an arguments pickle and a
record of sizes). Pickle after pickle stops at the first raw bytes, so such
a member is also walked in that layout, and every pickle in it is reported
("<legacy layout>").

How a member is read. A member no longer than 64 KiB is read whole and
walked. A longer member whose first bytes show a container is read whole
up to the member cap and walked (over the cap it is unscanned, above). Any
other member is parsed as it is read, pickle after pickle from its start,
keeping nothing and skipping arguments longer than 1 MiB, then read to its
end so the archive reader checks it (a bad CRC-32 or deflate stream inside
it is still `pickle.decompress_failed.zip`). The walk is the same under the
member cap and over it, so the same bytes get the same answer. The member
is a pickle, and its findings are reported, when its first parse reaches
STOP, names an import, opens with a pickle protocol header, or its name
ends in .pkl, .pickle, .pck, .pt, .pth, .ckpt or .joblib (a name can make
a member a pickle, never storage). Otherwise it is tensor storage: not a
finding, counted in `n_members_skipped_storage` and logged in
`layers_walked` as `<member>=storage`. Its last 64 KiB are kept, and a
member that ends with a zip end record is walked as a zip as well (read
again under the cap, HIGH `pickle.archive_member_unscanned` over it).

What is held in memory: one member at a time. A member up to 64 KiB, or a
container member up to the member cap (a member read up to the 256 MiB cap
peaked at about 300 MiB, zip or tar, and a 7z member of 1.5 GiB, which
py7zr writes to disk before it is read, peaked at about 550 MiB). A
member or
file that is parsed as it
is read holds one argument of at most 1 MiB and its last 64 KiB. A member
that is itself a container is held while it is walked, so nested layers
hold one member each: at most 4 of up to 256 MiB, plus the zip records
above. A decompressed layer is on disk, up to 1 GiB each.

Findings are capped too: a stream lists at most 100 and a scan at most
1000, plus the first finding of every other rule id and severity, so a
repeat of one rule never hides a different one. The rest are counted in
n_findings_not_listed and findings_not_listed (by rule id). n_findings, the
severity and the exit code are those with every finding listed.

DOES NOT catch (documented honest limitations):
  - Encrypted pickles. Defender's loader is the right place to refuse;
    a scanner can't decrypt what it doesn't have keys for.
  - Pickles whose payload is reached via legitimate-looking operations
    that the loader then triggers later (deferred-execution attacks).
  - Custom torch operators that wrap dangerous calls inside an allowed
    op type. Mitigated by flagging ALL GLOBAL outside the allow-list,
    not just specific bad modules.
  - Compression formats not yet recognised by header magic. Such input is
    reported as unrecognised (HIGH), not scanned.
  - Pickles are parsed one after another only until one fails to parse,
    as the unpickler stops there. A pickle placed after raw bytes that do
    not parse is not reached, and is not reached by repeated pickle.load
    calls either: a loader that seeks past raw bytes to a later pickle
    could run one this scan does not see. The one such loader modelled is
    torch.load of the legacy tar layout (above). torch's legacy single
    file stops reading after its storages, so nothing after them runs.
  - zip views are found with the scanner's own zipfile. The zipfile of
    another Python version can read a ZIP64 end record differently (3.12
    trusts what 3.10 and 3.14 check). Where this one raises, the file is
    HIGH (above), but where both open it with different values, only this
    one's reading is walked.
  - Members of a multi-member archive (zip, tar, 7z) that are neither a
    container nor a pickle by the rules above are recorded as unknown or
    storage and not flagged, since archives routinely hold tensor data and
    metadata.
  - Tensor storage is recognised by content, so a storage member whose
    bytes happen to read as a pickle is reported: one whose first two bytes
    are a protocol 2 to 5 header (80 02 to 80 05), which is taken as a
    pickle by its magic and whose parse then fails (HIGH
    `pickle.opcode.parse_error`), one whose parse names an import, or one
    whose pickles after the first run past the work budget. For random
    uint8 data the header case is 1 in 65,536 members for each of the four
    headers, 4 in 65,536 in all: of 1,000 random members given such a
    header, 994 were HIGH (the blind verifier measured 995 and 996). A
    member that opens with the gzip magic (1f 8b, 1 in 65,536) is HIGH
    `pickle.decompress_failed.gzip`. On 15,000 fixed-seed random 3 MiB
    members (uint8, fp16 and fp32) in torch-like zips, at the default
    member cap and with it lowered to 1 MiB, none was HIGH, and a positive
    control with the canary in front of the same members was HIGH for all
    15,000. On small zips of one import-free data.pkl and one random member
    of 1.5 KB to 1 MB (most under 64 KiB), 16 of 45,000 were HIGH over 3
    seeds (8, 4 and 4 of 15,000, about 1 in 2,800), and the blind verifier
    found 1 to 5 of 15,000: 4 by the gzip magic, 3 by 80 0N, 8 in the
    pickle view of the zip file itself, and 1 by a random FRAME (since
    fixed). That view parses the zip's local header, the small data.pkl
    and the first KB of the random member as pickle opcodes, and random
    opcodes reach a STACK_GLOBAL over values the model does not know
    (results of REDUCE or BUILD). It is the view pickle.load takes of the
    file with a persistent_load, which reads the 'PK' of the header, so it
    is kept: a file that is a zip and a pickle at once is the shape it
    catches, and one of those values can be a string. In the 3 MiB set the
    member sits far from the start of the zip, so its bytes never reach
    that view.
  - A torch legacy file (one raw file of pickles and storage) is parsed
    past its last pickle into raw storage, which begins with an 8-byte
    element count. When the first byte of that count is GLOBAL or INST
    (c or i) and the bytes after it read as UTF-8, as zeros do, a loader
    calling pickle.load again there would import a module, so the file is
    HIGH. Of 2,000 legacy-layout files (500 each of zero, random uint8,
    fp16 and fp32 storage), 1 zero-storage file was HIGH this way with one
    seed, and 1 of 12,000 over 6 other seeds, so the rate depends on the
    sizes the seed picks. The module name such an INST reads has NUL bytes
    in it, and CPython hands it to the finders on sys.meta_path before it
    fails, so it stays an import.
  - The model of the unpickler's stack and memo is bounded (about a
    million entries each). A STACK_GLOBAL whose names come from state the
    model has forgotten is reported as unresolvable (HIGH), so a very large
    benign pickle at protocol 4 or 5 can be flagged.
  - 7z entries are written by py7zr to files of their own in a temporary
    directory before the member cap is applied, so a 7z decompression bomb
    is bounded by free disk space, not by the cap, and py7zr holds memory
    of its own (a 1.5 GiB member peaked at about 550 MiB, and the header
    of 990,000 entries at 1.1 GB). A 7z's header ("next header") is checked
    against the 256 MiB cap before py7zr reads it: py7zr reads a header
    that is not encoded into memory whatever its size (bounded only by the
    file size), and limits only an encoded one (256 MiB decoded) and the
    entry count (2**23), from py7zr 1.1.4 on. With an older py7zr a 7z is
    not unpacked and is HIGH `pickle.decompress_failed.7z`.
  - zstd is decompressed only where Python has compression.zstd (3.14).
    Elsewhere a zstd layer is HIGH `pickle.decompress_failed.zstd`.
  - A decompressed layer, and any archive inside one, is written to the
    temporary directory (up to 1 GiB a layer, up to 4 layers deep). A
    layer that does not fit there is HIGH `pickle.decompress_failed.<fmt>`.

  - Archives that hold Python source are HIGH, such as TorchScript zips
    (code/*.py members), whose first words parse as GLOBAL or INST. A
    module of any name can be imported when a file of that name is on
    sys.path, so no name is cleared.

Allow-list philosophy: deny-by-default. We allow a small set of common,
well-known safe modules (builtins primitives and their Python 2
`__builtin__` names, `_codecs.encode`, collections, torch core, numpy
reconstruction). Anything else is FLAGGED: the defender can review it and
either accept it (extend the allow-list locally) or reject it. No allowed
callable deserialises or loads its argument:
torch.storage._load_from_bytes, which runs torch.load on its argument, was
allowed and was removed. Two allowed callables import a module the
argument names: `_codecs.encode` and `bytes` given a str and an encoding
look the encoding up, which imports encodings.<name> when that codec is
not loaded yet, and runs any codec search function the loader has
registered.

Stdlib + py7zr only. py7zr is a HARD dependency (declared in
pyproject.toml); without it the nullifAI claim would silently fail on
default install.
"""
from __future__ import annotations

import ast
import bz2
import codecs
import collections
import contextvars
import functools
import gzip
import io
import lzma
import os
import pickle
import pickletools
import re
import stat
import struct
import tarfile
import tempfile
import warnings
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from weightprobe import _fs
from weightprobe.errors import CouldNotRead

# Python 3.14 has a zstd decompressor. Without it a zstd layer is reported
# as not decompressed, never passed over.
try:
    from compression import zstd as _zstd
except ImportError:
    _zstd = None

# py7zr is a hard dep; if the import fails the install is broken.
try:
    import py7zr
    import py7zr.archiveinfo
    _HAS_7Z = True
except ImportError:
    _HAS_7Z = False
# py7zr 1.1.4 is the first release that limits a 7z header (2**23 entries,
# 256 MiB decoded). An older one reads a header of any size into memory,
# so a 7z is not unpacked with it.
_PY7ZR_BOUNDED = _HAS_7Z and hasattr(py7zr.archiveinfo, "MAX_HEADER_SIZE")

__all__ = [
    "PickleFinding",
    "PickleDeepReport",
    "scan_pickle_deep",
    "detect_format",
]


# ─── Configuration ─────────────────────────────────────────────────────────

# Maximum decompression recursion depth (tar.gz wrapping a tar wrapping a
# pickle is depth 3; depth 4 is the safety buffer; zip-bomb attacks tend
# to nest much deeper).
_MAX_DEPTH = 4

# The member cap: the most bytes of one archive member held in memory
# (256 MiB). It applies to each member, never to the archive as a whole.
# Members are read one at a time, so memory is bounded by this cap (and the
# member-count cap below) and not by the size of the archive: a torch.save
# zip of many GB is scanned member by member. Real model weights live in
# tensor storage members, which are recognised by their content and read
# through without being held (see _read_member), so the cap matters only
# for a member that may be a pickle or a container.
_MAX_EXTRACTED_BYTES = 256 * 1024 * 1024

# Bytes read from the start of an archive member before its kind is decided
# (64 KiB). A member no longer than this is read whole. A longer one whose
# first bytes show a container is read whole up to the member cap, and any
# other is parsed as it is read (see _read_member).
_SNIFF_BYTES = 64 * 1024

# The member-count cap: the most entries one zip, tar or 7z archive may
# hold (1,000,000, directories and links included). The archive readers
# keep a record for every entry (zipfile about 600 bytes each), so without a
# cap memory grows with the entry count: 4 million empty members in a 374 MB
# zip used 2.7 GB. A torch.save zip has one member per tensor storage plus
# about five, so a single model file holds at most tens of thousands, and
# an optimizer state saved beside a large mixture-of-experts model (two or
# three storages per parameter tensor) a few hundred thousand. The cap is
# several times that, and keeps zipfile's records at the cap (606 MiB
# measured) of the same order as the other bounds: about 300 MiB for one
# member at the member cap, up to 1 GiB for a gzip, bzip2 or xz layer.
# tarfile's records are not kept (see _iter_members). A zip's entries are counted from its central
# directory before zipfile reads it, a tar's as tarfile reads its headers,
# and a 7z's from the header py7zr has read, before anything is extracted.
_MAX_ARCHIVE_MEMBERS = 1_000_000

# The most bytes a zip's central directory may take (256 MiB). zipfile
# reads the whole directory into memory and keeps every name, extra field
# and comment in it, so it is checked before zipfile opens the archive. A
# torch.save entry takes about 100 bytes, so a directory at the member-count
# cap takes about 100 MB.
_MAX_ZIP_DIRECTORY_BYTES = 256 * 1024 * 1024

# The most opcode bytes parsed for the pickles after the first in one view
# (4 MiB, see _walk_sequence). A loader that calls pickle.load again runs
# the next pickle, so they are parsed too, and random tensor data after a
# legacy torch file's pickles fails to parse within a few hundred bytes.
# Long arguments are skipped and not counted. A parse that runs out of this
# budget is HIGH (see _unscanned_rest), wherever it ran out, never clean. The
# first pickle of a view has no budget of its own: it is bounded by the
# scan's opcode budget (_MAX_SCAN_OPCODES).
_STREAM_PARSE_BUDGET = 4 * 1024 * 1024

# The most entries kept in layers_walked (1000). Further entries are only
# counted, in n_layers_not_listed, so the report does not grow with the
# number of members.
_MAX_LAYERS_LISTED = 1000

# The most findings kept for one pickle stream (100) and for one scan
# (1000). A stream gets one finding per unsafe opcode, and pickle memoizes
# an import it repeats, so a stream with more than a hundred findings is
# one built to repeat them: 400,000 GLOBALs in a 21 KB zip made 400,000
# findings, 595 MiB of memory and 145 MB of JSON. Past the cap a finding
# is still kept when its rule id (at its severity) has not been kept yet,
# so a different kind of finding is never hidden behind repeats of one
# kind, and the severity and exit code are what they would be without the
# cap. The others are counted, by rule id, in n_findings_not_listed and
# findings_not_listed.
_MAX_FINDINGS_PER_STREAM = 100
_MAX_FINDINGS_PER_SCAN = 1000

# Storage members are read to their end in chunks of this size and the
# bytes discarded (1 MiB), so the archive reader checks each one (a zip
# member's CRC-32, the end of its deflate stream, a tar member's length).
_DRAIN_CHUNK = 1 << 20

# The most opcodes one scan parses, over every member and every view (20
# members of 8 MiB of inert pickles in a 165 KB zip took 195 s before
# there was a budget). Each archive entry costs it _MEMBER_CHARGE more, as
# reading entries costs time too: with entries not charged, a small archive
# of many members still took minutes. Past it the scan stops and is HIGH
# pickle.scan_budget_exceeded. A scan of nothing but opcodes reaches it
# after 16 to 18 s on Python 3.10 and 10 to 12 s on 3.12 here, and up to
# 29 s on 3.10 in the blind verifier's runs. A torch.save zip parses a few opcodes per storage
# member and its data.pkl, far below it.
_MAX_SCAN_OPCODES = 16_000_000

# What each archive entry costs the scan's budget, in opcodes (F9). Reading
# an entry costs the archive reader about as much as parsing 20 to 30
# opcodes (about 41 microseconds a tar.xz entry and 22 a zip entry on
# Python 3.10, 27 and 19 on 3.12), and a small archive can hold many: a
# 65 KB tar.xz of tars of 4,000,000 one-byte members in all took 144 s on
# 3.10, as the member cap counts the entries of one archive, not of all.
# At 50 an entry, the budget runs out after 320,000 entries with no
# opcodes, about 13 s on 3.10.
_MEMBER_CHARGE = 50

# How far from the end of a file zipfile looks for its end record (the
# record and the longest comment).
_ZIP_TAIL = (1 << 16) + 22

# Bytes some C library treats as white space in some locale CPython runs
# under: strtol and strtod skip them before a number (macOS accepts 0xa0
# in the default locale). A numeric line argument is read as accepted when
# it parses once they are stripped from its ends.
_LOCALE_SPACE = b"\t\n\x0b\x0c\r \x85\xa0"

# The opcodes left in the scan's budget (see _MAX_SCAN_OPCODES), a
# one-item list, or None outside scan_pickle_deep.
_SCAN_WORK = contextvars.ContextVar("weightprobe_pickle_scan_work", default=None)


class _ScanBudgetExceeded(Exception):
    """The scan parsed _MAX_SCAN_OPCODES opcodes. Not a parse error."""

# Maximum output read from one gzip, bzip2 or xz layer (1 GiB). This is a
# memory bound, not a scan limit: gzip.decompress and its relatives have no
# output limit, so a small crafted stream could otherwise expand until the
# machine runs out of memory. It is separate from, and larger than, the
# member cap above, because 0.5.0 scanned a single stream of any size and a
# benign pickle bigger than 256 MB under gzip was clean there.
_MAX_STREAM_BYTES = 1024 * 1024 * 1024

# Archive members whose name says a loader will unpickle them. torch.load
# reads <prefix>/data.pkl from a zip. Such a member that does not parse is
# reported, whatever the parse failure was.
_PICKLE_MEMBER_NAME = re.compile(
    r"\.(?:pkl|pickle|pck|pt|pth|ckpt|joblib)\Z", re.IGNORECASE)

# Safe-module allow-list for pickle GLOBAL opcodes. Anything outside this
# list triggers a HIGH finding. The list is INTENTIONALLY CONSERVATIVE —
# extending it locally is the defender's choice; the upstream default is
# narrow on purpose.
_SAFE_PICKLE_MODULES = frozenset({
    # Python primitives — no execution risk.
    "builtins.dict", "builtins.list", "builtins.tuple", "builtins.set",
    "builtins.frozenset", "builtins.bytes", "builtins.bytearray",
    "builtins.complex", "builtins.range", "builtins.slice",
    # The Python 2 spelling of each builtin above. pickle.dumps at protocols
    # 0 to 2 writes these names (range as __builtin__.xrange) so that Python
    # 2 can load the pickle, and the unpickler maps them back to builtins.
    # torch.save writes protocol 2 by default.
    "__builtin__.dict", "__builtin__.list", "__builtin__.tuple",
    "__builtin__.set", "__builtin__.frozenset", "__builtin__.bytes",
    "__builtin__.bytearray", "__builtin__.complex", "__builtin__.range",
    "__builtin__.xrange", "__builtin__.slice",
    # How protocols 0 to 2 rebuild a bytes value: _codecs.encode(text,
    # "latin1"). Only encode is allowed. With the standard codec search, a
    # codec name selects only a module of the encodings package.
    "_codecs.encode",
    # collections.
    "collections.OrderedDict", "collections.defaultdict", "collections.deque",
    "collections.Counter", "collections.namedtuple",
    # torch core (model state-dict reconstruction). These are the ops
    # torch.load itself uses; legitimate model files cannot avoid them.
    "torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_tensor_v3",
    "torch._utils._rebuild_parameter", "torch._utils._rebuild_qtensor",
    "torch._utils._rebuild_sparse_tensor",
    "torch._utils._rebuild_sparse_csr_tensor",
    "torch.HalfStorage", "torch.FloatStorage", "torch.DoubleStorage",
    "torch.LongStorage", "torch.IntStorage", "torch.ShortStorage",
    "torch.CharStorage", "torch.ByteStorage", "torch.BoolStorage",
    "torch.BFloat16Storage", "torch.QUInt8Storage", "torch.QInt8Storage",
    "torch.QInt32Storage", "torch.Tensor", "torch.nn.Parameter",
    "torch.storage.UntypedStorage",
    "torch.Size",
    # numpy reconstruction.
    "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar",
    "numpy.ndarray", "numpy.dtype",
    "numpy.dtypes.Float32DType", "numpy.dtypes.Float64DType",
    "numpy.dtypes.Int32DType", "numpy.dtypes.Int64DType",
    # safetensors (rare; usually paired with the binary tensor format).
    "safetensors.numpy._np_dtype_to_safetensors_dtype",
    # NumPy 2.x renamed numpy.core.* to numpy._core.*. Both forms are
    # legitimate; include both for forward/backward compatibility.
    "numpy._core.multiarray._reconstruct", "numpy._core.multiarray.scalar",
    "numpy._core.numeric._frombuffer",
    "numpy._core.multiarray.ndarray",
})

# Opcodes that introduce a callable into the unpickler. Any of these
# whose target module.attr is NOT in _SAFE_PICKLE_MODULES is flagged.
_DANGEROUS_OPCODES = frozenset({
    "GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "BUILD", "REDUCE",
})


# ─── Format detection by magic bytes ──────────────────────────────────────

# Each entry: (magic_offset, magic_bytes, label, decompressor_callable_or_None).
# decompressor_callable: bytes -> bytes  (None means we walk the contents
# differently — e.g. tar, zip).
_FORMAT_MAGICS = [
    (0, b"\x1f\x8b", "gzip", "gzip"),
    (0, b"BZh", "bzip2", "bzip2"),
    (0, b"7z\xbc\xaf\x27\x1c", "7z", "7z"),
    (0, b"\xfd7zXZ\x00", "xz", "xz"),
    (0, b"PK\x03\x04", "zip", "zip"),
    # A zip with no members is only its end-of-central-directory record.
    (0, b"PK\x05\x06", "zip", "zip"),
    (257, b"ustar", "tar", "tar"),
    # Raw pickle protocol headers. Protocol 2+ starts with a PROTO opcode.
    # Protocols 0 and 1 have no header and may start with any opcode, so
    # they are recognised by parsing instead (see _probe_pickle).
    (0, b"\x80\x02", "pickle_p2", None),
    (0, b"\x80\x03", "pickle_p3", None),
    (0, b"\x80\x04", "pickle_p4", None),
    (0, b"\x80\x05", "pickle_p5", None),
]


@dataclass
class PickleFinding:
    severity: str
    rule_id: str
    reason: str
    location: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PickleDeepReport:
    file_path: str
    detected_format: str  # gzip, bzip2, 7z, xz, zip, tar, pickle_p4, unknown
    layers_walked: list[str] = field(default_factory=list)
    pickle_streams_scanned: int = 0
    findings: list[PickleFinding] = field(default_factory=list)
    # All findings, listed or not.
    n_findings: int = 0
    # Archive members recognised as tensor storage by their content and never
    # loaded into memory. Each one is also in layers_walked as
    # "<member>=storage", unless the list is full.
    n_members_skipped_storage: int = 0
    # Layers walked past the first _MAX_LAYERS_LISTED, counted but not
    # listed in layers_walked.
    n_layers_not_listed: int = 0
    # Findings past the caps (_MAX_FINDINGS_PER_STREAM and
    # _MAX_FINDINGS_PER_SCAN), counted but not listed in findings, in all
    # and by rule id. Each rule id counted here has at least one finding in
    # the list.
    n_findings_not_listed: int = 0
    # Archive entries with no data of their own (directories, links,
    # devices), counted and logged in layers_walked, not scanned.
    n_members_not_data: int = 0
    findings_not_listed: dict = field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        return self.n_findings == 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["findings"] = [f.to_dict() for f in self.findings]
        d["is_clean"] = self.is_clean
        return d


class _Findings(list):
    """A list of findings that keeps at most `cap` of them, plus the first
    of each (rule id, severity) seen after that, and counts the rest by
    rule id in `not_listed`. What it holds is bounded by the cap and the
    number of rule ids, whatever the input."""

    def __init__(self, cap: int):
        super().__init__()
        self.cap = cap
        self._kinds: set = set()
        self.not_listed: collections.Counter = collections.Counter()

    def append(self, finding) -> None:
        kind = (finding.rule_id, finding.severity)
        if len(self) < self.cap or kind not in self._kinds:
            self._kinds.add(kind)
            super().append(finding)
        else:
            self.not_listed[finding.rule_id] += 1

    def extend(self, findings) -> None:
        for finding in findings:
            self.append(finding)
        self.not_listed.update(getattr(findings, "not_listed", {}))


# What a pickle parse can raise on input that is not a well-formed stream.
# The readers raise ValueError for most problems (UnicodeDecodeError is a
# ValueError). The others are listed so that a malformed stream is a
# finding and never a traceback.
_PARSE_ERRORS = (
    ValueError, pickle.UnpicklingError, EOFError, IndexError, struct.error,
    OverflowError,
)


# ─── Opcode parsing that matches the unpickler ────────────────────────────
#
# pickletools.genops is stricter than pickle.load for some line-based
# arguments, so a stream could stop parsing in the scanner at an opcode the
# unpickler accepts, and everything after it (an import, a REDUCE) went
# unscanned. Known cases: INT and LONG are read by the unpickler with base 0
# (int(s, 0) in pickle.py, strtol and PyLong_FromString in _pickle.c), so
# "0x1" is accepted, and _pickle.c reads a numeric line (INT, LONG, FLOAT,
# PUT, GET) as a C string, so it stops at a NUL byte. pickletools reads
# base 10 and the whole line. Python 3.10's
# pickletools also decodes STRING and GLOBAL arguments as ASCII and applies
# escape decoding to GLOBAL names, where the unpickler decodes them as UTF-8
# with no escapes. The readers below accept everything the unpickler
# accepts for those opcodes. Accepting more than the unpickler only means
# the scanner reads further than a load would, which never hides a finding.

_OPCODES = {op.code.encode("latin-1"): op for op in pickletools.opcodes}

def _read_line(f, utf8: bool = False):
    """A line argument without its newline. A _StreamProbe reads it itself,
    and gives _LARGE for a line longer than _LARGE_ARG (see read_line_arg)."""
    reader = getattr(f, "read_line_arg", None)
    if reader is not None:
        return reader(utf8)
    return _line_at(f.readline())


def _line_at(line: bytes) -> bytes:
    """The argument of a line `line` read up to a newline or the end of the
    stream. The C unpickler fails on a line the stream ends inside, but the
    pure-Python one reads it as readline() gave it, less its last byte, and
    goes on: a GLOBAL whose name line the stream cuts, or whose name line
    is missing (b"" less its last byte is b""), still imports its module."""
    return line[:-1]


def _line_forms(s: bytes) -> list[bytes]:
    """The forms of a numeric line argument some unpickler may read: the
    whole line, the part the C unpickler sees (up to its first NUL), and
    each of those with the bytes of _LOCALE_SPACE stripped from its ends."""
    forms = []
    for form in _as_c_string(s):
        forms.append(form)
        stripped = form.strip(_LOCALE_SPACE)
        if stripped != form:
            forms.append(stripped)
    return forms


def _as_c_string(s: bytes) -> list[bytes]:
    """The forms of a line argument to try: the whole line, and the part the
    C unpickler sees, which ends at the first NUL byte."""
    return [s, s.split(b"\x00", 1)[0]] if b"\x00" in s else [s]


# The syntax of int(text, 10) and int(text, 0) for bytes (and so of
# PyLong_FromString, which the C unpickler calls), checked without
# converting: Python 3.10.7 and later refuse to convert more than
# sys.get_int_max_str_digits() decimal digits (4300 by default), a limit a
# loader can turn off (PYTHONINTMAXSTRDIGITS=0) and Python 3.10.0 to 3.10.6
# do not have. A conversion here made the verdict depend on the scanner's
# own Python and environment: an INT of 5000 digits stopped the parse, and
# the canary after it was cleared, where a loader without the limit ran it
# (F8). The C unpickler's strtol accepts a subset of these, so accepting
# them all reads at least as far as either unpickler.
_INT_SPACE = rb"[ \t\n\r\x0b\x0c]*"
_INT_BASE10 = re.compile(_INT_SPACE + rb"([+-]?)([0-9](?:_?[0-9])*)" + _INT_SPACE + rb"\Z")
_INT_BASE0 = re.compile(
    _INT_SPACE + rb"([+-]?)(0[xX](?:_?[0-9a-fA-F])+|0[oO](?:_?[0-7])+"
    rb"|0[bB](?:_?[01])+|0(?:_?0)*|[1-9](?:_?[0-9])*)" + _INT_SPACE + rb"\Z")
# Decimal digits converted with int(), well under the smallest limit Python
# allows (640), so the conversion never depends on the limit.
_INT_DIGITS_CONVERTED = 600


def _int_key(text: bytes):
    """The value of `text` as int(text, 10) or int(text, 0) reads it, or
    None when neither accepts it. A decimal of more than
    _INT_DIGITS_CONVERTED significant digits is returned as a tuple that
    stands for its value (a memo key compares equal to the same number
    however it was written), never converted."""
    m = _INT_BASE10.match(text)
    if m is None:
        m = _INT_BASE0.match(text)
        if m is None:
            return None
        if m.group(2)[1:2] in (b"x", b"X", b"o", b"O", b"b", b"B"):
            # A power-of-two base, which the digit limit does not cover.
            return int(m.group(1) + m.group(2), 0)
    sign = -1 if m.group(1) == b"-" else 1
    digits = m.group(2).replace(b"_", b"").lstrip(b"0") or b"0"
    if len(digits) <= _INT_DIGITS_CONVERTED:
        return sign * int(digits)
    return ("int", sign, digits)


# Up to Python 3.13 the C unpickler reads an INT line with strtol(s, 0)
# first, and reads the digits after a leading 0 as octal (010 is 8), where
# the pure-Python one's int(s, 0) refuses them, and Python 3.14 reads both
# as base 10 (10). "01" is True in all of them (N2).
_INT_C_OCTAL = re.compile(_INT_SPACE + rb"[+-]?0[0-7]*[1-7][0-7]*\Z")


def _read_int_arg(f, long_form: bool = False, c_octal: bool = False):
    """Base 10 or base 0, as INT and LONG accept both (a PUT or GET index
    reads as base 10, and base 0 only accepts more). See _int_key. With
    `c_octal` (INT), a line the two unpicklers read differently (see
    _INT_C_OCTAL) gives a tuple, never an int."""
    s = _read_line(f)
    if s is _LARGE:
        return _LARGE
    if c_octal and s != b"01" and _INT_C_OCTAL.match(_as_c_string(s)[-1]):
        return ("int", "c_octal", s[:40])
    for form in _line_forms(s):
        for text in ((form, form[:-1]) if long_form and form.endswith(b"L") else (form,)):
            key = _int_key(text)
            if key is not None:
                return key
    raise ValueError(f"invalid integer argument {s[:40]!r}")


def _read_float_arg(f) -> float:
    s = _read_line(f)
    if s is _LARGE:
        return _LARGE
    for form in _line_forms(s):
        try:
            return float(form)
        except ValueError:
            pass
    raise ValueError(f"invalid float argument {s[:40]!r}")


# The C unpickler strips trailing bytes up to ' ' from a STRING line, as
# signed chars, so 0x80 to 0xff go too.
_C_STRING_TRAILING = bytes(range(0x21)) + bytes(range(0x80, 0x100))


def _read_string_arg(f):
    s = _read_line(f)
    if s is _LARGE:
        return _LARGE
    for form in (s, s.rstrip(_C_STRING_TRAILING), s.strip(_LOCALE_SPACE)):
        if len(form) >= 2 and form[:1] in (b"'", b'"') and form[-1:] == form[:1]:
            # An invalid escape warns (DeprecationWarning), and under
            # -W error or PYTHONWARNINGS=error the warning raised and the
            # scan stopped, where a loader without that setting runs on.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return codecs.escape_decode(form[1:-1])[0].decode("latin-1")
    raise ValueError("the STRING opcode argument must be quoted")


def _read_unicode_arg(f):
    s = _read_line(f)
    if s is _LARGE:
        return _LARGE
    return str(s, "raw-unicode-escape")


def _read_name_pair_arg(f) -> tuple:
    """(module, name) of GLOBAL or INST, each a str, or _LARGE for a line
    longer than _LARGE_ARG. Decoded as UTF-8, as both unpicklers do. An
    empty module name fails in both before anything is imported."""
    module = _read_line(f, utf8=True)
    if module == b"":
        raise ValueError("empty module name")
    module = module if module is _LARGE else module.decode("utf-8")
    name = _read_line(f, utf8=True)
    name = name if name is _LARGE else name.decode("utf-8")
    return (module, name)


def _read_persid_arg(f):
    s = _read_line(f)
    return s if s is _LARGE else s.decode("latin-1")


_ARG_READERS = {
    "INT": lambda f: _read_int_arg(f, c_octal=True),
    "LONG": lambda f: _read_int_arg(f, long_form=True),
    "PUT": _read_int_arg,
    "GET": _read_int_arg,
    "FLOAT": _read_float_arg,
    "STRING": _read_string_arg,
    "GLOBAL": _read_name_pair_arg,
    "INST": _read_name_pair_arg,
    "PERSID": _read_persid_arg,
    "UNICODE": _read_unicode_arg,
}


# Opcodes whose argument is a length, then that many bytes: (struct format
# of the length, its size).
_LENGTH_PREFIXED = {
    "BINSTRING": ("<i", 4), "BINBYTES": ("<I", 4), "BINUNICODE": ("<I", 4),
    "LONG4": ("<i", 4), "BINUNICODE8": ("<Q", 8), "BINBYTES8": ("<Q", 8),
    "BYTEARRAY8": ("<Q", 8),
}

# In a streaming parse (see _StreamProbe), a length-prefixed argument longer
# than this is skipped, not read into memory (1 MiB).
_LARGE_ARG = 1 << 20


class _LargeArg:
    """The value of an argument a streaming parse skipped. A skipped string
    is modelled as unknown, so a STACK_GLOBAL over it counts as a possible
    import (see _simulate). A skipped bytes value is a non-string."""
    __slots__ = ()
    def __repr__(self):
        return "<skipped argument>"
_LARGE = _LargeArg()


def _read_length_prefixed(f, op):
    """The argument of a length-prefixed opcode, for a stream that can skip.
    A long argument is skipped without its bytes being checked, so the parse
    goes on at least as far as the unpickler's would."""
    fmt, size = _LENGTH_PREFIXED[op.name]
    raw = f.read(size)
    if len(raw) != size:
        raise ValueError(f"{op.name}: the length is cut short")
    (n,) = struct.unpack(fmt, raw)
    if n < 0:
        raise ValueError(f"{op.name}: negative length")
    if n > _LARGE_ARG:
        if f.skip(n) != n:
            raise ValueError(f"{op.name}: the argument runs past the end of the stream")
        return _LARGE
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"{op.name}: the argument runs past the end of the stream")
    if op.name in ("BINUNICODE", "BINUNICODE8"):
        return str(data, "utf-8", "surrogatepass")
    if op.name == "BINSTRING":
        return data.decode("latin-1")
    return data


def _genops(f):
    """Yield (opcode, arg, pos) like pickletools.genops, with the argument
    readers above, from the binary stream `f`. Parses only: nothing is
    unpickled. When `f` has a `skip` method (a _StreamProbe), long
    length-prefixed arguments are skipped instead of read."""
    skips = hasattr(f, "skip")
    while True:
        pos = f.tell()
        code = f.read(1)
        op = _OPCODES.get(code)
        if op is None:
            if not code:
                raise ValueError("pickle exhausted before seeing STOP")
            raise ValueError(f"at position {pos}, opcode {code!r} unknown")
        reader = _ARG_READERS.get(op.name)
        if skips and op.name in _LENGTH_PREFIXED:
            arg = _read_length_prefixed(f, op)
        elif reader is not None:
            arg = reader(f)
        elif op.arg is None:
            arg = None
        else:
            arg = op.arg.reader(f)
        yield op, arg, pos
        if op.name == "STOP":
            return


@dataclass
class _Probe:
    """What a parse-only pass over some bytes saw. Nothing is unpickled."""
    reached_stop: bool
    max_proto: int       # highest protocol among the opcodes parsed
    named_import: bool   # GLOBAL, INST or STACK_GLOBAL naming an importable target
    error: str           # why the parse stopped early, or ""
    findings: list = field(default_factory=list)
    # Stream position when the parse stopped. A parse that failed at the end
    # of the bytes it was given may have read past them: given more bytes,
    # it could have gone on.
    end_pos: int = 0
    # The STOP has a value to return. A STOP over an empty stack, or right
    # after a MARK, fails in the unpickler ("unpickling stack underflow")
    # before anything is returned.
    stop_on_value: bool = False
    # (memo, memo floor) of the loader that keeps one Unpickler for every
    # load, for the next pickle (see _simulate's `carried`).
    memo_state: tuple | None = None


def _probe_pickle(data: bytes) -> _Probe:
    """Parse `data` as a pickle opcode stream, without unpickling it."""
    return _simulate(data, "")


def _headerless_label(probe: _Probe) -> str:
    return f"pickle_p{probe.max_proto}" if probe.max_proto <= 1 else "pickle_headerless"


def _magic_format(data: bytes) -> str | None:
    for offset, magic, label, _ in _FORMAT_MAGICS:
        if len(data) > offset + len(magic) and data[offset:offset + len(magic)] == magic:
            return label
    return None


def _is_zstd(data: bytes) -> bool:
    """A zstd frame, or a zstd skippable frame, starts `data`."""
    return (data[:4] == b"\x28\xb5\x2f\xfd"
            or (len(data) >= 4 and 0x50 <= data[0] <= 0x5F
                and data[1:4] == b"\x2a\x4d\x18"))


def _is_tar_header(data: bytes) -> bool:
    """The first 512 bytes of `data` are a tar header with a valid checksum,
    as tarfile checks it. A v7 tar has no ustar magic, so the checksum is
    what tarfile itself goes by."""
    if len(data) < tarfile.BLOCKSIZE:
        return False
    block = data[:tarfile.BLOCKSIZE]
    if block.count(0) == tarfile.BLOCKSIZE:
        return False
    try:
        checksum = tarfile.nti(block[148:156])
    except tarfile.HeaderError:
        return False
    return checksum in tarfile.calc_chksums(block)


def _container_views(data: bytes) -> list[str]:
    """Every container format `data` is valid as, from its first bytes. A
    file can be two at once: a tar header can open with the magic of a
    gzip or a zstd skippable frame, so gzip.open reads one archive and
    tarfile.open(mode="r:") another. Each view a loader could take is
    walked. A tar is recognised by its ustar magic or by a valid header
    checksum, so a v7 tar is not taken for a pickle."""
    views = []
    label = _magic_format(data)
    if label is not None and not label.startswith("pickle_"):
        views.append(label)
    if _is_zstd(data):
        views.append("zstd")
    if "tar" not in views and _is_tar_header(data):
        views.append("tar")
    return views


def detect_format(data: bytes) -> str:
    """Detect the format of `data`. Returns one of: gzip, bzip2, 7z, xz,
    zstd, zip, tar, pickle_pN (N=0-5), pickle_headerless, or 'unknown'.

    Containers and protocol 2+ pickles are recognised by magic bytes. Input
    that matches no magic is parsed as a pickle opcode stream (nothing is
    unpickled) and reported as pickle_p0 or pickle_p1 when it parses to a
    STOP opcode, since those protocols have no header. A container is
    recognised before a pickle (see _container_views), and zstd is
    recognised too.
    """
    views = _container_views(data)
    if views:
        return views[0]
    label = _magic_format(data)
    if label is not None:
        return label
    probe = _probe_pickle(data)
    return _headerless_label(probe) if probe.reached_stop else "unknown"


# ─── Decompression ─────────────────────────────────────────────────────────

class _DecompressFailed(Exception):
    """A layer could not be decompressed. The message says why."""


# What a corrupt or truncated compressed stream or archive can raise.
# zlib.error and lzma.LZMAError are not OSError subclasses, so a corrupt
# deflate stream used to escape as a traceback.
_DECOMPRESS_ERRORS = (
    OSError, EOFError, ValueError, zlib.error, lzma.LZMAError,
    zipfile.BadZipFile, tarfile.TarError, NotImplementedError, struct.error,
    RuntimeError,
)

class _StreamOverCap(Exception):
    """A gzip, bzip2 or xz layer decompresses to more than _MAX_STREAM_BYTES."""

def _open_zstd(buf):
    if _zstd is None:
        raise _DecompressFailed(
            "this Python has no zstd decompressor (compression.zstd, Python 3.14)")
    return _zstd.ZstdFile(buf, mode="rb")

_STREAM_READERS = {
    "gzip": lambda buf: gzip.GzipFile(fileobj=buf, mode="rb"),
    "bzip2": lambda buf: bz2.BZ2File(buf, mode="rb"),
    "xz": lambda buf: lzma.LZMAFile(buf, mode="rb"),
    "zstd": _open_zstd,
}
if _zstd is not None:
    _DECOMPRESS_ERRORS = _DECOMPRESS_ERRORS + (_zstd.ZstdError,)

# Containers that hold several members. Each member is read on its own.
_ARCHIVE_FORMATS = ("zip", "tar", "7z")


def _decompress_to(src, fmt: str, out) -> None:
    """Decompress the gzip, bzip2, xz or zstd layer read from `src` into the
    file `out`, in 1 MiB pieces, so the layer is never held in memory
    (a 40 KB zstd stream of 1.25 GiB peaked at 3.26 GB when it was read
    into memory). Raises _StreamOverCap past _MAX_STREAM_BYTES, and
    _DecompressFailed when the stream does not decompress. `out` is left
    flushed, at its start."""
    n = 0
    try:
        with _STREAM_READERS[fmt](src) as stream:
            while True:
                chunk = stream.read(_DRAIN_CHUNK)
                if not chunk:
                    break
                n += len(chunk)
                if n > _MAX_STREAM_BYTES:
                    raise _StreamOverCap()
                out.write(chunk)
    except _DECOMPRESS_ERRORS as exc:
        raise _fail(exc) from exc
    out.flush()
    out.seek(0)


def _fail(exc: BaseException) -> _DecompressFailed:
    return _DecompressFailed(f"{type(exc).__name__}: {str(exc)[:120]}")


# What _read_member found. A member is read in full (_MEMBER), parsed as it
# was read and found to be tensor storage (_STORAGE), or a container over
# the member cap, so not scanned (_OVER_CAP).
_MEMBER, _STORAGE, _OVER_CAP = "member", "storage", "over_cap"
# An entry that carries no data an archive reader would return: a
# directory, a link or a device. `body` is then what kind it is.
_NOT_DATA = "not_data"
# A member whose pickle view was walked as it was read (_stream_member).
_PARSED = "parsed"
# What another reading of a member already yielded found (torch's legacy
# tar layout, see _legacy_layout). It is not another member.
_LAYOUT = "layout"


def _read_member(open_member, member_name: str) -> tuple[str, object, list]:
    """Read one archive member, bounded by the member cap.

    `open_member` opens the member from its start, and is called again when
    the member is read a second time. A zip member is never seeked: zipfile
    stops checking the CRC-32 of a stored member once it has been.

    Returns (kind, body, findings):
      (_MEMBER, bytes, []) is a member to walk whole (_walk): one no longer
        than _SNIFF_BYTES, or one whose first bytes show a container, read up
        to the cap.
      (_OVER_CAP, None, []) is a container over the cap, not scanned.
      (_STORAGE, None, []) is tensor storage: its pickle view failed before
        naming an import, and nothing else could read it.
      (_PARSED, (label, zip_body), findings) is any other member longer than
        _SNIFF_BYTES. Its pickle view was walked once, in order, as it was
        read, keeping nothing (_stream_member), under the cap or over it,
        and `findings` is what it found (locations relative to the member).
        `zip_body` is the member, when it ends with a zip end record and is
        under the cap, for its zip view.

    The size the archive declares is never trusted (defect 10: a zip whose
    central directory claimed an oversize member hid it from the scanner
    while a loader still read it). The bytes are counted as they are read.
    """
    cap = _MAX_EXTRACTED_BYTES
    with open_member() as stream:
        n_head = min(_SNIFF_BYTES, cap + 1)
        head = stream.read(n_head)
        if len(head) < n_head:
            return _MEMBER, head, []
        if not _container_views(head):
            return _stream_member(stream, head, member_name, open_member)
        del head
    # A container: read again from the start, in one read, so the member is
    # held once.
    with open_member() as stream:
        body = _read_fresh(stream, cap + 1)
    if len(body) <= cap:
        return _MEMBER, body, []
    return _OVER_CAP, None, []


# ─── NumPy .npy: np.load(allow_pickle=True) ───────────────────────────────
#
# np.load reads a member of an .npz (a zip), or a file, that starts with the
# .npy magic as an array: a header (a Python literal dict), then the data.
# When the dtype in the header holds Python objects, the data is a pickle,
# and np.load(allow_pickle=True) runs pickle.load on it (F5). The bytes
# before it are the magic, which opens with 0x93 (STACK_GLOBAL over an
# empty stack), so pickle.load of the file from its start fails at once.

_NPY_MAGIC = b"\x93NUMPY"
# The header formats numpy reads: (struct format of the header length,
# its size, the header's encoding), by format version.
_NPY_VERSIONS = {(1, 0): ("<H", 2, "latin1"), (2, 0): ("<I", 4, "latin1"),
                 (3, 0): ("<I", 4, "utf8")}
# The longest header parsed: numpy's own default (max_header_size, 10,000),
# which np.load ignores when allow_pickle is set, so a longer header is
# HIGH, and is never handed to ast.literal_eval. On Python 3.10,
# literal_eval of an expression of 200,000 terms (400 KB) crashes the
# process (B3). Every expression shape tried at this size (operator,
# unary, attribute, call, subscript and comparison chains, nesting) raises
# an exception on 3.10, 3.12 and 3.14, and none crashes.
_NPY_HEADER_MAX = 10_000
# A dtype string numpy writes for a dtype that holds no object: an
# optional byte order, a type code other than O (object) or T (numpy 2's
# StringDType), a size, and a datetime unit. A dtype string that does not
# match may hold objects, and its data is parsed as a pickle.
_NPY_PLAIN_DTYPE = re.compile(r"[<>|=]?[?bBhHiIlLqQpPefdgFDGSUVaMmcu]\d*(?:\[\w+\])?\Z")
# The dtype strings whose item size this scan knows the way numpy does on
# every platform: a byte order, a type code and its size in bytes (a count
# of characters for U, 4 bytes each), and a unit for a datetime, with a
# multiplier as numpy writes one (m8[5s], 1 to 2**31 - 1, no leading zero).
# Only an array of one of these is storage (S1). Any other dtype that holds
# no object (a structured or subarray dtype, a platform size such as f16, a
# unit numpy reads but does not write, such as [05s] or [s/2]) is HIGH.
_NPY_STORAGE_DTYPE = re.compile(
    r"[<>|=]?([biufcSUVMm])([0-9]+)(?:\[([1-9][0-9]{0,9})?([a-zA-Z]+)\])?\Z")
_NPY_FIXED_SIZES = {"b": (1,), "i": (1, 2, 4, 8), "u": (1, 2, 4, 8), "f": (2, 4, 8),
                    "c": (8, 16), "M": (8,), "m": (8,)}
_NPY_TIME_UNITS = {"Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"}


class _NpyUnparsed(Exception):
    """An .npy header this scan cannot read, so whether np.load unpickles
    the data is not known."""


def _npy_descr_has_object(descr, depth: int = 0) -> bool:
    """The dtype numpy builds from the header's descr (descr_to_dtype) may
    hold objects. Raises _NpyUnparsed for a descr of a shape numpy does not
    build."""
    if depth > 64:
        raise _NpyUnparsed("descr nested too deep")
    if isinstance(descr, str):
        return _NPY_PLAIN_DTYPE.match(descr) is None
    if isinstance(descr, tuple):
        if len(descr) != 2:
            raise _NpyUnparsed(f"descr tuple of {len(descr)} items")
        return _npy_descr_has_object(descr[0], depth + 1)
    if isinstance(descr, list):
        for field in descr:
            if not isinstance(field, tuple) or len(field) not in (2, 3):
                raise _NpyUnparsed("descr field that is not a 2- or 3-tuple")
            if _npy_descr_has_object(field[1], depth + 1):
                return True
        return False
    raise _NpyUnparsed(f"descr of type {type(descr).__name__}")


def _npy_header(data: bytes):
    """Read the .npy header at the start of `data` (which starts with
    _NPY_MAGIC) as numpy's read_array does. Returns (offset of the data,
    the dtype may hold objects, the data bytes of an array of a storage
    dtype or the reason it is not one), or None when `data` ends before the
    header does. Raises _NpyUnparsed for a header numpy would not read, or
    one this scan cannot (a header numpy reads only after it filters it as
    a Python 2 one, a literal Python cannot evaluate, one over
    _NPY_HEADER_MAX)."""
    if len(data) < 8:
        return None
    version = (data[6], data[7])
    info = _NPY_VERSIONS.get(version)
    if info is None:
        raise _NpyUnparsed(f"format version {version[0]}.{version[1]}")
    fmt, n, encoding = info
    if len(data) < 8 + n:
        return None
    (length,) = struct.unpack(fmt, data[8:8 + n])
    if length > _NPY_HEADER_MAX:
        raise _NpyUnparsed(f"a header of {length:,} bytes")
    start = 8 + n
    if len(data) < start + length:
        return None
    try:
        header = data[start:start + length].decode(encoding)
        d = ast.literal_eval(header)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError) as exc:
        raise _NpyUnparsed(f"the header does not evaluate ({type(exc).__name__})") from exc
    if not isinstance(d, dict) or set(d) != {"descr", "fortran_order", "shape"}:
        raise _NpyUnparsed("the header is not a dict of descr, fortran_order and shape")
    if (not isinstance(d["shape"], tuple) or not all(isinstance(x, int) for x in d["shape"])
            or not isinstance(d["fortran_order"], bool)):
        raise _NpyUnparsed("shape or fortran_order is not valid")
    if _npy_descr_has_object(d["descr"]):
        return start + length, True, None
    return start + length, False, _npy_data_bytes(d["descr"], d["shape"])


def _npy_data_bytes(descr, shape):
    """The data bytes of an array of `shape` whose dtype is the storage
    dtype `descr` (see _NPY_STORAGE_DTYPE), or the reason it is not one."""
    m = _NPY_STORAGE_DTYPE.match(descr) if isinstance(descr, str) else None
    if m is None:
        return f"its dtype {str(descr)[:60]!r} is not one this scan sizes"
    code, size, multiplier, unit = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    if (size not in _NPY_FIXED_SIZES.get(code, (size,)) or size == 0
            or (unit is not None and (code not in "Mm" or unit not in _NPY_TIME_UNITS))
            or (multiplier is not None and int(multiplier) > 2**31 - 1)):
        return f"its dtype {descr!r} is not one this scan sizes"
    if any(x < 0 for x in shape):
        return f"its shape {shape!r} has a negative size"
    count = 1
    for x in shape:
        count *= x
    return count * size * (4 if code == "U" else 1)


def _npy_storage_finding(data_bytes, have: int):
    """None when `have` bytes after the header are exactly the array's
    data (`data_bytes`, from _npy_header), else the HIGH finding (S1)."""
    if isinstance(data_bytes, int) and data_bytes == have:
        return None
    why = (data_bytes if isinstance(data_bytes, str) else
           f"{have:,} bytes follow the header, where the array's data is "
           f"{data_bytes:,}")
    return PickleFinding(
        severity="HIGH",
        rule_id="pickle.npy_not_storage",
        reason=(
            f"This starts with the NumPy .npy magic and a header numpy reads "
            f"as an array that holds no object, but {why}, so its bytes are "
            f"not exactly an array's data and it has not been cleared."
        ),
        location="<npy data>",
    )


def _npy_view(head: bytes, read_more):
    """The .npy view of a file or member whose first bytes are `head`:
    None when it does not start with the .npy magic, else ("object",
    offset of the data, the bytes read), ("plain", (offset of the data,
    its bytes or why it is not storage), the bytes read), or ("unparsed",
    the reason, the bytes read). `read_more(n)` returns up to n more bytes
    (b"" at the end)."""
    if not head.startswith(_NPY_MAGIC):
        return None
    data = head
    while True:
        try:
            got = _npy_header(data)
        except _NpyUnparsed as exc:
            return "unparsed", str(exc), data
        if got is not None:
            offset, has_object, data_bytes = got
            return (("object", offset, data) if has_object
                    else ("plain", (offset, data_bytes), data))
        more = read_more(8 + 4 + _NPY_HEADER_MAX - len(data)) if len(data) < 12 + _NPY_HEADER_MAX else b""
        if not more:
            # np.load fails before it reads any data, but nothing was
            # analysed (S1).
            return "unparsed", "the input ends inside the header", data
        data += more


def _npy_unparsed_finding(reason: str) -> PickleFinding:
    return PickleFinding(
        severity="HIGH",
        rule_id="pickle.npy_header_unparsed",
        reason=(
            f"This starts with the NumPy .npy magic, and its header could not "
            f"be read ({reason}), so whether np.load(allow_pickle=True) "
            f"unpickles the data after it is not known, and it has not been "
            f"cleared. An .npy of an object dtype holds a pickle."
        ),
        location="<npy header>",
    )


def _stream_member(stream, head: bytes, member_name: str, open_member):
    """The pickle view of a member longer than _SNIFF_BYTES that opens with
    no container: pickle after pickle, parsed in order as the member is
    read (see _walk_sequence), then the rest read to its end and discarded,
    so the archive reader checks it. The last bytes are kept, to see a zip
    end record (zipfile opens a zip behind any prefix). Under the cap and
    over it the walk is the same, so the same bytes get the same answer.

    A member that starts with the .npy magic and whose dtype may hold
    objects is walked from the end of its header, where np.load unpickles
    it (see _npy_view), and is reported whatever it holds. Its first byte
    is the magic's 0x93, which both unpicklers fail on, so a walk from the
    start would end there. One of a dtype that holds no object is storage
    only when its bytes after the header are exactly the array's data, and
    is HIGH otherwise (S1)."""
    npy = _npy_view(head, stream.read)
    start = 0
    npy_findings = []
    npy_plain = None
    if npy is not None:
        npy_kind, detail, head = npy
        if npy_kind == "object":
            start = detail
        elif npy_kind == "unparsed":
            npy_findings.append(_npy_unparsed_finding(detail))
        else:
            npy_plain = detail
    reader = _StreamProbe(stream, _UNBUDGETED, prefix=head[start:], start=start,
                          keep_tail=True)
    first, following, refused = _walk_sequence(
        reader, None, "<npy data>" if start else "", lead=False)
    size = reader.drain()
    if npy_plain is not None:
        offset, data_bytes = npy_plain
        not_storage = _npy_storage_finding(data_bytes, size - offset)
        if not_storage is not None:
            npy_findings.append(not_storage)
    # A FRAME past a STOP that reaches the end of the member is no
    # disagreement between the loaders (see _simulate).
    moot = {id(f) for f, frame_end in reader.frame_checks if frame_end >= size}
    if moot:
        first.findings = _without(first.findings, moot)
        following = _without(following, moot)
    magic = _magic_format(head)
    findings = _Findings(_MAX_FINDINGS_PER_SCAN)
    findings.extend(npy_findings)
    if start:
        label = "npy_object"
        findings.extend(first.findings)
        findings.extend(following)
    elif npy is not None and not first.named_import:
        # The walk from the start fails at the magic (N1: not storage
        # unless it is an array's exact data).
        label = "npy" if not npy_findings else "npy_not_analysed"
    elif (magic is not None or first.reached_stop or first.named_import
            or _PICKLE_MEMBER_NAME.search(member_name)):
        label = magic or (_headerless_label(first) if first.reached_stop
                          else "pickle_malformed")
        findings.extend(first.findings)
        findings.extend(following)
    else:
        label = "storage"
    if refused is not None:
        # Any refusal is HIGH, at the end of the member too: a line the
        # budget cut at the end of the stream is consumed when it is
        # refused, so the bytes left are no measure of what was scanned.
        findings.append(_unscanned_rest("", refused, whole=False))
    zip_body = None
    if _zip_end_in_tail(reader.tail(), size):
        if size <= _MAX_EXTRACTED_BYTES:
            with open_member() as again:
                zip_body = _read_fresh(again, _MAX_EXTRACTED_BYTES + 1)
        else:
            findings.append(PickleFinding(
                severity="HIGH",
                rule_id="pickle.archive_member_unscanned",
                reason=(
                    f"Archive member {member_name!r} ends with a zip end "
                    f"record, so zipfile opens it as a zip, and it is over "
                    f"the {_MAX_EXTRACTED_BYTES}-byte scan cap, so its zip "
                    f"view was NOT scanned and this archive has not been "
                    f"cleared. Extract and scan this member separately "
                    f"before trusting the artifact."
                ),
                location="",
            ))
    if label == "storage" and zip_body is None and not findings:
        return _STORAGE, None, []
    return _PARSED, (label, zip_body), findings


def _without(findings, ids: set):
    """`findings` (a _Findings) without the findings whose id is in `ids`."""
    kept = _Findings(findings.cap)
    kept.extend(f for f in findings if id(f) not in ids)
    kept.not_listed.update(findings.not_listed)
    return kept


class _OutsideTail(Exception):
    """A read before the bytes a _TailFile holds."""


class _TailFile(io.RawIOBase):
    """The last bytes `tail` of a stream of `size` bytes, read at their
    positions in the whole stream, so zipfile's end-record search sees the
    offsets it would see in the stream itself. A ZIP64 locator holds an
    absolute offset, and Python 3.10 and 3.14 seek to it: over the tail
    alone that offset was out of place, and a ZIP64 zip in a member longer
    than the tail was taken for no zip (F3). A read of bytes before the
    tail raises _OutsideTail: what zipfile would find there is not known."""

    def __init__(self, tail: bytes, size: int):
        self._tail = tail
        self._size = size
        self._base = size - len(tail)
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        if whence == 1:
            offset += self._pos
        elif whence == 2:
            offset += self._size
        if offset < 0:
            raise OSError("negative seek")
        self._pos = offset
        return offset

    def tell(self):
        return self._pos

    def read(self, n=-1):
        if self._pos >= self._size:
            return b""
        if self._pos < self._base:
            raise _OutsideTail()
        n = self._size - self._pos if n is None or n < 0 else n
        out = self._tail[self._pos - self._base:self._pos - self._base + n]
        self._pos += len(out)
        return out


def _zip_end_in_tail(tail: bytes, size: int) -> bool:
    """`tail` (the last bytes of a member of `size` bytes) may hold a zip
    end record as zipfile finds one, so zipfile.ZipFile may open the member.

    True when zipfile finds an end record with a central directory that
    fits before it, and also when it cannot be told: zipfile raised while
    it looked (a ZIP64 record it calls corrupt, a locator for many disks),
    or it read before the tail. Such a member is read again in full and its
    zip view decides (_zip_view_opens), or it is HIGH over the member cap.
    A zip reader that is not zipfile (torch's) may open what zipfile
    refuses, so a failure to look is never taken for no zip (N1)."""
    if b"PK\x05\x06" not in tail:
        return False
    try:
        endrec = zipfile._EndRecData(_TailFile(tail, size))
    except _ZIP_LOOK_ERRORS:
        # Not known: zipfile's own search failed, or it read before the
        # tail. Whatever it was, the member may be a zip.
        return True
    return endrec is not None and not _zip_refused(endrec)


# What zipfile's end-record search can raise (OSError "Unknown I/O error",
# BadZipFile for a ZIP64 record it calls corrupt or a zip of many disks),
# and _OutsideTail (see _TailFile).
_ZIP_LOOK_ERRORS = (OSError, EOFError, ValueError, struct.error,
                    zipfile.BadZipFile, _OutsideTail)


def _zip_refused(endrec) -> bool:
    """zipfile refuses the zip of this classic end record on every Python
    this scan models: its central directory, by its declared size, would
    start before the file ("Bad offset for central directory"). A ZIP64
    record is never refused here, as zipfile's handling of it differs
    between versions."""
    return (endrec[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive
            and endrec[zipfile._ECD_SIZE] > endrec[zipfile._ECD_LOCATION])


def _read_fresh(stream, n: int) -> bytes:
    """Up to `n` bytes from a member reader nothing has been read from yet.

    A buffered reader (tarfile's member reader, a 7z member's file) is read
    through its raw stream. BufferedReader.read of a large size reads into
    its result through a temporary as large, which held a tar member twice
    (553 MiB to read a 256 MiB member). The raw stream returns it once.
    """
    if not isinstance(stream, io.BufferedReader):
        return stream.read(n)
    parts, got = [], 0
    while got < n:
        part = stream.raw.read(n - got)
        if not part:
            break
        parts.append(part)
        got += len(part)
    return parts[0] if len(parts) == 1 else b"".join(parts)


class _StreamProbe:
    """A stream read in order by the pickle parser.

    The bytes in `prefix` (already read from `stream`) come first. `start`
    is where `stream` is now, so positions are those in the whole stream.
    The opcode bytes the parser reads are bounded by `budget`, which can be
    lowered as the walk goes on (set_budget). A read the budget refuses
    sets `over_budget`, and nothing is read.

    A long length-prefixed argument (more than _LARGE_ARG bytes) is skipped
    and not charged: with `seekable` (a file, or a BytesIO, never a zip
    member, whose CRC check a seek turns off) by a seek, and otherwise read
    through in chunks. `end` is the size of a seekable stream. A line
    argument longer than _LARGE_ARG is read through to its newline the same
    way and its value is unknown (_LARGE): the parse goes on after it, as
    a loader that accepts the line would.

    With `keep_tail`, the last _ZIP_TAIL bytes read from `stream` are kept
    (tail), to look for a zip end record.
    """

    def __init__(self, stream, budget: int, prefix: bytes = b"", start: int = 0,
                 seekable: bool = False, end: int | None = None,
                 keep_tail: bool = False):
        self._f = stream
        self._prefix = prefix
        self._off = 0
        self._budget = budget
        self._pos = start
        self._seekable = seekable
        self._end = end
        self._tail = bytearray() if keep_tail else None
        self.over_budget = False
        # (finding, frame end) for each FRAME past a STOP found while the
        # size of the stream was not known (see _simulate).
        self.frame_checks: list = []

    @property
    def end(self):
        """The size of the stream, or None when it is not known yet."""
        return self._end

    def set_budget(self, budget: int) -> None:
        self._budget = budget

    def _take(self, n: int) -> bytes:
        out = b""
        if self._off < len(self._prefix):
            out = self._prefix[self._off:self._off + n]
            self._off += len(out)
            n -= len(out)
        if n > 0:
            more = self._f.read(n)
            if self._tail is not None and more:
                self._tail += more
                if len(self._tail) > 2 * _ZIP_TAIL:
                    del self._tail[:-_ZIP_TAIL]
            out = out + more if out else more
        return out

    def _take_line(self, limit: int) -> bytes:
        line = b""
        if self._off < len(self._prefix):
            end = self._prefix.find(b"\n", self._off, self._off + limit)
            stop = (end + 1) if end >= 0 else min(len(self._prefix), self._off + limit)
            line = self._prefix[self._off:stop]
            self._off = stop
        if not line.endswith(b"\n") and len(line) < limit:
            more = self._f.readline(limit - len(line))
            if self._tail is not None and more:
                self._tail += more
                if len(self._tail) > 2 * _ZIP_TAIL:
                    del self._tail[:-_ZIP_TAIL]
            line = line + more if line else more
        return line

    def read(self, n: int) -> bytes:
        if n > self._budget:
            self.over_budget = True
            return b""
        data = self._take(n)
        self._budget -= len(data)
        self._pos += len(data)
        return data

    def read_line_arg(self, utf8: bool = False):
        """A line argument without its newline (see _line_at for a line the
        stream ends inside), or _LARGE for a line longer than _LARGE_ARG.
        Raises ValueError when the budget refuses the line. With `utf8`, a
        long line that is not UTF-8 raises ValueError (UnicodeDecodeError),
        as both unpicklers fail on a GLOBAL or INST name that is not."""
        limit = min(self._budget, _LARGE_ARG + 1)
        line = self._take_line(limit)
        self._budget -= len(line)
        self._pos += len(line)
        if line.endswith(b"\n") or len(line) < limit:
            return _line_at(line)   # a full line, or the stream ended
        if limit <= _LARGE_ARG:
            self.over_budget = True
            raise ValueError("the work budget ran out inside a line argument")
        # Longer than _LARGE_ARG: read through to its newline (or the end of
        # the stream, see _line_at), keeping nothing but the last piece, and
        # not charged. The unpickler reads the whole line, so this goes as
        # far as it does, and it is bounded by the size of the stream.
        check = codecs.getincrementaldecoder("utf-8")() if utf8 else None
        held = line
        while True:
            chunk = self._take_line(_DRAIN_CHUNK)
            self._pos += len(chunk)
            if chunk.endswith(b"\n"):
                if check is not None:
                    check.decode(held)
                    check.decode(chunk[:-1], final=True)
                return _LARGE
            if len(chunk) < _DRAIN_CHUNK:
                # The end of the stream: the line less its last byte.
                if check is not None:
                    check.decode((held + chunk)[:-1], final=True)
                return _LARGE
            if check is not None:
                check.decode(held)
            held = chunk

    def skip(self, n: int) -> int:
        left = n
        in_prefix = min(left, len(self._prefix) - self._off)
        if in_prefix > 0:
            self._off += in_prefix
            left -= in_prefix
        if self._seekable and left:
            here = self._f.tell()
            room = left if self._end is None else max(0, min(left, self._end - here))
            self._f.seek(here + room)
            left -= room
        else:
            while left:
                chunk = self._take(min(left, _DRAIN_CHUNK))
                if not chunk:
                    break
                left -= len(chunk)
        self._pos += n - left
        return n - left

    def tell(self) -> int:
        return self._pos

    def drain(self) -> int:
        """Read the rest of the stream, keeping nothing (but the tail).
        Returns the number of bytes the stream holds in all."""
        rest = len(self._prefix) - self._off
        self._off = len(self._prefix)
        n = self._pos + max(0, rest)
        while True:
            chunk = self._f.read(_DRAIN_CHUNK)
            if not chunk:
                return n
            n += len(chunk)
            if self._tail is not None:
                self._tail += chunk
                if len(self._tail) > 2 * _ZIP_TAIL:
                    del self._tail[:-_ZIP_TAIL]

    def tail(self) -> bytes:
        """The last _ZIP_TAIL bytes of the stream, prefix included."""
        kept = bytes(self._tail or b"")
        if len(kept) < _ZIP_TAIL:
            kept = (self._prefix + kept)[-_ZIP_TAIL:]
        return kept[-_ZIP_TAIL:]


# The budget of a parse that has none of its own: the first pickle of a
# view, bounded only by the per-scan opcode budget (_MAX_SCAN_OPCODES).
_UNBUDGETED = 1 << 62


def _walk_sequence(reader: _StreamProbe, end, location: str, lead: bool):
    """Walk pickle after pickle from where `reader` is, as repeated
    pickle.load calls read them. Nothing is unpickled.

    A file can hold several pickles one after the other (torch's legacy
    format writes a magic number, the protocol, sys_info, the main pickle
    and the storage keys as five pickles, then raw storage bytes), and a
    loader that calls pickle.load again runs the next one. The first pickle
    is parsed whatever its length, within the per-scan opcode budget. After
    a STOP that returns a value the next pickle is parsed, and so on, within
    _STREAM_PARSE_BUDGET opcode bytes for all of them, until one fails. A
    parse that fails is where the unpickler fails too. `end` is the size of
    the stream when it is known.

    Returns (first, following, refused): the parse of the first pickle, the
    findings of the pickles after it to report, and the position where the
    budget refused a read (None when it did not). A refusal is never clean
    (see _unscanned_rest), even at the end of the stream. A following pickle's findings are
    reported when it names an import, and with `lead` false also when it
    reaches a STOP. `lead` is the pickle view of a container, whose first
    bytes are a container header: its parses are reported only when they
    name an import (an ordinary tar member name parses as harmless opcodes).
    """
    first = _simulate(b"", location, stream=reader)
    following = _Findings(_MAX_FINDINGS_PER_STREAM)
    if reader.over_budget:
        _drop_parse_error(first)
        return first, following, reader.tell()
    if not first.stop_on_value:
        return first, following, None
    reader.set_budget(_STREAM_PARSE_BUDGET)
    carried = first.memo_state
    while end is None or reader.tell() < end:
        probe = _simulate(b"", location, stream=reader, carried=carried)
        carried = probe.memo_state
        if reader.over_budget:
            _drop_parse_error(probe)
            if probe.named_import or not lead:
                following.extend(probe.findings)
            return first, following, reader.tell()
        if probe.named_import or (probe.stop_on_value and not lead):
            following.extend(probe.findings)
        if not probe.stop_on_value:
            break
    return first, following, None


def _drop_parse_error(probe) -> None:
    """A parse the budget stopped failed on our budget, not on the bytes:
    its parse error is not the stream's. What it saw before is kept."""
    kept = _Findings(_MAX_FINDINGS_PER_STREAM)
    kept.extend(f for f in probe.findings if f.rule_id != "pickle.opcode.parse_error")
    kept.not_listed.update(probe.findings.not_listed)
    kept.not_listed.pop("pickle.opcode.parse_error", None)
    probe.findings = kept


class _ArchiveOverCap(Exception):
    """An archive holds more entries, or a bigger index, than the caps allow.
    `rule_id` and the message say which."""

    def __init__(self, rule_id: str, message: str):
        super().__init__(message)
        self.rule_id = rule_id


def _too_many_members(count: int | None = None, nested: int = 0) -> _ArchiveOverCap:
    """`count` is the number of entries when it is known, as for a 7z.
    `nested` is the number of entries the zip archives it is inside of
    hold open."""
    if nested:
        return _ArchiveOverCap(
            "pickle.archive_too_many_members",
            f"the zip archives it is nested in hold {nested:,} entries, so "
            f"with its own entries more than the cap of "
            f"{_MAX_ARCHIVE_MEMBERS:,} would be open at once (the cap counts "
            f"the entries of every zip open at once)")
    held = f"{count:,} entries, more than" if count is not None else "more than"
    return _ArchiveOverCap(
        "pickle.archive_too_many_members",
        f"it holds {held} the cap of {_MAX_ARCHIVE_MEMBERS:,} entries")


def _check_zip_directory(src, nested: int = 0) -> int:
    """Count the entries of the zip read from `src` before zipfile reads
    them, and return the count. Raises _ArchiveOverCap when the central
    directory is over _MAX_ZIP_DIRECTORY_BYTES, or holds more than
    _MAX_ARCHIVE_MEMBERS entries less the `nested` entries the zip archives
    it is inside of already hold open. zipfile keeps a record of every
    entry of every open zip, so the cap is on all of them together, not on
    each: five zips nested in each other at the cap each held their own
    (2.63 GB for a 95 MB file).

    zipfile keeps a record of every entry and reads the whole directory
    into memory, and it walks the directory by its size, not by the entry
    count the end record declares, so the entries are counted the way it
    walks them: the end record found as zipfile finds it (ZIP64 included),
    then one fixed-size header after another, each followed by its name,
    extra field and comment. Nothing is kept. A directory that does not
    parse raises _DecompressFailed, as zipfile would fail on it: a
    directory that is not checked is never passed on to zipfile.
    """
    try:
        endrec = zipfile._EndRecData(src)
    except OSError:
        return 0  # not a zip to zipfile either, which raises BadZipFile
    if not endrec:
        return 0
    size_cd = endrec[zipfile._ECD_SIZE]
    location = endrec[zipfile._ECD_LOCATION]
    # zipfile puts the directory just before the end record. For a ZIP64
    # archive, Python 3.12 reports the location of the classic end record,
    # behind the ZIP64 record and its locator, and 3.10.20, 3.13.13 and 3.14
    # report the ZIP64 record's own. The bytes there say which.
    if endrec[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive64:
        src.seek(location)
        if src.read(4) != zipfile.stringEndArchive64:
            location -= zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
    start = location - size_cd
    if start < 0:
        return 0  # zipfile raises "Bad offset for central directory"
    if size_cd > _MAX_ZIP_DIRECTORY_BYTES:
        raise _ArchiveOverCap(
            "pickle.archive_directory_over_cap",
            f"its central directory is {size_cd:,} bytes, more than the cap "
            f"of {_MAX_ZIP_DIRECTORY_BYTES:,} bytes")
    header = struct.Struct(zipfile.structCentralDir)
    src.seek(start)
    total = n = 0
    while total < size_cd:
        raw = src.read(header.size)
        if len(raw) != header.size:
            raise _DecompressFailed("BadZipFile: Truncated central directory")
        fields = header.unpack(raw)
        if fields[zipfile._CD_SIGNATURE] != zipfile.stringCentralDir:
            raise _DecompressFailed(
                "BadZipFile: Bad magic number for central directory")
        n += 1
        if n > _MAX_ARCHIVE_MEMBERS - nested:
            raise _too_many_members(nested=nested)
        rest = (fields[zipfile._CD_FILENAME_LENGTH]
                + fields[zipfile._CD_EXTRA_FIELD_LENGTH]
                + fields[zipfile._CD_COMMENT_LENGTH])
        src.seek(rest, 1)
        total += header.size + rest
    return n


def _check_7z_header(src) -> None:
    """Raise _ArchiveOverCap when the 7z read from `src` declares a header
    (its "next header") over _MAX_ZIP_DIRECTORY_BYTES. py7zr reads a raw
    header into memory whatever its size (bounded only by the file), and
    limits only the decoded size of an encoded one, so this is checked from
    the 32-byte signature header before py7zr reads anything."""
    src.seek(0)
    start = src.read(32)
    if len(start) < 32:
        return  # py7zr fails on it, which is reported
    (next_size,) = struct.unpack_from("<Q", start, 20)
    if next_size > _MAX_ZIP_DIRECTORY_BYTES:
        raise _ArchiveOverCap(
            "pickle.archive_directory_over_cap",
            f"its header is {next_size:,} bytes, more than the cap of "
            f"{_MAX_ZIP_DIRECTORY_BYTES:,} bytes")


# The scan budget each 7z entry costs before anything is extracted (B5), on
# top of _MEMBER_CHARGE when it is read. Measured on Python 3.10, py7zr
# extracts an empty entry into a writer and the scan reads it in about
# 60 us (80 us under load), and one that holds a byte, which py7zr writes
# to a file, in about 230 us. With 120, a 7z of more than about 94,000
# entries runs out of the budget (100,000 empty entries stop in 6.5 s,
# 93,000 one-byte entries take 22.8 s), and one of more than 133,000 does
# before py7zr extracts anything (in under 4 s for 990,000, most of it
# py7zr reading the header).
_SEVENZ_ENTRY_CHARGE = 120


class _SevenZipEntry:
    """The bytes py7zr writes for one 7z entry (see _SevenZipEntries), in a
    file of its own named by the entry's place in the archive. An empty
    entry has no file."""

    def __init__(self, directory: str, index: int, name: str):
        self.name = name
        self.path = os.path.join(directory, str(index))
        self._out = None
        self._size = 0

    def write(self, data) -> int:
        if self._out is None:
            self._out = open(self.path, "xb")
        self._out.write(data)
        self._size += len(data)
        return len(data)

    def read(self, size=None) -> bytes:
        return b""

    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = 0) -> int:
        return 0

    def flush(self) -> None:
        if self._out is not None:
            self._out.flush()

    def size(self) -> int:
        return self._size

    def close(self) -> None:
        if self._out is not None:
            self._out.close()
            self._out = None

    def open(self):
        """The entry's bytes, for _read_member."""
        return open(self.path, "rb") if self._size else io.BytesIO(b"")


class _SevenZipEntries:
    """A py7zr writer factory: each 7z entry py7zr extracts gets a writer of
    its own (_SevenZipEntry), in the order py7zr extracts them, named as
    py7zr names it: the entry's name made safe as a path under `names`, an
    empty directory nothing is written to, with _0, _1 added to a name it
    has seen. No file is made under that name (B4)."""

    def __init__(self, directory: str, names: str):
        self._directory = directory
        self._prefix = names + os.sep
        self.entries: list = []

    def create(self, filename: str):
        name = filename[len(self._prefix):] if filename.startswith(self._prefix) else filename
        entry = _SevenZipEntry(self._directory, len(self.entries), name)
        self.entries.append(entry)
        return entry


# 7z entry attributes: the Windows bits for a directory and a reparse point
# (a link), and the bit that says the high 16 bits hold a unix st_mode.
_7Z_ATTR_DIRECTORY = 0x10
_7Z_ATTR_REPARSE_POINT = 0x400
_7Z_ATTR_UNIX_EXTENSION = 0x8000


def _sevenz_entry_type_finding(f):
    """The HIGH finding for a 7z entry whose type readers may disagree on, or
    None. py7zr types an entry by its attributes alone: the unix mode when
    the unix extension bit is set (only for links and sockets), else the
    Windows bits, and a directory always by the Windows bit. libarchive
    (bsdtar) takes the unix mode first (measured
    with py7zr 1.1.4 and bsdtar 3.5.3, libarchive 3.7.4). So:
      - an entry py7zr reads as a link, or that has a reparse point bit or
        a unix link mode, is HIGH pickle.archive_link_entry: what a loader
        reads through a link is not the entry's bytes (B4b);
      - a directory with a data stream (py7zr drops the bytes,
        bsdtar writes a file with the unix extension), a unix mode whose
        directory type disagrees with the Windows directory bit, and a unix
        type other than a regular file or a directory (a FIFO, a device, a
        socket) are HIGH pickle.archive_entry_type_conflict.
    The bytes of every entry py7zr writes are scanned as well. It writes
    none for a directory or a socket, and the writer count check makes an
    entry it skips HIGH pickle.decompress_failed.7z."""
    attributes = f._get_property("attributes") or 0
    unix = attributes >> 16 if attributes & _7Z_ATTR_UNIX_EXTENSION else None
    windows_dir = bool(attributes & _7Z_ATTR_DIRECTORY)
    if (f.is_symlink or attributes & _7Z_ATTR_REPARSE_POINT
            or (unix is not None and stat.S_ISLNK(unix))):
        rule_id, why = "pickle.archive_link_entry", "is a link (its attributes say so)"
    elif f.is_directory and not f.emptystream:
        rule_id, why = ("pickle.archive_entry_type_conflict",
                        "is a directory with a data stream, which py7zr "
                        "drops and another extractor writes as a file")
    elif unix is not None and (stat.S_IFMT(unix) not in (0, stat.S_IFREG, stat.S_IFDIR)
                               or stat.S_ISDIR(unix) != windows_dir):
        rule_id, why = ("pickle.archive_entry_type_conflict",
                        f"has a unix mode of {oct(unix)} and Windows attributes of "
                        f"{attributes & 0xFFFF:#x}, which disagree about its type "
                        f"or name one that is not a file or a directory")
    else:
        return None
    return PickleFinding(
        severity="HIGH",
        rule_id=rule_id,
        reason=(
            f"7z entry {f.filename[:200]!r} {why}. Extractors read such an "
            f"entry differently, so what a loader reads under this name may "
            f"not be the bytes scanned, and this archive has not been cleared."
        ),
        location="",
    )


def _tar_member_has_data(member) -> bool:
    """tarfile.extractfile returns the data of a regular file and of any
    entry whose type it does not know (a typeflag such as 'Z'), so both are
    scanned. A directory, link, device or FIFO has no data of its own in
    the archive: tarfile reads the next header straight after it."""
    return member.isreg() or member.type not in tarfile.SUPPORTED_TYPES


def _tar_entry_kind(member) -> str:
    if member.isdir():
        return "directory"
    if member.issym() or member.islnk():
        return "link"
    if member.ischr() or member.isblk():
        return "device"
    if member.isfifo():
        return "fifo"
    return "not data"


def _check_tar_tail(src, offset: int) -> None:
    """Raise _DecompressFailed when the bytes of `src` from `offset`, where
    tarfile stopped reading headers, are not all zero.

    tarfile stops without an error at the first header after the first
    that does not parse (a bad checksum, for example), and at the zero
    block that ends an archive, so members after either were never seen.
    An archive ends with zero blocks and zero padding only.
    """
    src.seek(offset)
    pos = offset
    while True:
        chunk = src.read(_DRAIN_CHUNK)
        if not chunk:
            return
        if chunk.count(0) != len(chunk):
            at = pos + next(i for i, b in enumerate(chunk) if b)
            raise _DecompressFailed(
                f"tarfile stopped reading headers at offset {offset}, but "
                f"the archive goes on with data at offset {at}: a header "
                f"that does not parse, or data after the end of the archive")
        pos += len(chunk)


# ─── torch's legacy tar layout ─────────────────────────────────────────────
#
# torch.load of a tar (the format of torch before 0.4, which torch still
# reads) extracts the members 'storages' and 'tensors' by name and reads
# each as pickles and raw bytes by recorded sizes (legacy_load in
# torch/serialization.py):
#   storages: pickle(count), then per storage pickle((key, location,
#     storage type)), an 8-byte little-endian element count and that many
#     elements of the type's size, then pickle(storage views).
#   tensors: pickle(count), then per tensor pickle((key, storage id, type)),
#     a 4-byte ndim, 4 bytes, ndim 8-byte sizes, ndim 8-byte strides and an
#     8-byte offset.
# A pickle after raw bytes is not reached by pickle after pickle, which
# stops at the raw bytes, and torch.load runs it (S1). The layout is walked
# the way torch reads it. A value the layout needs that cannot be read from
# a pickle (a count that is not a plain int, a storage type not in the
# table) is HIGH, and so are bytes left after the layout.

_LEGACY_LAYOUT_MEMBERS = ("storages", "tensors")
# The members torch's legacy tar loader reads by name. A link of one of
# these names is HIGH (B1): tarfile.extract writes, and extractfile reads,
# a link's target under the link's name.
_LEGACY_ROLE_MEMBERS = ("sys_info", "pickle", "storages", "tensors")
# Element sizes of the storage types torch's legacy format names.
_LEGACY_ELEMENT_SIZE = {
    "torch.DoubleStorage": 8, "torch.FloatStorage": 4, "torch.HalfStorage": 2,
    "torch.LongStorage": 8, "torch.IntStorage": 4, "torch.ShortStorage": 2,
    "torch.CharStorage": 1, "torch.ByteStorage": 1, "torch.BoolStorage": 1,
    "torch.BFloat16Storage": 2, "torch.ComplexDoubleStorage": 16,
    "torch.ComplexFloatStorage": 8, "torch.QUInt8Storage": 1,
    "torch.QInt8Storage": 1, "torch.QInt32Storage": 4,
    "torch.QUInt4x2Storage": 1, "torch.QUInt2x4Storage": 1,
}
_LEGACY_SKIPPED_OPS = {"PROTO", "FRAME", "MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"}
_LEGACY_INT_OPS = {"BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4"}


def _legacy_int(ops) -> int | None:
    """The int a pickle of one int (as torch writes a count) loads to, from
    its recorded opcodes, or None for any other pickle."""
    if None in ops:
        return None
    core = [(name, arg) for name, arg in ops if name not in _LEGACY_SKIPPED_OPS]
    if (len(core) == 2 and core[1][0] == "STOP" and core[0][0] in _LEGACY_INT_OPS
            and isinstance(core[0][1], int)):
        return int(core[0][1])
    return None


def _legacy_storage_size(ops) -> int | None:
    """The element size of the one storage type a storage's pickle names,
    or None when it names no storage type of the table, or more than one."""
    if None in ops:
        return None
    targets = set()
    for name, arg in ops:
        if name in ("GLOBAL", "INST") and isinstance(arg, tuple):
            targets.add(_import_target(*arg))
        elif name == "STACK_GLOBAL":
            targets.add(arg)
    sizes = {_LEGACY_ELEMENT_SIZE[t] for t in targets if t in _LEGACY_ELEMENT_SIZE}
    if len(sizes) != 1 or not targets <= set(_LEGACY_ELEMENT_SIZE):
        return None
    return sizes.pop()


def _legacy_finding(member: str, what: str, offset: int) -> PickleFinding:
    return PickleFinding(
        severity="HIGH",
        rule_id="pickle.legacy_layout_unscanned",
        reason=(
            f"Tar member {member!r} is one torch.load reads in torch's legacy "
            f"layout, as pickles and raw bytes by recorded sizes, and {what}, "
            f"so the rest of it was NOT scanned the way torch reads it and "
            f"this archive has not been cleared."
        ),
        location=f"<legacy layout>:offset={offset}",
    )


def _legacy_link_finding(member) -> PickleFinding:
    kind = "hard" if member.islnk() else "symbolic"
    return PickleFinding(
        severity="HIGH",
        rule_id="pickle.legacy_layout_unscanned",
        reason=(
            f"Tar member {member.name!r} is a {kind} link to "
            f"{member.linkname[:200]!r}. torch.load reads a member of this "
            f"name from a legacy tar checkpoint, and tarfile reads a link as "
            f"the bytes of its target, so what torch reads under this name "
            f"was NOT walked the way torch reads it and this archive has not "
            f"been cleared. torch.save never writes a link."
        ),
        location="<legacy layout>",
    )


def _legacy_layout(open_member, member: str) -> list[PickleFinding]:
    """Walk the tar member `member` ('storages' or 'tensors') the way
    torch's legacy_load reads it (see above), and return what it finds.
    Each pickle in the layout is parsed and reported as a pickle is. The
    walk stops where torch's read would fail (a pickle that does not
    parse, raw bytes the member ends inside)."""
    out: list[PickleFinding] = []
    with open_member() as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(0)
        if size == 0:
            return out              # torch fails: nothing to read
        reader = _StreamProbe(stream, _UNBUDGETED, seekable=True, end=size)

        def load(record=None):
            probe = _simulate(b"", "<legacy layout>", stream=reader, record=record)
            # A pickle that fails before it names an import fails torch's
            # read there and runs nothing, as for pickle after pickle.
            if probe.named_import or probe.stop_on_value:
                out.extend(probe.findings)
            return probe

        def fixed(n: int) -> bytes | None:
            raw = reader.read(n) if n <= _LARGE_ARG else None
            if raw is None:
                return None if reader.skip(n) != n else b""
            return raw if len(raw) == n else None

        ops: list = []
        probe = load(ops)
        if not probe.stop_on_value:
            return out
        count = _legacy_int(ops)
        if count is None or count < 0:
            out.append(_legacy_finding(member, "its first pickle is not a count", 0))
            return out
        for _ in range(count):
            here = reader.tell()
            if here >= size:
                return out          # torch fails: the member ends
            ops = []
            probe = load(ops)
            if not probe.stop_on_value:
                return out
            if member == "storages":
                element = _legacy_storage_size(ops)
                if element is None:
                    out.append(_legacy_finding(
                        member, "a storage's pickle names no storage type this "
                        "scan knows the element size of", here))
                    return out
                raw = fixed(8)
                if raw is None:
                    return out
                (n,) = struct.unpack("<q", raw)
                if n < 0:
                    out.append(_legacy_finding(member, "a storage has a negative size", here))
                    return out
                if fixed(n * element) is None:
                    return out
            else:
                raw = fixed(4)
                if raw is None:
                    return out
                (ndim,) = struct.unpack("<i", raw)
                if ndim < 0 or fixed(4 + 16 * ndim + 8) is None:
                    return out
            # The per-scan budget bounds the loop: each pickle costs an opcode.
        if member == "storages":
            if reader.tell() >= size:
                return out          # torch fails: no storage views pickle
            probe = load()
            if not probe.stop_on_value:
                return out
        if reader.tell() < size:
            out.append(_legacy_finding(
                member, f"{size - reader.tell():,} bytes follow the end of the "
                f"layout, where torch stops reading", reader.tell()))
    return out


def _iter_members(src, fmt: str, open_entries: list | None = None):
    """Yield (name, kind, body, findings) for each member of the zip, tar
    or 7z archive read from `src`, one member at a time (see _read_member).
    An entry that carries no data is yielded as (name, _NOT_DATA, what it
    is, []), so it is counted, never dropped silently.

    `open_entries` is a one-item list, the number of zip entries the zip
    archives this one is nested in hold open (see _check_zip_directory).
    A zip adds its own while it is open.

    `src` is a seekable binary file: the input file itself, or a BytesIO
    over a layer that exists only in memory. The archive is never read into
    memory as a whole, and no more than _MAX_ARCHIVE_MEMBERS entries are
    read from it. Raises _DecompressFailed when the archive cannot be read,
    and _ArchiveOverCap past the caps. A failure partway through comes
    after the members before it.
    """
    if open_entries is None:
        open_entries = [0]
    if fmt == "zip":
        n_entries = 0
        try:
            n_entries = _check_zip_directory(src, open_entries[0])
            open_entries[0] += n_entries
            src.seek(0)
            with zipfile.ZipFile(src, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir() and not info.file_size and not info.compress_size:
                        # zipfile returns nothing for it.
                        yield info.filename, _NOT_DATA, "directory", []
                        continue
                    kind, body, findings = _read_member(
                        functools.partial(zf.open, info, "r"), info.filename)
                    yield info.filename, kind, body, findings
                    body = None
        except _DECOMPRESS_ERRORS as exc:
            raise _fail(exc) from exc
        finally:
            open_entries[0] -= n_entries
        return
    if fmt == "tar":
        try:
            # "r:", a plain tar. A compression layer is a view of its own
            # (_container_views), never left to tarfile: "r:*" tries the
            # compressions first, so a file that is a zstd stream and a
            # plain tar at once was read as the zstd stream on Python 3.14.
            with tarfile.open(fileobj=src, mode="r:") as tf:
                n = 0
                while True:
                    member = tf.next()
                    if member is None:
                        break
                    n += 1
                    if n > _MAX_ARCHIVE_MEMBERS:
                        raise _too_many_members()
                    # tarfile keeps every header it has read, for lookups by
                    # name this scan never makes. Extracting a regular file
                    # does not use the list, so it is not left to grow with
                    # the member count.
                    tf.members.clear()
                    if ((member.issym() or member.islnk())
                            and os.path.normpath(member.name) in _LEGACY_ROLE_MEMBERS):
                        # torch.load extracts or opens this name, and tarfile
                        # reads a link as the bytes of its target, so the
                        # bytes torch reads here were not read in this role
                        # (B1).
                        yield member.name, _LAYOUT, None, [_legacy_link_finding(member)]
                        continue
                    if not _tar_member_has_data(member):
                        yield member.name, _NOT_DATA, _tar_entry_kind(member), []
                        continue
                    # extractfile returns a reader for it, as for a regular
                    # file.
                    kind, body, findings = _read_member(
                        functools.partial(tf.extractfile, member), member.name)
                    yield member.name, kind, body, findings
                    body = None
                    if os.path.normpath(member.name) in _LEGACY_LAYOUT_MEMBERS:
                        # torch.load reads it by name, in its legacy layout.
                        yield member.name, _LAYOUT, None, _legacy_layout(
                            functools.partial(tf.extractfile, member),
                            os.path.normpath(member.name))
                end = tf.offset
            _check_tar_tail(src, end)
        except _DECOMPRESS_ERRORS as exc:
            raise _fail(exc) from exc
        return
    if fmt == "7z":
        if not _HAS_7Z:
            raise _DecompressFailed("py7zr is not installed")
        if not _PY7ZR_BOUNDED:
            raise _DecompressFailed(
                f"py7zr {getattr(py7zr, '__version__', '?')} has no limit on "
                f"the size of a 7z header, and 1.1.4 or later is needed")
        # Every entry is read into a writer of its own (extractall with a
        # writer factory, see _SevenZipEntries), so no name in the archive
        # reaches the file system: two entries one file system takes for the
        # same file, or an entry written through a linked directory, are
        # each scanned on their own (B4). The bytes go to files in a private
        # temporary directory, so a 7z decompression bomb is bounded by free
        # disk space (a documented limit). Members are then read one at a
        # time.
        try:
            _check_7z_header(src)
            src.seek(0)
            with tempfile.TemporaryDirectory() as td:
                with py7zr.SevenZipFile(src, mode="r") as archive:
                    # py7zr has read the whole header by now (it refuses
                    # more than 2**23 entries itself). Count them, and charge
                    # them to the scan budget, before anything is extracted
                    # (B5).
                    files = list(archive.files)
                    if len(files) > _MAX_ARCHIVE_MEMBERS:
                        raise _too_many_members(len(files))
                    work = _SCAN_WORK.get()
                    if work is not None:
                        work[0] -= _SEVENZ_ENTRY_CHARGE * len(files)
                        if work[0] < 0:
                            raise _ScanBudgetExceeded()
                    # py7zr checks each name against `names` on the real file
                    # system, as it would before writing there, so the check
                    # does not depend on where the scan runs.
                    names = os.path.join(td, "names")
                    entries = _SevenZipEntries(td, names)
                    archive.extractall(path=names, factory=entries)
                expected = 0
                for f in files:
                    if not f.is_directory:
                        expected += 1
                if len(entries.entries) != expected:
                    raise _DecompressFailed(
                        f"py7zr listed {expected:,} entries that hold data and "
                        f"extracted {len(entries.entries):,}")
                for f in files:
                    finding = _sevenz_entry_type_finding(f)
                    if finding is not None:
                        yield f.filename, _LAYOUT, None, [finding]
                    if f.is_directory:
                        yield f.filename, _NOT_DATA, "directory", []
                for entry in entries.entries:
                    kind, body, findings = _read_member(entry.open, entry.name)
                    yield entry.name, kind, body, findings
                    body = None
        except (CouldNotRead, _ArchiveOverCap, _ScanBudgetExceeded):
            raise
        except Exception as exc:
            # py7zr raises many unrelated exception types for a bad archive.
            # Each of them means the same thing here: nothing inside it was
            # scanned. The caller reports that at HIGH.
            raise _fail(exc) from exc
        return
    raise _DecompressFailed(f"no decompressor for format {fmt!r}")


# ─── Pickle opcode scanning ────────────────────────────────────────────────

# Inside a pickle stream, opcodes appear sequentially. GLOBAL / STACK_GLOBAL
# push a callable named by (module, name); REDUCE pops a callable and its
# args; etc. For GLOBAL and INST the names are the opcode argument. For
# STACK_GLOBAL they are the top two stack items, which a pickle often
# pushes with BINGET from the memo, so the scanner keeps a small model of
# the stack and the memo.

# A sentinel pushed on the simulated stack for non-string values. The
# only thing the STACK_GLOBAL resolver cares about is the top-two values
# being strings; non-strings flow through as opaque markers.
class _NonStringItem:
    __slots__ = ()
    def __repr__(self):
        return "<non-string>"
_NON_STRING = _NonStringItem()


class _MarkItem:
    __slots__ = ()
    def __repr__(self):
        return "<mark>"
_MARK = _MarkItem()


# A sentinel for a value the model has forgotten (past its bounds, see
# below). The unpickler may hold a string there, so a STACK_GLOBAL over it
# counts as naming an import. A plain non-string does not: STACK_GLOBAL over
# an empty stack fails in the unpickler before it imports anything, and an
# .npy member starts with that opcode byte.
class _UnknownItem:
    __slots__ = ()
    def __repr__(self):
        return "<forgotten>"
_UNKNOWN = _UnknownItem()


# Opcodes that push exactly one string onto the pickle stack.
_PUSH_STRING_OPS = {
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
    "SHORT_BINSTRING", "BINSTRING", "STRING",
}
# Memoize-store opcodes (don't change stack, just record top in memo).
_MEMO_STORE_OPS = {"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"}

# Bounds on the model of the unpickler's stack and memo, so a stream of a
# billion one-byte pushes or memo stores (a few MB under gzip) cannot
# exhaust memory. Past a bound the model forgets its oldest state. A
# STACK_GLOBAL whose names it no longer has resolves to <unresolvable>,
# which is flagged HIGH, and counts as naming an import, so a member that
# does not parse is still scanned. The model never resolves to a wrong name.
_MODEL_STACK_LIMIT = 1 << 20
_MODEL_MEMO_LIMIT = 1 << 20
# Memo-fetch opcodes (push memo'd value onto stack).
_MEMO_FETCH_OPS = {"GET", "BINGET", "LONG_BINGET"}


def _import_target(module, name) -> str:
    """module.name of an import, with "<long line>" for a part too long to
    read (_LARGE)."""
    m = module if isinstance(module, str) else "<long line>"
    n = name if isinstance(name, str) else "<long line>"
    return f"{m}.{n}"


def _apply_stack_effect(op, stack: list, forgot: bool = False) -> None:
    """Apply an opcode's documented stack effect (pickletools stack_before
    and stack_after) to the model. A value whose type the opcode fixes (an
    int, a tuple, a dict) is a non-string. Any other (what REDUCE, BUILD or
    NEWOBJ returns) is unknown: it may be a string, so a STACK_GLOBAL over
    it may be an import.
    An opcode that takes a slice pops down to the topmost mark, as the
    unpickler does. An opcode that pops more items than there are above
    the topmost mark, or a slice with no mark, fails in both unpicklers
    ("unpickling stack underflow", "could not find MARK"), and raises
    ValueError here, unless the model has forgotten the bottom of the stack
    (`forgot`). POP pops a mark as readily as an item, as both do."""
    before = op.stack_before
    if pickletools.markobject in before:
        while stack and stack[-1] is not _MARK:
            stack.pop()
        if stack:
            stack.pop()
        elif not forgot:
            raise ValueError(f"{op.name}: could not find MARK")
        n_pop = before.index(pickletools.markobject)
    else:
        n_pop = len(before)
    if op.name != "POP" and not forgot:
        above = 0
        for item in reversed(stack):
            if above == n_pop or item is _MARK:
                break
            above += 1
        if above < n_pop:
            raise ValueError(f"{op.name}: unpickling stack underflow")
    del stack[max(0, len(stack) - n_pop):]
    for item in op.stack_after:
        stack.append(_MARK if item is pickletools.markobject else
                     _UNKNOWN if item is pickletools.anyobject else _NON_STRING)


def _scan_pickle_stream(data: bytes, location_prefix: str) -> list[PickleFinding]:
    """Scan one pickle stream for GLOBAL/STACK_GLOBAL/INST/OBJ opcodes
    outside the allow-list. See _simulate."""
    return _simulate(data, location_prefix).findings


def _frame_cut_finding(op_name: str, pos: int, frame_end: int, after: int,
                       location: str) -> PickleFinding:
    """The finding for an opcode that does not end inside the FRAME it
    starts in, or a FRAME that starts inside another with bytes of it left.
    The pure-Python unpickler fails there ("pickle exhausted before end of
    frame", "beginning of a new frame before end of current frame"). The C
    unpickler reads on, and over a stream with no peek (a BytesIO, as
    torch.load reads data.pkl) it drops what was left of the frame and
    reads the argument from the bytes after it, so it runs opcodes a parse
    in order does not see. pickle.dumps never writes either: it ends a
    frame before an opcode that would not fit, and writes a large argument
    outside any frame."""
    if op_name == "FRAME" and after < frame_end:
        what = (f"A FRAME at offset {pos} starts inside another frame that "
                f"has {frame_end - after} bytes left")
    else:
        what = (f"The {op_name} opcode at offset {pos} runs {after - frame_end} "
                f"bytes past the end of the FRAME it starts in")
    return PickleFinding(
        severity="HIGH",
        rule_id="pickle.opcode.frame_cut",
        reason=(
            f"{what}. The pure-Python unpickler fails there, and the C "
            f"unpickler reads on from a place that depends on the stream it "
            f"reads from, so the loaders run different opcodes from here, and "
            f"this stream has not been cleared. pickle.dumps never writes "
            f"this."
        ),
        location=f"{location}:opcode_pos={pos}",
    )


class _Model:
    """The unpickler's stack and memo as one loader sees them (see
    _simulate). Values are strings, _NON_STRING, _UNKNOWN or _MARK."""

    __slots__ = ("stack", "memo", "memo_floor", "forgot_stack")

    def __init__(self, memo=None, memo_floor=None):
        self.stack: list = []
        self.memo: dict = {} if memo is None else memo
        # Set once the memo holds more than _MODEL_MEMO_LIMIT keys. From then
        # on the unpickler's len(memo) is at least memo_floor, so MEMOIZE
        # writes at an index of memo_floor or more. Keys below it are kept
        # exact, and new keys are no longer recorded.
        self.memo_floor = memo_floor
        # Set once the bottom of the stack has been forgotten. From then on
        # a pop past what is kept, or a mark the model no longer has, gives
        # _UNKNOWN.
        self.forgot_stack = False

    def pop(self):
        if self.stack:
            return self.stack.pop()
        return _UNKNOWN if self.forgot_stack else _NON_STRING

    def top(self):
        if self.stack:
            return self.stack[-1]
        return _UNKNOWN if self.forgot_stack else _NON_STRING

    def step(self, op_info, op_name: str, arg, pos: int):
        """Apply one opcode. Returns (target, named) for a STACK_GLOBAL, the
        module.name it resolves to and whether it may import, else None.
        Raises ValueError where both unpicklers fail."""
        stack = self.stack
        if len(stack) > _MODEL_STACK_LIMIT:
            # Forget the bottom of the stack. Pops that reach past what is
            # kept give _UNKNOWN, so nothing resolves wrongly and a
            # STACK_GLOBAL over them still counts as a possible import.
            del stack[:len(stack) - _MODEL_STACK_LIMIT // 2]
            self.forgot_stack = True

        # ── push opcodes ─────────────────────────────────────────────────
        if op_name in _PUSH_STRING_OPS:
            if arg is _LARGE:
                # A string the streaming parse skipped. Unknown, so a
                # STACK_GLOBAL over it counts as a possible import.
                stack.append(_UNKNOWN)
            else:
                stack.append(arg if isinstance(arg, str) else _NON_STRING)
            return None
        if op_name == "DUP":
            stack.append(self.top())
            return None

        # ── memo store/fetch ─────────────────────────────────────────────
        # MEMOIZE stores at index len(memo), as pickle.load does. A separate
        # counter drifts from that as soon as a PUT names an index of its
        # own, and then BINGET resolved to a different string than the
        # unpickler fetches. A store is recorded even when the model's stack
        # is empty, so the indices stay aligned.
        if op_name in _MEMO_STORE_OPS and arg is _LARGE:
            # A PUT whose index line was too long to read: any slot may hold
            # anything from now on.
            self.memo_floor = 0
            self.memo.clear()
            return None
        if op_name in _MEMO_FETCH_OPS and arg is _LARGE:
            stack.append(_UNKNOWN)
            return None
        memo = self.memo
        if op_name in _MEMO_STORE_OPS:
            value = self.top()
            if self.memo_floor is None:
                memo[len(memo) if op_name == "MEMOIZE" else arg] = value
                if len(memo) > _MODEL_MEMO_LIMIT:
                    self.memo_floor = len(memo)
                    for key in [k for k in memo if not _below(k, self.memo_floor)]:
                        memo[key] = _UNKNOWN
            elif op_name != "MEMOIZE":
                # A MEMOIZE in the unpickler writes at len(memo), which is
                # memo_floor or more, so keys below the floor stay exact.
                # Keys at or above it are no longer known.
                if _below(arg, self.memo_floor):
                    memo[arg] = value
                elif arg in memo:
                    memo[arg] = _UNKNOWN
            return None
        if op_name in _MEMO_FETCH_OPS:
            if arg in memo:
                stack.append(memo[arg])
            elif self.memo_floor is not None and not _below(arg, self.memo_floor):
                stack.append(_UNKNOWN)
            else:
                # The unpickler fails on a key it never stored.
                stack.append(_NON_STRING)
            return None

        if op_name == "GLOBAL":
            stack.append(_NON_STRING)  # GLOBAL pushes the resolved callable
            return None

        if op_name == "STACK_GLOBAL":
            # The unpickler pops two items from above the topmost mark and
            # fails before importing anything when there are fewer
            # ("unpickling stack underflow"). Random bytes 93 2e
            # (STACK_GLOBAL, STOP) are that case. The model knows there are
            # fewer when it meets a mark first, or reaches the bottom of a
            # stack it has not forgotten.
            above, met_mark = 0, False
            for item in reversed(stack):
                if above == 2:
                    break
                if item is _MARK:
                    met_mark = True
                    break
                above += 1
            if above < 2 and (met_mark or not self.forgot_stack):
                raise ValueError(
                    f"at position {pos}, STACK_GLOBAL needs two items on "
                    f"the stack (unpickling stack underflow)")
            attr_name = self.pop()
            module_name = self.pop()
            stack.append(_NON_STRING)  # push the resolved callable
            if isinstance(module_name, str) and isinstance(attr_name, str):
                return f"{module_name}.{attr_name}", True
            # A name the model forgot may be a string the unpickler imports,
            # so this may be an import.
            return "<unresolvable>", (
                (module_name is _UNKNOWN or isinstance(module_name, str))
                and (attr_name is _UNKNOWN or isinstance(attr_name, str)))

        if op_name in ("FRAME", "STOP"):
            return None

        # ── everything else: the documented stack effect ─────────────────
        _apply_stack_effect(op_info, stack, self.forgot_stack)
        return None

    def stop_on_value(self) -> bool:
        return self.forgot_stack or (bool(self.stack) and self.stack[-1] is not _MARK)


# The most opcodes of one pickle _simulate records (see `record`).
_RECORD_MAX = 64


def _below(key, floor: int) -> bool:
    """`key` is an int memo index in [0, floor). A key too long to convert
    (see _int_key) is a tuple, never below a floor."""
    return isinstance(key, int) and 0 <= key < floor


def _simulate(data: bytes, location_prefix: str, stream=None,
              carried=None, record: list | None = None) -> _Probe:
    """Parse one pickle stream and report its imports. Nothing is unpickled.

    The stream is `data`, or `stream` (a binary file object) when it is given.

    Uses a minimal stack and memo model so STACK_GLOBAL resolution
    accounts for BINGET (memo-fetch) interleaved between string pushes.
    The naive last-two-pushes approach mis-resolves almost every legitimate
    numpy pickle.

    `carried` is the memo a loader that calls load() again on one Unpickler
    holds from the pickles before this one (`memo_state` of the probe of
    the one before), or None for the first pickle of a stream. Both
    unpicklers keep their memo from one load() to the next, so a GET of a
    key this pickle never stored returns what an earlier pickle stored, and
    a MEMOIZE writes at the length of the whole memo, so indices differ
    from a fresh Unpickler's (F7). The parse then models both loaders at
    once, a fresh Unpickler for each pickle and one Unpickler for all, and
    reports what either would import.

    With `record`, the first _RECORD_MAX opcodes are appended to it as
    (name, argument), a STACK_GLOBAL's argument being the target a fresh
    Unpickler resolves, then None if there were more (see _legacy_layout).

    The returned probe also says whether the stream reached STOP and
    whether any opcode named an importable target, which the walker uses to
    decide whether bytes are a pickle at all.
    """
    findings = _Findings(_MAX_FINDINGS_PER_STREAM)
    max_proto = 0
    named = False
    reached_stop = False
    stop_on_value = False
    error = ""
    models = [_Model()]
    if carried is not None and (carried[0] or carried[1] is not None):
        models.append(_Model(memo=carried[0], memo_floor=carried[1]))

    one_step = models[0].step if len(models) == 1 else None
    f = io.BytesIO(data) if stream is None else stream
    # The size of the stream, when it is known (see _StreamProbe.end).
    end = len(data) if stream is None else getattr(stream, "end", None)
    work = _SCAN_WORK.get()
    # The end of the FRAME the parse is in. The pure-Python unpickler reads
    # a whole frame before it runs it, so its next load starts at the end
    # of the frame, where the C unpickler and this parse start right after
    # the STOP.
    frame_end = None
    # Where the opcode being read starts: the end of the one before.
    next_start = f.tell()
    try:
        for op_info, arg, pos in _genops(f):
            next_start = f.tell()
            op_name = op_info.name
            if work is not None:
                work[0] -= 1
                if work[0] < 0:
                    raise _ScanBudgetExceeded()
            max_proto = max(max_proto, op_info.proto)
            if frame_end is not None:
                if pos >= frame_end:
                    frame_end = None    # the frame was read to its end
                elif f.tell() > frame_end:
                    # It starts in the frame and ends past it.
                    named = True
                    findings.append(_frame_cut_finding(
                        op_name, pos, frame_end, f.tell(), location_prefix))
                    frame_end = None
                elif op_name == "FRAME" and f.tell() < frame_end:
                    # A frame inside a frame with bytes of it left. The
                    # pure-Python unpickler fails here. A new frame inside
                    # the old one is read in order by the C unpickler, as
                    # here, and one longer than the stream fails it too
                    # (random bytes give that), so only a new frame that
                    # ends past the old one and inside the stream makes the
                    # C unpickler drop bytes and read on from elsewhere.
                    new_end = f.tell() + arg
                    if new_end > frame_end and (end is None or new_end <= end):
                        named = True
                        finding = _frame_cut_finding(
                            op_name, pos, frame_end, f.tell(), location_prefix)
                        findings.append(finding)
                        if end is None and hasattr(f, "frame_checks"):
                            # Moot when the stream ends before the new frame
                            # does (see _stream_member).
                            f.frame_checks.append((finding, new_end - 1))

            # ── GLOBAL / STACK_GLOBAL / INST / OBJ — the analysis points ─
            if op_name == "GLOBAL":
                # find_class imports the module before it looks at the name,
                # so any GLOBAL that parses is an import, whatever its names.
                named = True
                target = _import_target(*arg)
                if target not in _SAFE_PICKLE_MODULES:
                    findings.append(PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.global_unsafe",
                        reason=(
                            f"Pickle GLOBAL opcode references '{target}' which "
                            f"is NOT on the safe-module allow-list. Classic "
                            f"malicious-pickle attack vector (e.g. os.system, "
                            f"subprocess.run, builtins.eval). Defender review "
                            f"required before loading."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    ))
            elif op_name in {"INST", "OBJ"}:
                if op_name == "INST":
                    named = True
                    target = _import_target(*arg)
                else:
                    target = str(arg)
                if target not in _SAFE_PICKLE_MODULES:
                    findings.append(PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.inst_obj_unsafe",
                        reason=(
                            f"Pickle INST/OBJ opcode targets '{target}' which "
                            f"is NOT on the safe-module allow-list. Old-style "
                            f"class instantiation can invoke arbitrary code."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    ))

            # Each loader's model takes the opcode. A GLOBAL or INST is
            # reported above, before a stack its opcode fails on stops
            # the parse, as the unpickler imports before it fails.
            if one_step is not None:
                resolved = (one_step(op_info, op_name, arg, pos),)
            else:
                resolved = [m.step(op_info, op_name, arg, pos) for m in models]
            if record is not None:
                if len(record) < _RECORD_MAX:
                    record.append((op_name, resolved[0][0] if op_name == "STACK_GLOBAL" else arg))
                elif len(record) == _RECORD_MAX:
                    record.append(None)

            if op_name == "STACK_GLOBAL":
                # Each loader's model resolves it. Each target that is not
                # allowed is reported once.
                reported = set()
                for target, may_import in resolved:
                    named = named or may_import
                    if target in _SAFE_PICKLE_MODULES or target in reported:
                        continue
                    reported.add(target)
                    findings.append(PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.stack_global_unsafe",
                        reason=(
                            f"Pickle STACK_GLOBAL resolves to '{target}' which "
                            f"is NOT on the safe-module allow-list. Defender "
                            f"review required before loading."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    ))
                continue

            if op_name == "FRAME":
                frame_end = f.tell() + arg
                continue

            if op_name == "STOP":
                reached_stop = True
                stop_on_value = any(m.stop_on_value() for m in models)
                if (frame_end is not None and frame_end > f.tell()
                        and (end is None or frame_end < end)):
                    # The frame runs past the STOP, and bytes follow the end
                    # of the frame. The loaders resume at two different
                    # places, so this is reported, never cleared. A frame
                    # that reaches the end of the stream leaves the
                    # pure-Python unpickler at its end (it reads what there
                    # is), and the C unpickler fails at a frame longer than
                    # the stream, so the walk on from the STOP covers both.
                    # With the size not known yet (an archive member read
                    # in order), the check is made once it is
                    # (_stream_member).
                    named = True
                    finding = PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.frame_past_stop",
                        reason=(
                            f"A FRAME declares {frame_end - f.tell()} bytes past "
                            f"the STOP that ends its pickle. The pure-Python "
                            f"unpickler's next load starts at the end of the "
                            f"frame, the C unpickler's right after the STOP, so "
                            f"they read different pickles from here, and this "
                            f"stream has not been cleared. pickle.dumps never "
                            f"writes a frame that runs past its STOP."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    )
                    findings.append(finding)
                    if end is None and hasattr(f, "frame_checks"):
                        f.frame_checks.append((finding, frame_end))
                continue
    except _PARSE_ERRORS as e:
        error = f"{type(e).__name__}: {str(e)[:120]}"
        if frame_end is not None and next_start < frame_end < f.tell():
            # The read that failed started in the frame and went past its
            # end. The C unpickler reads the rest of that argument from the
            # bytes after the frame, and may read on where this parse
            # stopped, so it is reported wherever the pickle is (B2).
            named = True
            findings.append(_frame_cut_finding(
                "failing", next_start, frame_end, f.tell(), location_prefix))
        # 0.5.0 named pickletools.UnpicklingError here, which does not
        # exist, so building the except tuple raised AttributeError and every
        # unparseable stream crashed the scan. Raised from MEDIUM to HIGH:
        # opcodes after the parse error were not scanned, and an unpickler
        # runs the opcodes before that point before it notices the error.
        findings.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.opcode.parse_error",
            reason=(
                f"Pickle stream could not be parsed ({error}), so the opcodes "
                f"after that point were NOT scanned and this stream has not "
                f"been cleared. nullifAI-class attacks include broken-pickle "
                f"bypasses, and an unpickler runs every opcode before the "
                f"break before it fails."
            ),
            location=location_prefix,
        ))
    reuse = models[-1]
    return _Probe(reached_stop, max_proto, named, error, findings, f.tell(),
                  stop_on_value, (reuse.memo, reuse.memo_floor))


# ─── Recursive walker ──────────────────────────────────────────────────────

@dataclass
class _Scan:
    """What a scan has recorded so far."""
    layers: list[str] = field(default_factory=list)
    findings: _Findings = field(
        default_factory=lambda: _Findings(_MAX_FINDINGS_PER_SCAN))
    pickle_streams: int = 0
    skipped_storage: int = 0
    # .npy arrays (files or members) whose bytes are exactly an array's
    # data (S1): analysed, as a pickle stream is.
    npy_arrays: int = 0
    layers_not_listed: int = 0
    # Archive entries with no data of their own (directories, links).
    not_data: int = 0
    # The entries of the zip archives open at once, one inside the other
    # (see _check_zip_directory).
    open_zip_entries: list = field(default_factory=lambda: [0])

    def log(self, entry: str) -> None:
        """Record a layer walked. Past _MAX_LAYERS_LISTED it is only
        counted, so the record does not grow with the member count."""
        if len(self.layers) < _MAX_LAYERS_LISTED:
            self.layers.append(entry)
        else:
            self.layers_not_listed += 1


def _unscanned_rest(location: str, offset: int, whole: bool) -> PickleFinding:
    """The finding for a pickle view whose parse ran out of its work budget
    at `offset`. `whole` is the input or a layer's output,
    as opposed to an archive member."""
    what = "This stream" if whole else "This archive member"
    return PickleFinding(
        severity="HIGH",
        rule_id="pickle.stream_unscanned" if whole else "pickle.archive_member_unscanned",
        reason=(
            f"{what} was parsed as pickle after pickle, and the parse ran out "
            f"of its work budget ({_STREAM_PARSE_BUDGET} opcode bytes for the "
            f"pickles after the first) at offset {offset}, so "
            f"the rest was NOT scanned and it has not been cleared. A loader "
            f"that calls pickle.load again runs each pickle in it. Scan it "
            f"with a loader that refuses pickles, or split it and scan the "
            f"parts."
        ),
        location=f"{location}:offset={offset}",
    )


def _zip_view_opens(src, scan, location: str) -> bool:
    """zipfile would open the seekable file `src` as a zip: it finds an end
    record anywhere in the last 64 KiB, as zipfile.is_zipfile does, and the
    central directory before it reads. zipfile opens such a file whatever
    comes before the zip (torch.load does not: it opens a zip only when the
    file starts with a local header, and reads it with a reader of its
    own).

    A look that fails is not taken for no zip (N1): when zipfile raises
    while it reads the end record, the directory or the archive, the zipfile
    of another Python version, or another zip reader, may still open it, so
    that is HIGH pickle.decompress_failed.zip and the zip view is not
    walked. The one refusal taken as no zip is a classic end record whose
    directory would start before the file, which zipfile refuses on every
    version (_zip_refused): random bytes give that shape."""
    src.seek(0, 2)
    size = src.tell()
    src.seek(max(0, size - _ZIP_TAIL))
    if b"PK\x05\x06" not in src.read(_ZIP_TAIL):
        return False
    try:
        endrec = zipfile._EndRecData(src)
        if not endrec or _zip_refused(endrec):
            return False
        _check_zip_directory(src, scan.open_zip_entries[0])
        src.seek(0)
        with zipfile.ZipFile(src, "r"):
            return True
    except _ArchiveOverCap:
        return True     # a zip, too big to read: walking it reports that
    except (_DecompressFailed,) + _DECOMPRESS_ERRORS as exc:
        failure = exc if isinstance(exc, _DecompressFailed) else _fail(exc)
        _report_decompress_failed(
            scan, "zip", f"{failure} (an end record was found behind the "
            f"start of the file, and could not be read)", location)
        return False


def _walk(
    src,
    location: str,
    depth: int,
    scan: _Scan,
    whole: bool = True,
    member: str = "",
    pickle_view: bool = True,
) -> None:
    """Walk the seekable binary file `src`: its pickle view and every
    container view it has.

    The pickle view is always walked (unless `pickle_view` is false, when it
    has been walked already): a file that is a container can also be a
    pickle that pickle.load runs, and a container view never pre-empts it.
    The container views are every format the first bytes are valid as (see
    _container_views), and zip when zipfile would open it through a prefix.

    whole: `src` is the entire input or the entire output of a single-stream
    layer (gzip, bzip2, xz, zstd), as opposed to one member of a
    multi-member archive. Whole input that is neither a container nor a
    pickle stream means nothing was analysed, which is a HIGH finding.

    member: the member name when `src` is one member of an archive.
    """
    if depth > _MAX_DEPTH:
        scan.findings.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.recursion_cap",
            reason=(
                f"Layers are nested deeper than the depth cap of {_MAX_DEPTH}, "
                f"so the content below layer {_MAX_DEPTH} was NOT scanned and "
                f"this artifact has not been cleared. Possible zip-bomb or "
                f"deliberate nesting to hide a payload from scanners. Raised "
                f"from MEDIUM: at the default HIGH severity floor a MEDIUM let "
                f"unscanned content pass a gate. Unwrap and scan the inner "
                f"layers separately before trusting the artifact."
            ),
            location=location,
        ))
        return
    src.seek(0, 2)
    size = src.tell()
    src.seek(0)
    head = src.read(_SNIFF_BYTES)
    views = _container_views(head)
    if "zip" not in views and _zip_view_opens(src, scan, location):
        views.append("zip")
    if pickle_view:
        _pickle_view(src, size, head, location, scan, whole, member, lead=bool(views))
    for fmt in views:
        scan.log(f"{location}={fmt}")
        src.seek(0)
        _walk_container(src, fmt, location, depth, scan)


def _npy_pickle_view(src, size: int, head: bytes, location: str, scan: _Scan,
                     whole: bool) -> bool:
    """The view np.load(allow_pickle=True) takes of a file or member that
    starts with the .npy magic: when its dtype may hold objects, the bytes
    after the header are walked as pickle after pickle and reported,
    whatever they hold. Otherwise its bytes after the header are storage
    when they are exactly the array's data, and HIGH when they are not or
    the header cannot be read (S1). The walk from the start
    (_pickle_view) is made as well. Returns whether it is an .npy."""
    src.seek(len(head))
    npy = _npy_view(head, src.read)
    if npy is None:
        return False
    npy_kind, detail, _ = npy
    if npy_kind == "unparsed":
        finding = _npy_unparsed_finding(detail)
        finding.location = location + finding.location
        scan.findings.append(finding)
        return True
    if npy_kind != "object":
        offset, data_bytes = detail
        finding = _npy_storage_finding(data_bytes, size - offset)
        if finding is None:
            scan.log(f"{location}<npy data>=npy")
            scan.npy_arrays += 1
            if not whole:
                scan.skipped_storage += 1
        else:
            finding.location = location + finding.location
            scan.findings.append(finding)
        return True
    where = f"{location}<npy data>"
    src.seek(detail)
    reader = _StreamProbe(src, _UNBUDGETED, seekable=True, end=size, start=detail)
    first, following, refused = _walk_sequence(reader, size, where, lead=False)
    scan.log(f"{where}=npy_object")
    scan.pickle_streams += 1
    scan.findings.extend(first.findings)
    scan.findings.extend(following)
    if refused is not None:
        scan.findings.append(_unscanned_rest(where, refused, whole))
    return True


def _pickle_view(src, size: int, head: bytes, location: str, scan: _Scan,
                 whole: bool, member: str, lead: bool) -> None:
    """Walk `src` from its start as pickle after pickle (_walk_sequence)
    and report what a load would run.

    With `lead` (the file also has a container view), its parses are
    reported only when they name an import, under the location
    "<leading pickle>": the first bytes of a container are its header, and
    a gzip, xz, 7z or zstd magic is not an opcode at all.

    Otherwise the file is classified as a pickle when its first parse
    reaches STOP, names an import, opens with a pickle protocol header, or
    has a member name that says a loader unpickles it. Whole input that is
    none of these is HIGH pickle.unrecognised_input. A member that is none
    of these is logged as unknown: archives hold metadata and tensor data.
    """
    npy = _npy_pickle_view(src, size, head, location, scan, whole)
    where = f"{location}<leading pickle>" if lead else location
    src.seek(0)
    reader = _StreamProbe(src, _UNBUDGETED, seekable=True, end=size)
    first, following, refused = _walk_sequence(reader, size, where, lead)
    # Any refusal is HIGH (see _stream_member).
    unscanned = (_unscanned_rest(where, refused, whole)
                 if refused is not None else None)
    if lead:
        if first.named_import:
            scan.findings.extend(first.findings)
        scan.findings.extend(following)
        if unscanned is not None:
            scan.findings.append(unscanned)
        return
    fmt = _magic_format(head)
    if fmt is None:
        if first.reached_stop:
            fmt = _headerless_label(first)
        elif first.named_import:
            # It does not parse, but it imports something (by GLOBAL, INST,
            # or STACK_GLOBAL over names fetched from the memo), and an
            # unpickler runs the import before it reaches the break.
            fmt = "pickle_malformed"
        elif npy:
            # The walk from the start fails at the .npy magic, and the npy
            # view (above) has analysed or reported it (S1).
            fmt = "npy"
        elif not whole and _PICKLE_MEMBER_NAME.search(member):
            # The member's name says a loader unpickles it, so a parse
            # failure is reported whatever it was.
            fmt = "pickle_malformed"
        else:
            fmt = "unknown"
    scan.log(f"{location}={fmt}")
    if fmt in ("unknown", "npy"):
        if whole and fmt == "unknown":
            scan.findings.append(PickleFinding(
                severity="HIGH",
                rule_id="pickle.unrecognised_input",
                reason=(
                    f"Input is neither a recognised container (gzip, bzip2, "
                    f"xz, zstd, 7z, zip, tar) nor a parseable pickle stream "
                    f"({first.error}), so NOTHING was "
                    f"scanned and it has not been cleared. It may use a "
                    f"compression format weightprobe does not recognise."
                ),
                location=location,
            ))
        if unscanned is not None:
            scan.findings.append(unscanned)
        # A member of a multi-member archive that is not a pickle is normal
        # (tensor storage, a version file, JSON) and is only logged.
        return
    scan.pickle_streams += 1
    scan.findings.extend(first.findings)
    scan.findings.extend(following)
    if unscanned is not None:
        scan.findings.append(unscanned)


def _walk_container(src, fmt: str, location: str, depth: int, scan: _Scan) -> None:
    """Decompress or unpack the container `src` (a seekable binary file) and
    walk what is inside. `location` and `depth` are the container's own."""
    if fmt in _STREAM_READERS:
        with tempfile.TemporaryFile() as tmp:
            try:
                _decompress_to(src, fmt, tmp)
            except _StreamOverCap:
                scan.findings.append(PickleFinding(
                    severity="HIGH",
                    rule_id="pickle.stream_over_cap",
                    reason=(
                        f"The {fmt} layer decompresses to more than the "
                        f"{_MAX_STREAM_BYTES}-byte cap on decompressed output, so its "
                        f"content was NOT scanned and this artifact has not been "
                        f"cleared. A small stream that expands this far is the shape "
                        f"of a decompression bomb. If the content is expected to be "
                        f"this large, decompress it and scan the result directly."
                    ),
                    location=f"{location}/<{fmt}>",
                ))
                return
            except _DecompressFailed as exc:
                _report_decompress_failed(scan, fmt, str(exc), location)
                return
            _walk(tmp, f"{location}/<{fmt}>", depth + 1, scan, whole=True)
            return

    n_members = 0
    failure = None
    over_cap = None
    members = _iter_members(src, fmt, scan.open_zip_entries)
    try:
        while True:
            try:
                member_name, kind, body, member_findings = next(members)
            except StopIteration:
                break
            except _DecompressFailed as exc:
                failure = str(exc)
                break
            except _ArchiveOverCap as exc:
                over_cap = exc
                break
            work = _SCAN_WORK.get()
            if work is not None and kind != _LAYOUT:
                work[0] -= _MEMBER_CHARGE
                if work[0] < 0:
                    raise _ScanBudgetExceeded()
            sub_location = f"{location}/<{fmt}>/{member_name}"
            if kind == _LAYOUT:
                scan.log(f"{sub_location}={'legacy_layout' if fmt == 'tar' else 'entry_type'}")
                for f in member_findings:
                    f.location = sub_location + f.location
                scan.findings.extend(member_findings)
                continue
            if kind == _NOT_DATA:
                # Counted and logged. It has nothing for a loader to read.
                scan.log(f"{sub_location}={body}")
                scan.not_data += 1
                continue
            n_members += 1
            if kind == _OVER_CAP:
                # A member we could not read is not a clean member. HIGH is
                # deliberate: it is the CLI's default severity floor, so an
                # unscanned member blocks a gate rather than passing quietly.
                scan.findings.append(PickleFinding(
                    severity="HIGH",
                    rule_id="pickle.archive_member_unscanned",
                    reason=(
                        f"Archive member {member_name!r} exceeds the "
                        f"{_MAX_EXTRACTED_BYTES}-byte scan cap and opens as a "
                        f"container, so it was NOT scanned and "
                        f"this archive has not been cleared. A crafted archive "
                        f"can declare an oversize member to hide a payload from "
                        f"scanners while leaving it readable for a loader. "
                        f"Extract and scan this member separately before "
                        f"trusting the artifact."
                    ),
                    location=sub_location,
                ))
            elif kind == _PARSED:
                # Its pickle view was walked as it was read.
                label, zip_body = body
                scan.log(f"{sub_location}={label}")
                if label == "storage":
                    scan.skipped_storage += 1
                elif label == "npy":
                    scan.skipped_storage += 1
                    scan.npy_arrays += 1
                elif label != "npy_not_analysed":
                    scan.pickle_streams += 1
                for f in member_findings:
                    f.location = sub_location + f.location
                scan.findings.extend(member_findings)
                if zip_body is not None:
                    _walk(io.BytesIO(zip_body), sub_location, depth + 1, scan,
                          whole=False, member=member_name, pickle_view=False)
            elif kind == _STORAGE:
                # Tensor storage, recognised by its content. Counted and
                # logged, so nothing in the archive is dropped silently.
                scan.log(f"{sub_location}=storage")
                scan.skipped_storage += 1
            else:
                # In ZIP archives produced by modern torch.save, the actual
                # pickle is in `data.pkl` or similar. Walk every member. A
                # member that is not a pickle (metadata) is logged as
                # 'unknown' and not flagged.
                _walk(io.BytesIO(body), sub_location, depth + 1, scan,
                      whole=False, member=member_name)
            body = None
    finally:
        members.close()

    if over_cap is not None:
        scan.findings.append(PickleFinding(
            severity="HIGH",
            rule_id=over_cap.rule_id,
            reason=(
                f"The {fmt} archive was not unpacked further, because "
                f"{over_cap}. What it holds was NOT fully scanned and this "
                f"archive has not been cleared. An archive reader keeps "
                f"a record of every entry, so an archive of many small "
                f"entries could otherwise exhaust memory. A model checkpoint "
                f"is far below this cap. Extract the archive and scan its "
                f"members separately before trusting the artifact."
            ),
            location=location,
        ))
        return
    if failure is not None:
        _report_decompress_failed(scan, fmt, failure, location)
        return
    if n_members == 0:
        scan.findings.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.archive_empty",
            reason=(
                f"The {fmt} archive holds no file members, so NOTHING was "
                f"scanned and it has not been cleared. A scan that analysed "
                f"nothing is not a clean result."
            ),
            location=location,
        ))


def _report_decompress_failed(scan: _Scan, fmt: str, failure: str, location: str) -> None:
    scan.findings.append(PickleFinding(
        severity="HIGH",
        rule_id=f"pickle.decompress_failed.{fmt}",
        reason=(
            f"Detected a {fmt} layer but decompression failed "
            f"({failure}), so what is inside it was NOT fully "
            f"scanned and this artifact has not been cleared. "
            f"The format may be malformed or need a dependency weightprobe "
            f"does not have. nullifAI-class attacks include malformed-"
            f"archive bypasses, and a header edit that breaks the archive "
            f"reader is one of them. Raised from LOW in 0.5.0: at the "
            f"default HIGH severity floor a LOW let an unreadable archive "
            f"pass a gate, which is the fail-open case weightprobe's own "
            f"security policy treats as a vulnerability."
        ),
        location=location,
    ))


# ─── Top-level entry point ─────────────────────────────────────────────────

def scan_pickle_deep(path: Path | str) -> PickleDeepReport:
    """Scan a (possibly compressed) pickle file. Returns PickleDeepReport.

    A zip, tar, 7z, gzip, bzip2 or xz file is read from disk as it is
    unpacked, never whole, so an archive of any size is scanned member by
    member under the member cap. Any other input is read whole.

    Does not raise on findings. Raises weightprobe.errors.CouldNotRead when
    the file is missing, is not a regular file, or cannot be read.
    """
    p = Path(path)
    scan = _Scan()
    token = _SCAN_WORK.set([_MAX_SCAN_OPCODES])
    try:
        with _fs.open_binary(p) as fh:
            try:
                _walk(fh, "", 0, scan, whole=True)
            except _ScanBudgetExceeded:
                scan.findings.append(PickleFinding(
                    severity="HIGH",
                    rule_id="pickle.scan_budget_exceeded",
                    reason=(
                        f"The scan used its budget of {_MAX_SCAN_OPCODES:,} "
                        f"pickle opcodes over every member and view (each "
                        f"archive entry costs {_MEMBER_CHARGE}, and each 7z "
                        f"entry {_SEVENZ_ENTRY_CHARGE} more), and stopped, "
                        f"so what follows was NOT scanned and this artifact has "
                        f"not been cleared. An archive of many members, or of "
                        f"members that each parse as long runs of pickles, is "
                        f"the shape of a denial of service. Extract the members "
                        f"and scan them separately."
                    ),
                    location="",
                ))
    finally:
        _SCAN_WORK.reset(token)

    if scan.pickle_streams == 0 and scan.npy_arrays == 0 and not any(
            f.severity == "HIGH" for f in scan.findings):
        # Only reachable through an archive: whole input that is not a
        # container or a pickle already has its own finding. An archive whose
        # members are all text, tensor data or empty gave no pickle stream to
        # scan, and nothing analysed is not a clean result.
        scan.findings.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.archive_no_pickle",
            reason=(
                "The input was unpacked, but none of its members is a pickle "
                "stream, so NO pickle opcodes were scanned and it has not been "
                "cleared. A member that a loader unpickles may use an encoding "
                "or format weightprobe does not recognise."
            ),
            location="",
        ))
    # The walk logs the top layer first, as "=<format>".
    initial_fmt = scan.layers[0].split("=", 1)[1] if scan.layers else "unknown"

    return PickleDeepReport(
        file_path=str(p),
        detected_format=initial_fmt,
        layers_walked=scan.layers,
        pickle_streams_scanned=scan.pickle_streams,
        findings=list(scan.findings),
        n_findings=len(scan.findings) + sum(scan.findings.not_listed.values()),
        n_members_skipped_storage=scan.skipped_storage,
        n_layers_not_listed=scan.layers_not_listed,
        n_members_not_data=scan.not_data,
        n_findings_not_listed=sum(scan.findings.not_listed.values()),
        findings_not_listed=dict(sorted(scan.findings.not_listed.items())),
    )
