"""Fetch only the pcb1/ members of the official VisA tar via parallel HTTP Range requests.

The archive is an uncompressed tar, so each category is stored contiguously. We sample tar headers at
48 evenly spaced offsets to bracket pcb1/, download that bracket in parallel 8 MB ranges, then walk the
tar headers locally to cut out exactly the pcb1/ members. Bytes are identical to the official archive;
we record the byte range, the S3 ETag and (later) per-file hashes in the manifest.
Usage (stdlib only):  python scripts/fetch_visa_range.py data/raw
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
CAT = "pcb1/"
CHUNK = 8 << 20


def get_range(a, b, tries=10):
    for k in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == b - a:
                return data
            raise IOError(f"short read {len(data)} of {b - a}")
        except Exception as e:
            print(f"  retry {k + 1} for {a}-{b}: {e}", flush=True)
            time.sleep(2 + 2 * k)
    raise IOError(f"range {a}-{b} failed")


def parse_header(block):
    if len(block) < 512 or block[257:262] != b"ustar":
        return None
    chk = int(block[148:156].split(b"\0")[0].strip() or b"0", 8)
    if chk != sum(block[:148]) + 8 * 32 + sum(block[156:512]):
        return None
    name = block[0:100].split(b"\0")[0].decode("utf-8", "replace")
    prefix = block[345:500].split(b"\0")[0].decode("utf-8", "replace")
    if prefix:
        name = prefix + "/" + name
    size = int(block[124:136].split(b"\0")[0].strip() or b"0", 8)
    return {"name": name.lstrip("./"), "size": size}


def first_header_after(off, size):
    off -= off % 512
    data = get_range(off, min(off + (1 << 20), size))
    for i in range(0, len(data) - 511, 512):
        h = parse_header(data[i : i + 512])
        if h:
            return off + i, h
    return None


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as r:
        size, etag = int(r.headers["Content-Length"]), r.headers.get("ETag")
    offs = [int(size * k / 48) for k in range(48)]
    with ThreadPoolExecutor(12) as ex:
        found = list(ex.map(lambda o: first_header_after(o, size), offs))
    samples = sorted({(o, h["name"].split("/")[0] + "/") for o, h in (f for f in found if f)})
    idx = [i for i, (_, c) in enumerate(samples) if c == CAT]
    lo = samples[idx[0] - 1][0] if idx[0] > 0 else 0
    hi = samples[idx[-1] + 1][0] if idx[-1] + 1 < len(samples) else size
    print(f"bracket {lo / 2**20:.0f}-{hi / 2**20:.0f} MB ({(hi - lo) / 2**20:.0f} MB)", flush=True)

    raw = out_dir / "visa_bracket.bin"
    with open(raw, "wb") as f:
        f.truncate(hi - lo)
    starts = list(range(lo, hi, CHUNK))
    done = [0]

    def fetch(a):
        b = min(a + CHUNK, hi)
        data = get_range(a, b)
        with open(raw, "r+b") as f:
            f.seek(a - lo)
            f.write(data)
        done[0] += 1
        print(f"  {done[0]}/{len(starts)} chunks", flush=True)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(fetch, starts))

    buf = raw.read_bytes()
    pos, start, end = 0, None, None
    while pos + 512 <= len(buf):
        h = parse_header(buf[pos : pos + 512])
        if h is None:
            if start is not None:
                end = pos
                break
            pos += 512  # lo is a header boundary, but be tolerant
            continue
        is_cat = h["name"].startswith(CAT)
        if is_cat and start is None:
            start = pos
        if start is not None and not is_cat:
            end = pos
            break
        pos += 512 + ((h["size"] + 511) // 512) * 512
    end = end or pos
    out = out_dir / "visa_pcb1_range.tar"
    out.write_bytes(buf[start:end] + b"\0" * 1024)  # two zero blocks terminate the tar stream
    raw.unlink()
    meta = {"url": URL, "etag": etag, "archive_bytes": size, "range_start": lo + start, "range_end": lo + end,
            "range_bytes": end - start, "file": out.name,
            "note": "exact byte range of the official archive holding pcb1/, plus a 1024-byte tar terminator"}
    (out_dir / "visa_pcb1_range.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
