"""Copy the results Volume to a local folder and check it with SHA-256. File contents are only hashed and packed, never
parsed, printed or used. One .tar.gz per <phase>/<method> folder.
  On Modal (Volume mounted read-only): each file is read, its SHA-256 taken, and packed.
  Here: the archives are written to the target folder, read back from there, and every file inside is hashed again and
  compared with the Volume's SHA-256, name and size; the file list is also compared with a separate listing of the Volume.
    modal run experiments/copy_results.py --listing listing.json --target DIR
"""
import collections, hashlib, io, json, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import modal

app = modal.App("your-app-results-copy", image=modal.Image.debian_slim(python_version="3.12"))  # placeholder
vol = modal.Volume.from_name("your-results-volume")  # placeholder

@app.function(volumes={"/results": vol.with_mount_options(read_only=True)}, cpu=1, memory=2048, timeout=1200, max_containers=40)
def pack(group: str, names: list):
    root = Path("/results")
    def read(n):
        b = (root / n).read_bytes(); return n, len(b), hashlib.sha256(b).hexdigest(), b
    buf, sums = io.BytesIO(), {}
    with ThreadPoolExecutor(32) as ex, tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
        for i in range(0, len(names), 256):
            for n, size, h, b in ex.map(read, names[i:i + 256]):
                ti = tarfile.TarInfo(n); ti.size = size; tar.addfile(ti, io.BytesIO(b)); sums[n] = [size, h]
    data = buf.getvalue()
    yield json.dumps({"sums": sums, "archive_sha256": hashlib.sha256(data).hexdigest(), "archive_bytes": len(data)}).encode()
    for i in range(0, len(data), 4 << 20):
        yield data[i:i + (4 << 20)]

@app.local_entrypoint()
def main(listing: str, target: str):
    files = {p: s for p, s in json.loads(Path(listing).read_text())}
    out = Path(target); out.mkdir(parents=True, exist_ok=True)
    groups = collections.defaultdict(list)
    for p in sorted(files):
        parts = p.split("/"); groups["__".join(parts[:2]) if len(parts) > 2 else parts[0] + "__files"].append(p)
    t0 = time.time()
    def one(g):
        dest = out / f"{g}.tar.gz"
        if dest.exists(): raise RuntimeError(f"{dest} exists")
        it = pack.remote_gen(g, groups[g]); head = json.loads(next(it)); part = dest.with_suffix(".part")
        with open(part, "wb") as f:
            for c in it: f.write(c)
        h, got = hashlib.sha256(), {}
        with open(part, "rb") as f:
            while c := f.read(1 << 22): h.update(c)
        with tarfile.open(part, "r:gz") as tar:
            for m in tar: got[m.name] = [m.size, hashlib.sha256(tar.extractfile(m).read()).hexdigest()]
        ok = (h.hexdigest() == head["archive_sha256"] and got == head["sums"]
              and {n: s for n, (s, _) in got.items()} == {n: files[n] for n in groups[g]})
        if ok: part.rename(dest)
        print(f"{time.time()-t0:5.0f} s {'OK ' if ok else 'BAD'} {g}: {len(got)} files, archive {dest.name} {head['archive_bytes']/1e6:.1f} MB", flush=True)
        return g, ok, got, head["archive_sha256"]
    with ThreadPoolExecutor(6) as ex: res = list(ex.map(one, groups))
    good = [r for r in res if r[1]]
    allsums = {n: v for r in good for n, v in r[2].items()}
    with open(out / "SHA256SUMS_files.txt", "w") as f: f.writelines(f"{h}  {n}\n" for n, (s, h) in sorted(allsums.items()))
    with open(out / "SHA256SUMS_archives.txt", "w") as f: f.writelines(f"{a}  {g}.tar.gz\n" for g, _, _, a in good)
    print(f"archives {len(good)}/{len(res)} ok; files {len(allsums)}/{len(files)}; bytes {sum(s for s, _ in allsums.values())}/{sum(files.values())}")
