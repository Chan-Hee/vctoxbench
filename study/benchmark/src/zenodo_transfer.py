"""Download a public Zenodo release in single, resumable requests, checking whole-file MD5 from the repository."""

import requests, hashlib, os, time, sys
from pathlib import Path

r = Path(os.environ["W"]) / "raw"
entries = {
    "xpert": (17182939, "all_drugs_unimol_arr.npy", 4505444512, "40b90e90b95bd2646e23edabec4a53e6"),
    "multidcp": (5172809, "data.tar.gz", 11165071812, "4ec703d444f73a9d5138069241aa2a9f"),
}


def obtain(k):
    num, name, size, expected = entries[k]
    dest = r / k / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    p = Path(str(dest) + ".partial") if not dest.exists() else dest
    url = f"https://zenodo.org/api/records/{num}/files/{name}/content"
    start = time.time()
    with requests.Session() as sess:
        misses = 0
        while not dest.exists():
            a = p.stat().st_size if p.exists() else 0
            assert 0 <= a <= size
            if a == size:
                break
            b = min(a + 128 * 1024**2, size) - 1
            try:
                headers = {"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"}
                with sess.get(url, headers=headers, stream=True, timeout=(30, 100)) as rr:
                    rr.raise_for_status()
                    if (
                        rr.status_code != 206
                        or rr.headers.get("Content-Range") != f"bytes {a}-{b}/{size}"
                    ):
                        raise ValueError((rr.status_code, rr.headers.get("Content-Range")))
                    assert int(rr.headers["Content-Length"]) == b - a + 1
                    with p.open("ab") as f:
                        assert f.tell() == a
                        for chunk in rr.iter_content(262144):
                            f.write(chunk)
                assert p.stat().st_size == b + 1
                print(
                    k, "bytes", b + 1, "/", size, "elapsed", round(time.time() - start), flush=True
                )
                misses = 0
            except (requests.RequestException, ValueError) as exc:
                misses += 1
                print(k, a, b, misses, type(exc).__name__, str(exc)[:180], flush=True)
                if misses >= 8:
                    raise
                # Respect retry intervals reported by the host for refused or rate-limited requests.
                retry = 90
                resp = getattr(exc, "response", None)
                if resp is not None:
                    if resp.status_code not in [429, 500, 502, 503, 504]:
                        raise
                    retry = max(retry, int(resp.headers.get("Retry-After", "60")))
                time.sleep(min(600, retry * misses))
    assert p.stat().st_size == size
    h = hashlib.md5()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**22), b""):
            h.update(block)
    assert h.hexdigest() == expected, (k, h.hexdigest())
    print(k, "MD5 verified", h.hexdigest(), flush=True)
    if not dest.exists():
        p.replace(dest)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        obtain(key)
