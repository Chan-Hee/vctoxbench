"""Read just the published scLong gene table through a public OneDrive share.
Run in a clean Playwright context. No local browser profile or login is used.
The named checkpoint is a PyTorch ZIP with other tensors and optimizer state
in some releases. This reader verifies the ZIP CRCs on the two requested members.
It never executes objects in the manifest. Alternatively pass a local ZIP via --local.
"""

from pathlib import Path
import io, sys, argparse, zipfile, pickle, collections, struct, hashlib, time, os, re, json

D = Path(__file__).resolve().parents[1] / "raw/sclong"
model_archive = "gocont_4096_48m_pretrain_1b_mix_2024-02-05_16-23-37.pth"
share = "https://mbzuaiac-my.sharepoint.com/:f:/g/personal/ding_bai_mbzuai_ac_ae/EpvKzQW4hI5Bnb88-iM7vE0B_e2_U5r_ZGXb_FILCLTw3Q?e=TAmKk5"


class PublicFile(io.RawIOBase):
    def __init__(self, page, url):
        self.api = page.request
        self.url = url
        self.i = 0
        self.n = 12144109433
        self.total = 0
        self.cache_start = None
        self.cache = b""

    def tell(self):
        return self.i

    def seek(self, offset, whence=0):
        j = (0, self.i, self.n)[whence] + offset
        assert 0 <= j <= self.n
        self.i = j
        return j

    def seekable(self):
        return True

    def block(self, a, b):
        for i in range(4):
            try:
                r = self.api.get(
                    self.url,
                    headers={"Range": f"bytes={a}-{b - 1}", "Accept-Encoding": "identity"},
                    timeout=95000,
                )
                try:
                    status = r.status
                    if status != 206:
                        raise ValueError("Response status", status)
                    assert r.headers["content-range"] == f"bytes {a}-{b - 1}/{self.n}"
                    z = r.body()
                    assert len(z) == b - a
                    self.total += len(z)
                    return z
                finally:
                    r.dispose()
            except Exception as e:
                print("Retrying shared file range", a, b, type(e).__name__, flush=True)
                if i == 3:
                    raise IOError("Release not available or release size changed") from None
                time.sleep(5 * (i + 1))

    def read(self, n=-1):
        last = self.n if n < 0 else min(self.n, self.i + n)
        assert last - self.i <= 400 * (2**20), (last, self.i)
        if self.i >= last:
            return b""
        result = []
        while self.i < last:
            if self.cache_start is None or not (
                self.cache_start <= self.i < self.cache_start + len(self.cache)
            ):
                self.cache_start = self.i
                self.cache = self.block(
                    self.i, min(self.n, self.i + min(8 * 2**20, max(last - self.i, 65536)))
                )
            n = min(last - self.i, self.cache_start + len(self.cache) - self.i)
            result.append(self.cache[self.i - self.cache_start : self.i - self.cache_start + n])
            self.i += n
        return b"".join(result)


class Ghost:
    def __init__(self, *fields):
        self.fields = fields

    def __setstate__(self, state):
        self.state = state


class Metadata(pickle.Unpickler):
    def persistent_load(self, identifier):
        assert identifier[0] == "storage"
        return tuple(identifier)

    def find_class(self, mod, key):
        if (mod, key) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if mod == "torch" and key.endswith("Storage"):
            return str(key)
        # All remaining constructors are inert records. No checkpoint code is imported.
        return Ghost


def write_data(f):
    D.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(f, "r") as z:
        names = z.namelist()
        print("ZIP member count", len(names), flush=True)
        (head,) = [q for q in names if q.endswith("/data.pkl")]
        assert z.getinfo(head).file_size < 2**27
        raw = z.read(head)
        obj = Metadata(io.BytesIO(raw)).load()
        key = "pos_emb.emb.weight"
        model = obj["model_state_dict"]
        if not key in model:
            raise KeyError([k for k in model if "pos_emb" in k])
        params = model[key].fields
        storage, offset, shape, strides = params[:4]
        print("Static table", storage, offset, shape, strides, flush=True)
        assert offset == 0 and shape[0] == 27875 and len(shape) == 2 and strides == (shape[1], 1)
        assert storage[1] == "DoubleStorage" and storage[-1] == shape[0] * shape[1]
        path = head.removesuffix("data.pkl") + "data/" + str(storage[2])
        assert z.getinfo(path).file_size == storage[-1] * 8
        values = z.read(path)
        assert len(values) == shape[0] * shape[1] * 8
        (D / "static_1b.f64").write_bytes(values)
        item = dict(
            source=model_archive,
            table=key,
            rows=shape[0],
            dim=shape[1],
            dtype="<f8",
            storage=path,
            crc32=z.getinfo(path).CRC,
            sha256=hashlib.sha256(values).hexdigest(),
            pickle_sha256=hashlib.sha256(raw).hexdigest(),
        )
        (D / "static_1b.json").write_text(json.dumps(item, indent=2) + "\n")
        print(item, flush=True)


def public(name):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as q:
        path = os.getenv("VC_PUBLIC_BROWSER")
        b = q.chromium.launch(
            headless=True, executable_path=path, downloads_path=str(D / "incoming")
        )
        page = b.new_page(accept_downloads=True, locale="en-US")
        page.goto(share, wait_until="domcontentloaded", timeout=60000)
        anchor = page.get_by_text(name, exact=True).first
        anchor.wait_for(timeout=28000)
        anchor.click(button="right")
        down = (
            page.locator("[role=menuitem]")
            .filter(has_text=re.compile(r"Download|تنزيل", re.I))
            .first
        )
        with page.expect_download(timeout=125000) as job:
            down.click(timeout=10000)
        dl = job.value
        assert name == dl.suggested_filename
        if name == model_archive:
            url = dl.url
            dl.cancel()
            f = PublicFile(page, url)
            write_data(f)
            print("ZIP bytes read", f.total, flush=True)
        else:
            dl.save_as(D / name)
        b.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    cli = parser.parse_args()
    D.mkdir(exist_ok=True, parents=True)
    if cli.local:
        write_data(cli.local)
    else:
        if not (D / "selected_genes_27k.txt").exists():
            public("selected_genes_27k.txt")
        public(model_archive)
