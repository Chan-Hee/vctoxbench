"""Check the code checkout and reconstruct a verified, local study workspace."""
import argparse
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def manifest(data):
    """Read sha256sum text with unique, relative names."""
    entries = {}
    for raw in data.splitlines():
        digest, sep, name = raw.partition('  ')
        path = PurePosixPath(name)
        if (not sep or not re.fullmatch('[a-f0-9]{64}', digest)
                or not name or path.is_absolute() or '..' in path.parts
                or str(path) != name or '\\' in name or name in entries):
            raise ValueError(f'Invalid manifest entry: {name}')
        entries[name] = digest
    if not entries:
        raise ValueError('Empty manifest')
    return entries


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def verify_source(repo):
    expected = manifest((repo / 'MANIFEST.sha256').read_text())
    for path, expected_hash in expected.items():
        file = repo / path
        if (not path.startswith('study/') or not file.is_file() or file.is_symlink()
                or digest(file) != expected_hash):
            raise ValueError(f'Missing or modified source: {path}')
        if file.suffix == '.py':
            compile(file.read_bytes(), path, 'exec')
    return {k.removeprefix('study/'): v for k, v in expected.items()}


def prepare(repo, archive, destination):
    """Bind this version of the code to its own Online Resource 4, without overwriting runs."""
    source = verify_source(repo)
    resource = manifest((repo / 'RESOURCE.sha256').read_text())
    manifest_key = 'Toxicology/SHA256SUMS'
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {destination}. Reuse it or choose a fresh WORK.')
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or manifest_key not in names:
            raise ValueError('Expected one unmodified Online Resource 4 archive')
        raw = z.read(manifest_key)
        if hashlib.sha256(raw).hexdigest() != resource[manifest_key]:
            raise ValueError('Archive version mismatch. Use the supplement paired with this checkout.')
        inventory = manifest(raw.decode('utf-8'))
        if set(names) != {manifest_key} | {'Toxicology/' + name for name in inventory}:
            raise ValueError('Unexpected or missing file in archive')
        if any(inventory.get(p) != value for p, value in source.items()):
            raise ValueError('Git sources do not match the supplement')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            work = Path(tmp) / 'Toxicology'
            work.mkdir()
            for path, expected_hash in inventory.items():
                key = 'Toxicology/' + path
                out = work / path
                out.parent.mkdir(parents=True, exist_ok=True)
                if path in source:
                    if hashlib.sha256(z.read(key)).hexdigest() != expected_hash:
                        raise ValueError(f'Modified archive source: {path}')
                    shutil.copyfile(repo / 'study' / path, out)
                else:
                    with z.open(key) as src, out.open('xb') as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                if digest(out) != expected_hash:
                    raise ValueError(f'Modified input: {path}')
                if path.endswith('.sh'):
                    out.chmod(0o750)
            (work / 'SHA256SUMS').write_bytes(raw)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            work.rename(destination)
    return len(source), len(inventory)


def verify_workspace(repo, work):
    """Reject a valid but older study directory when switching Git revisions."""
    source = verify_source(repo)
    key = 'Toxicology/SHA256SUMS'
    resource = manifest((repo / 'RESOURCE.sha256').read_text())
    registry = work / 'SHA256SUMS'
    if not registry.is_file() or digest(registry) != resource[key]:
        raise ValueError('Workspace version mismatch. Prepare this edition in a new WORK directory.')
    rows = manifest(registry.read_text())
    if any(rows.get(p) != value for p, value in source.items()):
        raise ValueError('Versioned sources and workspace are inconsistent.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument('--verify', type=Path, help='Check the local study version')
    command.add_argument('--archive', type=Path, help='Local ESM_4.zip for this edition')
    parser.add_argument('--out', type=Path, default=ROOT / '.work/Toxicology')
    args = parser.parse_args()
    if args.verify:
        verify_workspace(ROOT, args.verify)
        print('Workspace matches the checkout.')
    elif args.archive is None:
        source = verify_source(ROOT)
        print(f'Checked {len(source)} versioned study files.')
    else:
        sources, count = prepare(ROOT, args.archive, args.out)
        print(f'Prepared {count:,} checked files, including {sources} from Git, at {args.out}.')


if __name__ == '__main__':
    main()
