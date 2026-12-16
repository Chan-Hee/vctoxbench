import hashlib
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools.workspace import prepare, manifest, verify_source, verify_workspace, ROOT


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Integrity(unittest.TestCase):
    def setUp(self):
        local = tempfile.TemporaryDirectory()
        self.addCleanup(local.cleanup)
        self.base = Path(local.name)
        self.src = self.base / 'study'
        self.src.mkdir()
        self.payload = b'print(2 + 3)\n'
        (self.src / 'score.py').write_bytes(self.payload)
        (self.base / 'MANIFEST.sha256').write_text(f'{sha(self.payload)}  study/score.py\n')
        self.arc = self.base / 'example.zip'
        self.out = self.base / 'run'
        data = b'a\tb\n1\t3\n'
        self.inventory = (f'{sha(self.payload)}  score.py\n{sha(data)}  data.tsv\n').encode()
        (self.base / 'RESOURCE.sha256').write_text(sha(self.inventory) + '  Toxicology/SHA256SUMS\n')
        self.write_archive(data)

    def write_archive(self, data):
        with ZipFile(self.arc, 'w') as z:
            z.writestr('Toxicology/score.py', self.payload)
            z.writestr('Toxicology/data.tsv', data)
            z.writestr('Toxicology/SHA256SUMS', self.inventory)

    def test_checkout(self):
        self.assertTrue({'audit.py', 'estimates.py', 'replay.py'} <= set(verify_source(ROOT)))

    def test_reproduction_and_no_overwrite(self):
        self.assertEqual(prepare(self.base, self.arc, self.out), (1, 2))
        self.assertEqual((self.out / 'score.py').read_bytes(), self.payload)
        verify_workspace(self.base, self.out)
        (self.out / 'SHA256SUMS').write_text('previous version')
        with self.assertRaisesRegex(ValueError, 'version mismatch'):
            verify_workspace(self.base, self.out)
        with self.assertRaises(FileExistsError):
            prepare(self.base, self.arc, self.out)

    def test_changed_input_has_no_partial_output(self):
        self.write_archive(b'a\tb\n1\t4\n')
        with self.assertRaisesRegex(ValueError, 'Modified input'):
            prepare(self.base, self.arc, self.out)
        self.assertFalse(self.out.exists())

    def test_edited_source_rejected(self):
        (self.src / 'score.py').write_bytes(b'print(0)\n')
        with self.assertRaisesRegex(ValueError, 'modified source'):
            prepare(self.base, self.arc, self.out)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            manifest(self.inventory.decode() * 2)


if __name__ == '__main__':
    unittest.main()
