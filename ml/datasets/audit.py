"""Validate local AFHQ images and identify exact cross-split duplicates."""
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from ml.gan.contract import CLASSES, ROOT


def main():
    root = ROOT / 'data/raw/afhq'
    counts, bad, seen, leakage = {}, [], {}, []
    start = time.monotonic()
    for split in ('train', 'val'):
        counts[split] = {}
        for name in CLASSES:
            files = sorted(p for p in (root / split / name).glob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
            if not files:
                raise ValueError(f'Missing {split}/{name}')
            counts[split][name] = len(files)
            for path in files:
                try:
                    with Image.open(path) as image:
                        image.convert('RGB').load()
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest in seen and seen[digest][0] != split:
                        leakage.append([str(seen[digest][1]), str(path)])
                    else:
                        seen[digest] = (split, path)
                except (OSError, ValueError) as exc:
                    bad.append([str(path), str(exc)])
    report = {'counts': counts, 'corrupt': bad, 'exact_cross_split_duplicates': leakage, 'seconds': time.monotonic() - start}
    output = ROOT / 'artifacts/metrics/afhq-audit.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if bad or leakage:
        raise SystemExit('Dataset audit found issues requiring review')


if __name__ == '__main__':
    main()
