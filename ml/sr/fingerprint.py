"""Record exact training bytes without changing the frozen SR split manifest."""
import hashlib
import json
from pathlib import Path
from ml.gan.contract import ROOT
from ml.sr.data import checksum


def main():
    path=ROOT/'data/processed/sr/manifest.json';manifest=json.loads(path.read_text(encoding='utf-8'))
    validation={row['sha256'] for row in manifest['validation']}
    for row in manifest['validation']:
        if checksum(ROOT/row['path'])!=row['sha256']:raise ValueError('Validation photograph changed')
    records=[]
    for row in manifest['train']:
        digest=checksum(ROOT/row['path'])
        if digest in validation:raise ValueError('Training/validation duplicate detected')
        records.append({'path':row['path'],'sha256':digest})
    out=ROOT/'data/processed/sr/training-hashes.json'
    if out.exists():raise FileExistsError('Training fingerprint already exists')
    out.write_text(json.dumps({'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'files':records},indent=2),encoding='utf-8')
    print('Recorded',len(records),'training file hashes; validation and overlap rechecked')


if __name__=='__main__':main()
