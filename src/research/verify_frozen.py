"""Verify the frozen synthetic benchmark file hashes without editing artifacts."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'docs/synthetic_benchmark_sha256.json'

def verify():
    expected=json.loads(MANIFEST.read_text(encoding='utf-8'))
    errors=[]
    for name,digest in expected.items():
        p=ROOT/name
        if not p.is_file(): errors.append(f'Missing: {name}')
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=digest: errors.append(f'Changed: {name}')
    return errors

if __name__=='__main__':
    errors=verify()
    if errors: raise SystemExit('\n'.join(errors))
    print('Frozen benchmark files match the recorded SHA-256 manifest.')
