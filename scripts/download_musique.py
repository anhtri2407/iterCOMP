#!/usr/bin/env python3
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = 'https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl'
SHA256 = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
path = Path('data/musique_ans_v1.0_dev.jsonl')
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
    print(f'Already downloaded: {path}')
else:
    tmp = path.with_suffix('.download')
    print(f'Downloading {URL} ...')
    try:
        with urlopen(URL, timeout=120) as response, tmp.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Dataset checksum does not match expected SHA-256')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'Saved: {path}')
