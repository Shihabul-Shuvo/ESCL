import os
import json
import random
import hashlib
import datetime
from pathlib import Path

import numpy as np
import torch


def log(msg):
    stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'[{stamp}] {msg}', flush=True)


def set_seed(seed):
    seed = int(seed) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_hash(*parts):
    key = '|'.join(str(p) for p in parts)
    return int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:15], 16)


def resolve_device(name):
    if name.startswith('cuda') and not torch.cuda.is_available():
        log('CUDA is not available, using CPU')
        return torch.device('cpu')
    return torch.device(name)


def resolve_dtype(name):
    return {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[name]


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_floats(obj):
    if isinstance(obj, dict):
        return {str(k): clean_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_floats(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    return obj


def save_json(obj, path):
    ensure_dir(Path(path).parent)
    with open(path, 'w') as f:
        json.dump(clean_floats(obj), f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def append_jsonl(record, path):
    ensure_dir(Path(path).parent)
    with open(path, 'a') as f:
        f.write(json.dumps(clean_floats(record)) + '\n')


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
