"""Supplementary whole-document scheduling screen. Pass the pinned tokenizer.json."""
import hashlib
import json
import os
import platform
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import tokenizers
from tokenizers import Tokenizer

WORKERS = 4
WINDOW = 256
SEED = 1807
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def initialize(path):
    global tokenizer
    tokenizer = Tokenizer.from_file(path)


def encode(rows):
    start = perf_counter()
    outputs = []
    for index, text in rows:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        outputs.append((index, (encoded.ids, encoded.attention_mask, encoded.offsets)))
    return outputs, perf_counter() - start


def partitions(rows, balanced):
    if not balanced:
        return [rows[i:i + WINDOW // WORKERS] for i in range(0, len(rows), WINDOW // WORKERS)]
    bundles = [[] for _ in range(WORKERS)]
    loads = [0] * WORKERS
    costs = [(len(text.encode()), index, text) for index, text in rows]
    for size, index, text in sorted(costs, key=lambda item: -item[0]):
        worker = min(range(WORKERS), key=loads.__getitem__)
        bundles[worker].append((index, text))
        loads[worker] += max(1, size)
    return bundles


def run(pool, rows, balanced):
    output = [None] * len(rows)
    durations = []
    start = perf_counter()
    for offset in range(0, len(rows), WINDOW):
        window = list(enumerate(rows[offset:offset + WINDOW], offset))
        for batch, duration in pool.map(encode, partitions(window, balanced)):
            durations.append(duration)
            for index, fields in batch:
                if output[index] is not None:
                    raise AssertionError(index)
                output[index] = fields
    return output, {'elapsed_s': perf_counter() - start, 'bundle_s': durations}


def main(path):
    initialize(path)
    tiny = ['', ' \t\n', 'e\u0301', '你好', 'नमस्ते', '<|endoftext|>', 'hello', '🙂'] * 512
    mixed = [text * (1 if i % WINDOW < 224 else 96) for i, text in enumerate(tiny)]
    shuffled = mixed.copy()
    random.Random(SEED).shuffle(shuffled)
    print(json.dumps({'tokenizers': tokenizers.__version__, 'python': sys.version, 'host': platform.platform(),
                      'cpus': sorted(os.sched_getaffinity(0)), 'tokenizer_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}))
    with ProcessPoolExecutor(WORKERS, initializer=initialize, initargs=(path,)) as pool:
        list(pool.map(encode, [[(0, 'warm up')]] * WORKERS))
        for name, rows in [('tiny', tiny), ('shuffled', shuffled), ('clustered', mixed)]:
            expected = [fields for _, fields in encode(enumerate(rows))[0]]
            for arm in 'ABBA':
                observed, stats = run(pool, rows, arm == 'B')
                if observed != expected:
                    raise AssertionError((name, arm))
                print(json.dumps({'distribution': name, 'arm': arm, 'rows': len(rows), 'exact': True, **stats}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
