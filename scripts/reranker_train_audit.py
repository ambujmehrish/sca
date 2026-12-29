#!/usr/bin/env python3
"""What the reranker would be trained on: a CPU, read-only audit of the training annotations
and of the look-alikes mined on 5 Dec. No model is run and no test data is read.

    python3 scripts/reranker_train_audit.py --train <annotations150k.json> \
        --neighbours <neighbours.pt> --bench-root datasets/annotations \
        -> experiments/results/harvest/reranker_train_audit.txt

It answers three questions before any reranker training is designed:

  1 captions    which text fields a training clip carries and how long each is, next to the
                length of the queries in the benchmarks' TRAIN/dev files (not their test files).
                A reranker trained on long generated captions and asked short human queries is
                trained on an easier task than the one it is scored on.
  2 sources     how many clips come from the same source video (the id up to its last dot).
  3 negatives   of each clip's 50 mined look-alikes, how many are other segments of the SAME
                source video, and how much their captions overlap with the clip's own caption.
                The 5 Dec reranker training labelled every look-alike a negative.
"""
import argparse
import collections
import json
import os
import random
import re
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ID_KEYS = ('clip_id', 'video_id', 'image_id', 'image', 'id')       # the loader's order
CAP_KEYS = ('desc', 'caption', 'vast_cap')                         # the loader's order
BENCH_TRAIN = {'msrvtt': 'descs_ret_train.json', 'didemo': 'descs_ret_train.json',
               'activitynet': 'descs_ret_train.json', 'vatex': 'descs_ret_train.json',
               'audiocaps': 'descs_ret_trainval.json'}
WORD = re.compile(r"[a-z0-9']+")


def clip_id(anno):
    key = next((k for k in ID_KEYS if k in anno), None)
    if key is None:
        raise KeyError('annotation without a clip id (%s): %r' % ('/'.join(ID_KEYS), sorted(anno)))
    return str(anno[key])


def source_of(cid):
    """The source video of a clip id 'DYY8KovKO3M.52' -> 'DYY8KovKO3M'; an id without a dot is
    its own source."""
    return cid.rsplit('.', 1)[0] if '.' in cid else cid


def train_caption(anno):
    """The caption the loader trains on, as one string (it samples one if there are several;
    the first stands for them here)."""
    key = next((k for k in CAP_KEYS if k in anno), None)
    if key is None:
        raise KeyError('annotation without a caption (%s): %r' % ('/'.join(CAP_KEYS), sorted(anno)))
    c = anno[key]
    return (c[0] if c else '') if isinstance(c, list) else str(c)


def words(text):
    return WORD.findall(str(text).lower())


def quantiles(values, qs=(10, 50, 90)):
    v = sorted(values)
    if not v:
        return [float('nan')] * len(qs)
    return [v[min(len(v) - 1, int(round(q / 100.0 * (len(v) - 1))))] for q in qs]


def text_fields(annos):
    """{field: [word count per text]} over every string, or list of strings, an entry holds."""
    out = collections.defaultdict(list)
    for a in annos:
        for k, v in a.items():
            if k in ID_KEYS:
                continue
            texts = v if isinstance(v, list) else [v]
            for t in texts:
                if isinstance(t, str):
                    out[k].append(len(words(t)))
    return out


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / float(len(a | b)) if (a or b) else 0.0


def neighbour_stats(ids, nb, caption_of, seed=0, sample=20000):
    """Same-source share of the mined look-alikes and caption overlap with the clip's own
    caption, for same-source look-alikes, other look-alikes and random pairs of clips."""
    src = [source_of(i) for i in ids]
    n, k = len(nb), len(nb[0])
    same_at = [0] * k
    any_same, total_same = 0, 0
    for i in range(n):
        hit = [src[j] == src[i] for j in nb[i]]
        for r, h in enumerate(hit):
            same_at[r] += h
        any_same += any(hit)
        total_same += sum(hit)
    rng = random.Random(seed)
    rows = rng.sample(range(n), min(sample, n))
    toks = {}

    def tok(i):
        if i not in toks:
            toks[i] = words(caption_of[ids[i]])
        return toks[i]

    over = {'same source': [], 'other source': [], 'random pair': []}
    for i in rows:
        for j in nb[i]:
            over['same source' if src[j] == src[i] else 'other source'].append(jaccard(tok(i), tok(j)))
        j = rng.randrange(n - 1)
        over['random pair'].append(jaccard(tok(i), tok(j if j < i else j + 1)))
    return {'n': n, 'k': k, 'same_at': [s / float(n) for s in same_at], 'any_same': any_same / float(n),
            'mean_same': total_same / float(n), 'overlap': over, 'sampled': len(rows)}


def report(train, neighbours, bench_root):
    L = []
    annos = json.load(open(train))
    ids = [clip_id(a) for a in annos]
    L.append('== 1 captions: %s' % train)
    L.append('entries %d, unique clip ids %d, fields of the first entry: %s'
             % (len(annos), len(set(ids)), {k: type(v).__name__ + ('[%d]' % len(v) if isinstance(v, list) else '')
                                            for k, v in annos[0].items()}))
    L.append('the loader trains on the field: %s' % next(k for k in CAP_KEYS if k in annos[0]))
    L.append('%-28s %9s %7s %7s %7s %12s' % ('text field', 'texts', 'p10', 'median', 'p90', 'over 30 words'))
    for k, v in sorted(text_fields(annos).items()):
        q = quantiles(v)
        L.append('%-28s %9d %7d %7d %7d %11.1f%%' % ('train: ' + k, len(v), q[0], q[1], q[2],
                                                    100.0 * sum(x > 30 for x in v) / len(v)))
    for b, name in BENCH_TRAIN.items():
        p = os.path.join(bench_root, b, name)
        if not os.path.isfile(p):
            L.append('%-28s not found: %s' % (b + ' train queries', p))
            continue
        v = []
        for a in json.load(open(p)):
            c = a.get('desc', a.get('caption'))
            for t in (c if isinstance(c, list) else [c]):
                if isinstance(t, str):
                    v.append(len(words(t)))
        q = quantiles(v)
        L.append('%-28s %9d %7d %7d %7d %11.1f%%' % (b + ' train queries', len(v), q[0], q[1], q[2],
                                                    100.0 * sum(x > 30 for x in v) / max(len(v), 1)))
    L.append('(the model truncates captions at max_caption_len tokens: 40 in training; about 30 words)')

    L.append('')
    L.append('== 2 sources')
    per = collections.Counter(source_of(i) for i in ids)
    sizes = sorted(per.values())
    q = quantiles(sizes)
    L.append('%d clips from %d source videos; clips per source: p10 %d, median %d, p90 %d, max %d; '
             '%.1f%% of the clips share their source with another clip'
             % (len(ids), len(per), q[0], q[1], q[2], sizes[-1],
                100.0 * sum(s for s in sizes if s > 1) / len(ids)))

    L.append('')
    L.append('== 3 mined look-alikes: %s' % neighbours)
    if not os.path.isfile(neighbours):
        L.append('NOT FOUND: nothing can be said about the mined negatives.')
        return L, 1
    import torch
    d = torch.load(neighbours, map_location='cpu')
    nids, nb = [str(i) for i in d['ids']], d['neighbours'].tolist()
    caption_of = {clip_id(a): train_caption(a) for a in annos}
    unknown = [i for i in nids if i not in caption_of]
    if unknown:
        L.append('MISMATCH: %d mined clips are not in the annotation file (e.g. %s).' % (len(unknown), unknown[:3]))
        return L, 1
    s = neighbour_stats(nids, nb, caption_of)
    L.append('%d clips with %d look-alikes each (stage-1 ranking of the reported model, %s frames)'
             % (s['n'], s['k'], d.get('frames', '?')))
    L.append('look-alike from the SAME source video: nearest %.1f%%, 5th %.1f%%, 10th %.1f%%, 50th %.1f%%'
             % tuple(100.0 * s['same_at'][min(r, s['k'] - 1)] for r in (0, 4, 9, 49)))
    L.append('clips with at least one same-source look-alike: %.1f%%; same-source look-alikes per clip: %.1f of %d'
             % (100.0 * s['any_same'], s['mean_same'], s['k']))
    L.append('word overlap (Jaccard) between a clip\'s caption and the caption of ... (%d clips sampled)' % s['sampled'])
    for name, v in s['overlap'].items():
        q = quantiles(v) if v else (0, 0, 0)
        L.append('  %-13s pairs %8d   p10 %.2f  median %.2f  p90 %.2f   overlap above 0.5: %5.1f%%'
                 % (name, len(v), q[0], q[1], q[2], 100.0 * sum(x > 0.5 for x in v) / max(len(v), 1)))
    L.append('')
    L.append('== three clips, their caption and their nearest look-alike (to read the task by eye)')
    for i in random.Random(1).sample(range(s['n']), 3):
        j = nb[i][0]
        L.append('%s: %s' % (nids[i], caption_of[nids[i]][:300]))
        L.append('   nearest %s: %s' % (nids[j], caption_of[nids[j]][:300]))
    return L, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--neighbours', required=True)
    ap.add_argument('--bench-root', default=os.path.join(REPO, 'datasets/annotations'))
    ap.add_argument('--out', default=os.path.join(REPO, 'experiments/results/harvest/reranker_train_audit.txt'))
    args = ap.parse_args()
    lines, rc = report(args.train, args.neighbours, args.bench_root)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return rc


if __name__ == '__main__':
    sys.exit(main())
