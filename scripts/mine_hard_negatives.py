#!/usr/bin/env python3
"""Rank the training corpus with the stage-1 model: each clip's top-k look-alikes.

Launched like run.py, with the phase-2 config (same model, checkpoint and training data entry):

    MINE_OUT=<file.pt> [MINE_K=50] [MINE_LIMIT=0] python3 -m torch.distributed.launch ... \
        scripts/mine_hard_negatives.py --config config/sca/reranker/P2_mined_rerank.json --output_dir <dir>

For every training clip, its caption is scored against every clip of the corpus with the score
stage 1 uses at inference (model.stage1_scores: the pairwise query-weighted centroid), once
over video+audio and once over video+audio+subtitle -- the two modality sets the evaluation
reranks with -- and the two rankings are interleaved into one list of k neighbours.
utils/hard_batches.py turns the lists into training batches.

No test data is read. A clip the loader cannot read is replaced by it with a random other clip
(training mode); such clips are detected (the returned id differs from the requested one),
left out, and listed under 'excluded'.
"""
import os
import sys
import time

os.environ['WANDB_MODE'] = 'disabled'
os.environ['WANDB_SILENT'] = 'true'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch                                      # noqa: E402
import torch.distributed as dist                  # noqa: E402
from easydict import EasyDict as edict            # noqa: E402
from torch.utils.data import DataLoader           # noqa: E402

from utils.args import get_args, logging_cfgs     # noqa: E402
from utils.initialize import initialize           # noqa: E402
from utils.build_model import build_model         # noqa: E402
from utils.hard_batches import dataset_ids, merge_ranked   # noqa: E402
from utils.fast_exists import listed_dirs, media_dirs      # noqa: E402
from utils.logger import LOGGER                   # noqa: E402

VIEWS = ('va', 'vas')        # the modality sets evaluation reranks with


@torch.no_grad()
def encode(model, dataset, indices, d_cfg, fp16):
    """Stage-1 embeddings of dataset[indices] on this rank -> (ids, feat_t, z, present, mods, bad)."""
    from data.loader import PrefetchLoader
    world = dist.get_world_size()
    bs = max(1, int(d_cfg['batch_size']) // world)
    batches = [indices[i:i + bs] for i in range(0, len(indices), bs)]
    n_workers = int(d_cfg['n_workers'])
    loader = PrefetchLoader(DataLoader(
        dataset, batch_sampler=batches, num_workers=n_workers, pin_memory=True,
        collate_fn=dataset.collate_fn, worker_init_fn=dataset.worker_init_fn,
        multiprocessing_context=(os.environ.get('GRAM_MP_CTX') or None) if n_workers else None))
    want = dataset_ids(dataset)
    ids, T, Z, P, bad, mods = [], [], [], [], [], None
    t_first = None                    # wall time after the first batch (worker start-up excluded)
    for b, batch in enumerate(loader):
        batch = edict(batch)
        if isinstance(batch.raw_captions[0], list):
            raise RuntimeError('the training entry returned several captions per clip; mining '
                               'expects the one caption a training step sees.')
        with torch.cuda.amp.autocast(enabled=fp16):
            feat_t, z, present, m = model.stage1_slots(batch)
        if mods is None:
            mods = m
        elif m != mods:
            raise RuntimeError('modalities changed between batches: %s then %s' % (mods, m))
        for j, (got, idx) in enumerate(zip(batch.ids, batches[b])):
            if str(got) != want[idx]:
                bad.append(want[idx])           # unreadable: the loader substituted another clip
                continue
            ids.append(want[idx])
            T.append(feat_t[j].float().cpu())
            Z.append(z[j].float().cpu())
            P.append(present[j].float().cpu())
        if b % 50 == 0 and dist.get_rank() == 0:
            LOGGER.info('[MINE] encoded batch %d / %d' % (b, len(batches)))
        if t_first is None:
            t_first = time.time()
    if dist.get_rank() == 0 and len(batches) > 1 and t_first is not None:
        per_batch = (time.time() - t_first) / (len(batches) - 1)
        LOGGER.info('[MINE] rate: %.2f s per batch of %d clips on each of %d ranks = %.1f clips/s in all'
                    % (per_batch, bs, world, bs * world / per_batch))
    return ids, torch.stack(T), torch.stack(Z), torch.stack(P), mods, bad


def parse_shard(text):
    """'i/n' -> (i, n): this job encodes the clips at positions i, i+n, i+2n, ... of the corpus."""
    try:
        i, n = (int(x) for x in text.split('/'))
    except ValueError:
        raise SystemExit("FATAL: MINE_SHARD=%r: expected i/n, e.g. 0/4" % text)
    if not 0 <= i < n:
        raise SystemExit('FATAL: MINE_SHARD=%r: need 0 <= i < n' % text)
    return i, n


def enc_path(out, shard, n_shards, rank):
    return '%s.enc.%dof%d.r%d' % (out, shard, n_shards, rank)


def done_path(out, shard, n_shards):
    return '%s.enc.%dof%d.done' % (out, shard, n_shards)


def load_encodings(out, n_shards):
    """Every shard's per-rank encodings, in a fixed order, after checking that they belong
    together: all shards present and complete, same corpus, checkpoint, frames and modalities."""
    import json
    parts, metas = [], []
    for sh in range(n_shards):
        d = done_path(out, sh, n_shards)
        if not os.path.isfile(d):
            raise RuntimeError('shard %d of %d has not finished (%s missing): every shard must be '
                               'encoded before the neighbours are ranked.' % (sh, n_shards, d))
        meta = json.load(open(d))
        metas.append(meta)
        for r in range(int(meta['world'])):
            parts.append(torch.load(enc_path(out, sh, n_shards, r), map_location='cpu'))
    for key in ('corpus', 'checkpoint', 'frames', 'mods', 'limit'):
        if len({json.dumps(m[key]) for m in metas}) != 1:
            raise RuntimeError('the shards disagree on %s: %s' % (key, [m[key] for m in metas]))
    got = sum(len(p['ids']) + len(p['bad']) for p in parts)
    if got != int(metas[0]['corpus']):
        raise RuntimeError('the shards hold %d clips, the corpus has %d' % (got, metas[0]['corpus']))
    return parts, metas[0]


def rank_neighbours(score, T, Z_all, P_all, mods, views, k, offset, chunk=256):
    """Top-k look-alikes of the queries T (rows offset.. of the corpus): one ranking per view,
    interleaved. score(t, Z, P) is the stage-1 score. -> (rows, nearest score, k-th score)."""
    rows, first, last = [], [], []
    for i in range(0, T.shape[0], chunk):
        t = T[i:i + chunk]
        ranked = []
        for v in views:
            cols = torch.tensor([mods.index(c) for c in v], device=Z_all.device)
            s = score(t, Z_all[:, cols], P_all[:, cols])
            s[torch.arange(t.shape[0]), offset + i + torch.arange(t.shape[0])] = float('-inf')
            top = s.topk(k, dim=1)
            ranked.append(top.indices.cpu())
            first.append(top.values[:, 0].cpu())
            last.append(top.values[:, -1].cpu())
        for j in range(t.shape[0]):
            rows.append(merge_ranked([r[j].tolist() for r in ranked], k))
    return rows, first, last


@torch.no_grad()
def main():
    import json
    args = get_args()
    initialize(args)
    logging_cfgs(args)
    out = os.environ.get('MINE_OUT', '')
    if not out:
        sys.exit('FATAL: set MINE_OUT to the neighbour file to write')
    k = int(os.environ.get('MINE_K', '50'))
    limit = int(os.environ.get('MINE_LIMIT', '0'))
    shard_env = os.environ.get('MINE_SHARD', '')       # "i/n": encode that part only, rank later
    merge_n = int(os.environ.get('MINE_MERGE', '0'))   # n: rank from the n encoded shards
    if shard_env and merge_n:
        sys.exit('FATAL: MINE_SHARD and MINE_MERGE are separate jobs')
    rank, world = dist.get_rank(), dist.get_world_size()

    model, _, _ = build_model(args)
    model.eval()
    m = model.module if hasattr(model, 'module') else model
    if not getattr(m, 'rerank_only', False):
        sys.exit('FATAL: mine with the phase-2 config (sca_rerank_only), so the model, the '
                 'checkpoint and the training entry are the ones phase 2 trains with')
    d_cfg = args.data_cfg.train[0]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    if merge_n:
        n_shards = merge_n
    else:
        from data import data_registry
        with listed_dirs(media_dirs(d_cfg), LOGGER):
            dataset = data_registry[d_cfg.type](d_cfg, args)
        n = len(dataset) if not limit else min(limit, len(dataset))
        shard, n_shards = parse_shard(shard_env) if shard_env else (0, 1)
        ids, T, Z, P, mods, bad = encode(m, dataset, list(range(n))[shard::n_shards][rank::world],
                                         d_cfg, bool(args.run_cfg.fp16))
        torch.save({'ids': ids, 'T': T, 'Z': Z, 'P': P, 'mods': mods, 'bad': bad},
                   enc_path(out, shard, n_shards, rank))
        dist.barrier()
        if rank == 0:
            mine = [torch.load(enc_path(out, shard, n_shards, r), map_location='cpu') for r in range(world)]
            meta = {'corpus': n, 'world': world, 'mods': mods, 'limit': limit,
                    'checkpoint': str(args.run_cfg.checkpoint), 'frames': int(d_cfg['vision_sample_num']),
                    'encoded': sum(len(x['ids']) for x in mine), 'unreadable': sum(len(x['bad']) for x in mine)}
            with open(done_path(out, shard, n_shards) + '.tmp', 'w') as f:
                json.dump(meta, f)
            os.replace(done_path(out, shard, n_shards) + '.tmp', done_path(out, shard, n_shards))
            LOGGER.info('[MINE] shard %d of %d: %d clips encoded, %d unreadable (corpus %d)'
                        % (shard, n_shards, meta['encoded'], meta['unreadable'], n))
        dist.barrier()
        if shard_env:                                   # an encode-only job ends here
            for h in LOGGER.handlers:
                h.flush()
            sys.stdout.flush()
            os._exit(0)

    parts, meta = load_encodings(out, n_shards)
    mods = meta['mods']
    if merge_n and (meta['checkpoint'] != str(args.run_cfg.checkpoint)
                    or int(meta['frames']) != int(d_cfg['vision_sample_num'])):
        raise RuntimeError('the shards were encoded with %s at %s frames; this job is configured for %s at %s'
                           % (meta['checkpoint'], meta['frames'], args.run_cfg.checkpoint,
                              d_cfg['vision_sample_num']))
    all_ids = [i for s in parts for i in s['ids']]
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError('a clip was encoded twice')
    T_all = torch.cat([s['T'] for s in parts])
    Z_all = torch.cat([s['Z'] for s in parts]).cuda()
    P_all = torch.cat([s['P'] for s in parts]).cuda()
    views = [v for v in VIEWS if all(c in mods for c in v)]
    if 'va' not in views:
        raise RuntimeError('the training entry carries no video+audio (modalities %s)' % mods)
    if k >= len(all_ids):
        raise RuntimeError('k=%d neighbours from a pool of %d clips' % (k, len(all_ids)))

    # each rank ranks a contiguous block of the queries
    lo, hi = len(all_ids) * rank // world, len(all_ids) * (rank + 1) // world
    rows, first, last = rank_neighbours(m.stage1_scores, T_all[lo:hi].cuda(), Z_all, P_all, mods, views, k, lo)
    torch.save({'neighbours': torch.tensor(rows, dtype=torch.long).reshape(-1, k),
                'first': torch.cat(first), 'last': torch.cat(last)}, '%s.nbr%d' % (out, rank))
    dist.barrier()

    if rank == 0:
        nparts = [torch.load('%s.nbr%d' % (out, r), map_location='cpu') for r in range(world)]
        nb = torch.cat([p['neighbours'] for p in nparts])
        excluded = sorted(i for s in parts for i in s['bad'])
        assert nb.shape == (len(all_ids), k), nb.shape
        torch.save({'ids': all_ids, 'neighbours': nb, 'excluded': excluded, 'k': k,
                    'views': views, 'mods': mods, 'limit': meta['limit'],
                    'checkpoint': meta['checkpoint'], 'frames': int(meta['frames']),
                    'shards': n_shards}, out + '.tmp')
        os.replace(out + '.tmp', out)
        for r in range(world):
            os.remove('%s.nbr%d' % (out, r))
        for sh in range(n_shards):
            for r in range(int(json.load(open(done_path(out, sh, n_shards)))['world'])):
                os.remove(enc_path(out, sh, n_shards, r))
            os.remove(done_path(out, sh, n_shards))
        f, l = torch.cat([p['first'] for p in nparts]), torch.cat([p['last'] for p in nparts])
        LOGGER.info('[MINE] %d clips ranked, %d unreadable and excluded %s; views %s; k=%d; '
                    'stage-1 score of the nearest neighbour %.3f, of the k-th %.3f (means)'
                    % (len(all_ids), len(excluded), excluded[:10], views, k, f.mean(), l.mean()))
        LOGGER.info('[MINE] wrote %s' % out)
    dist.barrier()
    for h in LOGGER.handlers:
        h.flush()
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
