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


@torch.no_grad()
def main():
    args = get_args()
    initialize(args)
    logging_cfgs(args)
    out = os.environ.get('MINE_OUT', '')
    if not out:
        sys.exit('FATAL: set MINE_OUT to the neighbour file to write')
    k = int(os.environ.get('MINE_K', '50'))
    limit = int(os.environ.get('MINE_LIMIT', '0'))
    rank, world = dist.get_rank(), dist.get_world_size()

    model, _, _ = build_model(args)
    model.eval()
    m = model.module if hasattr(model, 'module') else model
    if not getattr(m, 'rerank_only', False):
        sys.exit('FATAL: mine with the phase-2 config (sca_rerank_only), so the model, the '
                 'checkpoint and the training entry are the ones phase 2 trains with')

    from data import data_registry
    d_cfg = args.data_cfg.train[0]
    with listed_dirs(media_dirs(d_cfg), LOGGER):
        dataset = data_registry[d_cfg.type](d_cfg, args)
    n = len(dataset) if not limit else min(limit, len(dataset))
    ids, T, Z, P, mods, bad = encode(m, dataset, list(range(n))[rank::world], d_cfg,
                                     bool(args.run_cfg.fp16))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({'ids': ids, 'T': T, 'Z': Z, 'P': P, 'mods': mods, 'bad': bad}, '%s.enc%d' % (out, rank))
    dist.barrier()

    shards = [torch.load('%s.enc%d' % (out, r), map_location='cpu') for r in range(world)]
    all_ids = [i for s in shards for i in s['ids']]
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError('a clip was encoded twice')
    Z_all = torch.cat([s['Z'] for s in shards]).cuda()
    P_all = torch.cat([s['P'] for s in shards]).cuda()
    offset = sum(len(s['ids']) for s in shards[:rank])
    views = [v for v in VIEWS if all(c in mods for c in v)]
    if 'va' not in views:
        raise RuntimeError('the training entry carries no video+audio (modalities %s)' % mods)
    if k >= len(all_ids):
        raise RuntimeError('k=%d neighbours from a pool of %d clips' % (k, len(all_ids)))

    rows, first, last = [], [], []
    T_r = T.cuda()
    for i in range(0, T_r.shape[0], 256):
        t = T_r[i:i + 256]
        ranked = []
        for v in views:
            cols = torch.tensor([mods.index(c) for c in v], device=Z_all.device)
            s = m.stage1_scores(t, Z_all[:, cols], P_all[:, cols])
            s[torch.arange(t.shape[0]), offset + i + torch.arange(t.shape[0])] = float('-inf')
            top = s.topk(k, dim=1)
            ranked.append(top.indices.cpu())
            first.append(top.values[:, 0].cpu())
            last.append(top.values[:, -1].cpu())
        for j in range(t.shape[0]):
            rows.append(merge_ranked([r[j].tolist() for r in ranked], k))
    torch.save({'neighbours': torch.tensor(rows, dtype=torch.long),
                'first': torch.cat(first), 'last': torch.cat(last)}, '%s.nbr%d' % (out, rank))
    dist.barrier()

    if rank == 0:
        parts = [torch.load('%s.nbr%d' % (out, r), map_location='cpu') for r in range(world)]
        nb = torch.cat([p['neighbours'] for p in parts])
        excluded = sorted(i for s in shards for i in s['bad'])
        assert nb.shape == (len(all_ids), k), nb.shape
        torch.save({'ids': all_ids, 'neighbours': nb, 'excluded': excluded, 'k': k,
                    'views': views, 'mods': mods, 'limit': limit,
                    'checkpoint': str(args.run_cfg.checkpoint),
                    'frames': int(d_cfg['vision_sample_num'])}, out + '.tmp')
        os.replace(out + '.tmp', out)
        for r in range(world):
            os.remove('%s.enc%d' % (out, r))
            os.remove('%s.nbr%d' % (out, r))
        f, l = torch.cat([p['first'] for p in parts]), torch.cat([p['last'] for p in parts])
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
