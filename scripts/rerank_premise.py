#!/usr/bin/env python3
"""Premise test for retraining the reranker: on TRAINING clips, how often does the current
reranker pick a clip's own text out of the clip and its 50 mined look-alikes, and does that
depend on which of the clip's texts is the query?

Launched like run.py, with the phase-2 config (the reported model, the training entry, 8 frames):

    PREMISE_NB=<neighbours.pt> PREMISE_OUT=<report.txt> [PREMISE_GROUPS=500] [PREMISE_SEED=0] \
        [PREMISE_HELDOUT=<per mille>] \
        python3 -m torch.distributed.launch ... scripts/rerank_premise.py \
        --config config/sca/reranker/P2_mined_rerank.json --output_dir <dir>

PREMISE_HELDOUT=<n> samples the clips only from the n per mille that list-wise reranker training
never uses as queries (model/rerank_list.py::is_heldout): run before and after that training, on
the same clips and the same texts, it says whether the reranker got better on unseen queries.
The vision and audio caption scored is the clip's FIRST one (the loader draws one of five at
random, which would differ between two runs).

For each sampled clip the 51 candidates (itself and its look-alikes, the list the 5 Dec training
used) are scored against three texts of that clip, exactly as an evaluation scores a query:

    caption          the field training uses (vast_cap: long, generated from video, audio and speech)
    vision caption   one of the clip's five short vision captions
    audio caption    one of the clip's five short audio captions

with the first stage (query-weighted centroid) and with the cross-encoder, over video+audio and
over video+audio+subtitle, the two modality sets the benchmarks rerank with. R@1 = the clip's own
text ranks the clip first among the 51.

What it decides. If the reranker is nearly always right with the training caption, training on
that caption gives it little to learn, and a retraining must use the shorter texts (or other
harder supervision). If it is often wrong, the 5 Dec recipe had room and failed for another
reason. No test data is read; nothing is trained.
"""
import os
import sys
import time

os.environ['WANDB_MODE'] = 'disabled'
os.environ['WANDB_SILENT'] = 'true'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

QUERIES = (('caption', 'feat_t', 'caption_tokens', 'raw_captions'),
           ('vision caption', 'feat_t_vision_caption', 'vision_caption_tokens', 'vision_captions'),
           ('audio caption', 'feat_t_audio_caption', 'audio_caption_tokens', 'audio_captions'))
VIEWS = ('va', 'vas')
CHUNK = 17                    # clips per forward pass: a group of 51 in three passes


def first_text(anno, key):
    """The clip's first text under `key` (a list of alternatives or one string), or None."""
    v = anno.get(key)
    if isinstance(v, list):
        v = v[0] if v else None
    return str(v) if v else None


def sample_groups(members, nbrs, n_groups, seed):
    """n_groups anchors drawn without replacement (sorted, so every rank agrees), each with its
    look-alikes: [[anchor, nb1, ..., nbk], ...] as dataset indices."""
    import random
    if n_groups > len(members):
        raise ValueError('%d groups asked from %d eligible clips' % (n_groups, len(members)))
    anchors = sorted(random.Random(seed).sample(sorted(members), n_groups))
    groups = [[a] + list(nbrs[a]) for a in anchors]
    for g in groups:
        if len(set(g)) != len(g):
            raise ValueError('clip %d is listed twice in its own group' % g[0])
        if len(g) != len(groups[0]):
            raise ValueError('groups of different sizes: %d and %d clips' % (len(g), len(groups[0])))
    return groups


def rank_of_first(scores):
    """1-based rank of entry 0 among the scores, counting ties against it (a reranker that gives
    every candidate the same score is not right)."""
    s0 = scores[0]
    return 1 + int((scores[1:] >= s0).sum().item())


def summarise(rows):
    """rows: [{(query, view): {'s1': rank, 'itm': rank, 'p_pos': float, 'p_neg': float}}] ->
    report lines, one per query x view."""
    lines = ['%-15s %-4s %7s | %14s %14s | %12s %12s %12s | %10s %12s'
             % ('query', 'set', 'groups', 'first stage R@1', 'reranker R@1', 'reranker R@5',
                'rr right,', 'rr wrong,', 'p(own clip)', 'p(best other)'),
             '%-15s %-4s %7s | %14s %14s | %12s %12s %12s | %10s %12s'
             % ('', '', '', '', '', '', 's1 wrong', 's1 right', 'mean', 'mean')]
    keys = sorted({k for r in rows for k in r}, key=lambda k: ([q[0] for q in QUERIES].index(k[0]), k[1]))
    for k in keys:
        v = [r[k] for r in rows if k in r]
        n = float(len(v))
        pct = lambda f: 100.0 * sum(1 for x in v if f(x)) / n            # noqa: E731
        lines.append('%-15s %-4s %7d | %14.1f %14.1f | %12.1f %12.1f %12.1f | %10.3f %12.3f'
                     % (k[0], k[1], len(v), pct(lambda x: x['s1'] == 1), pct(lambda x: x['itm'] == 1),
                        pct(lambda x: x['itm'] <= 5), pct(lambda x: x['itm'] == 1 and x['s1'] > 1),
                        pct(lambda x: x['itm'] > 1 and x['s1'] == 1),
                        sum(x['p_pos'] for x in v) / n, sum(x['p_neg'] for x in v) / n))
    return lines


def main():
    import torch
    import torch.distributed as dist
    from easydict import EasyDict as edict
    from torch.utils.data import DataLoader

    os.chdir(ROOT)
    from utils.args import get_args, logging_cfgs
    from utils.initialize import initialize
    from utils.build_model import build_model
    from utils.hard_batches import dataset_ids, load_neighbours
    from utils.fast_exists import listed_dirs, media_dirs
    from utils.logger import LOGGER

    args = get_args()
    initialize(args)
    logging_cfgs(args)
    nb_path, out = os.environ.get('PREMISE_NB', ''), os.environ.get('PREMISE_OUT', '')
    if not nb_path or not out:
        sys.exit('FATAL: set PREMISE_NB (the mined neighbour file) and PREMISE_OUT (the report)')
    n_groups = int(os.environ.get('PREMISE_GROUPS', '500'))
    seed = int(os.environ.get('PREMISE_SEED', '0'))
    rank, world = dist.get_rank(), dist.get_world_size()

    model, _, _ = build_model(args)
    model.eval()
    m = model.module if hasattr(model, 'module') else model
    if not getattr(m, 'rerank_only', False):
        sys.exit('FATAL: run with the phase-2 config (sca_rerank_only), so the model, the '
                 'checkpoint and the training entry are the ones the reranker training uses')
    d_cfg = args.data_cfg.train[0]
    from data import data_registry
    from data.loader import PrefetchLoader
    with listed_dirs(media_dirs(d_cfg), LOGGER):
        dataset = data_registry[d_cfg.type](d_cfg, args)
    want = dataset_ids(dataset)
    members, nbrs = load_neighbours(nb_path, dataset)
    heldout = os.environ.get('PREMISE_HELDOUT', '')
    if heldout:
        from model.rerank_list import is_heldout
        pool = [i for i in members if is_heldout(want[i], int(heldout))]
        LOGGER.info('[PREMISE] %d of %d mined clips are held out (%s per mille)' % (len(pool), len(members), heldout))
    else:
        pool = members
    groups = sample_groups(pool, nbrs, n_groups, seed)
    annos = dataset.annos
    mine = groups[rank::world]
    batches = [g[i:i + CHUNK] for g in mine for i in range(0, len(g), CHUNK)]
    per_group = len(range(0, len(mine[0]), CHUNK))
    n_workers = int(d_cfg['n_workers'])
    loader = PrefetchLoader(DataLoader(
        dataset, batch_sampler=batches, num_workers=n_workers, pin_memory=True,
        collate_fn=dataset.collate_fn, worker_init_fn=dataset.worker_init_fn,
        multiprocessing_context=(os.environ.get('GRAM_MP_CTX') or None) if n_workers else None))
    fp16 = bool(args.run_cfg.fp16)
    rows, dropped, texts = [], [], []
    acc, t0 = None, time.time()

    def flush(g_index):
        """Score one complete group from the accumulated chunks."""
        group = mine[g_index]
        if acc['bad']:
            dropped.append(want[group[0]])
            return
        z, present = torch.cat(acc['z']), torch.cat(acc['present'])
        mods = acc['mods']
        row = {}
        for name, _, _, raw_key in QUERIES:
            if name not in acc['q']:
                continue
            feat_t, ids, att = acc['q'][name]
            for view in VIEWS:
                if any(c not in mods for c in view):
                    continue
                cols = torch.tensor([mods.index(c) for c in view], device=z.device)
                s1 = m.stage1_scores(feat_t, z[:, cols], present[:, cols])[0].float()
                cond = torch.cat(acc['cond'][view])
                p = []
                for i in range(0, cond.shape[0], 25):                       # the evaluation's slice
                    c = cond[i:i + 25]
                    p.append(m.compute_slice_scores(c, ids.expand(c.shape[0], -1), att.expand(c.shape[0], -1)))
                p = torch.cat(p).float()
                row[(name, view)] = {'s1': rank_of_first(s1), 'itm': rank_of_first(p),
                                     'p_pos': p[0].item(), 'p_neg': p[1:].max().item()}
        rows.append(row)
        if len(texts) < 3 and rank == 0:
            texts.append({n: acc['text'].get(n, '') for n, _, _, _ in QUERIES})

    with torch.no_grad():
        for b, batch in enumerate(loader):
            batch = edict(batch)
            g_index, part = divmod(b, per_group)
            if part == 0:
                acc = {'z': [], 'present': [], 'cond': {v: [] for v in VIEWS}, 'q': {}, 'text': {},
                       'mods': None, 'bad': False}
            if [str(i) for i in batch.ids] != [want[i] for i in batches[b]]:
                acc['bad'] = True              # the loader replaced an unreadable clip: drop the group
            with torch.cuda.amp.autocast(enabled=fp16):
                _, z, present, mods = m.stage1_slots(batch)
                acc['z'].append(z.float())
                acc['present'].append(present.float())
                acc['mods'] = mods
                for view in VIEWS:
                    if all(c in mods for c in view):
                        acc['cond'][view].append(m.batch_get(batch, 'condition_feats_%s' % view))
                if part == 0:                  # the anchor is the first clip of the first chunk
                    for raw_key, anno_key in (('vision_captions', 'vision_cap'), ('audio_captions', 'audio_cap')):
                        fixed = first_text(annos[batches[b][0]], anno_key)
                        if raw_key in batch.keys() and fixed is not None:
                            batch[raw_key][0] = fixed          # not the loader's random one of five
                    for name, feat_key, tok_key, raw_key in QUERIES:
                        if raw_key not in batch.keys():
                            continue
                        tok = m.batch_get(batch, tok_key)
                        acc['q'][name] = (m.batch_get(batch, feat_key)[:1].float(),
                                          tok.input_ids[:1], tok.attention_mask[:1])
                        acc['text'][name] = str(batch[raw_key][0])
                if part == per_group - 1:
                    flush(g_index)
            if rank == 0 and b % 30 == 0:
                LOGGER.info('[PREMISE] chunk %d / %d, %.1f s per group so far'
                            % (b, len(batches), (time.time() - t0) / max(g_index, 1)))

    torch.save({'rows': rows, 'dropped': dropped, 'texts': texts}, '%s.r%d' % (out, rank))
    dist.barrier()
    if rank == 0:
        parts = [torch.load('%s.r%d' % (out, r), map_location='cpu') for r in range(world)]
        all_rows = [r for p in parts for r in p['rows']]
        all_dropped = [d for p in parts for d in p['dropped']]
        if len(all_rows) + len(all_dropped) != len(groups):
            raise RuntimeError('%d groups scored + %d dropped != %d sampled'
                               % (len(all_rows), len(all_dropped), len(groups)))
        head = ['Reranker premise test on TRAINING clips (no test data, nothing trained).',
                'checkpoint %s' % args.run_cfg.checkpoint,
                '%d clips sampled (seed %d)%s, each with its 50 mined look-alikes: 51 candidates, %s frames.'
                % (len(groups), seed,
                   ' from the %s per mille held out of reranker training' % heldout if heldout else '',
                   d_cfg['vision_sample_num']),
                'vision / audio caption: the clip\'s first one.',
                '%d groups scored; %d dropped because the loader replaced an unreadable clip %s'
                % (len(all_rows), len(all_dropped), all_dropped[:5]),
                'R@1: the clip\'s own text ranks the clip first among the 51 (ties count against it).',
                'For scale (harvest/rerank_headroom.txt): on MSR-VTT the reranker is right on 54.9 of the '
                '92.7%% of queries whose clip is among its 50 candidates, i.e. on 59%% of them.', '']
        lines = [h.replace('%%', '%') for h in head] + summarise(all_rows)
        lines += ['', 'the three texts of the first groups (to read the task by eye):']
        for t in parts[0]['texts']:
            lines += ['  %-15s %s' % (k + ':', v[:260]) for k, v in t.items()] + ['']
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        LOGGER.info('[PREMISE] wrote %s\n%s' % (out, '\n'.join(lines)))
        for r in range(world):
            os.remove('%s.r%d' % (out, r))
    dist.barrier()
    for h in LOGGER.handlers:
        h.flush()
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
