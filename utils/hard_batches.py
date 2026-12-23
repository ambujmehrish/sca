"""Training batches built from mined stage-1 neighbours (reranker-only fine-tuning).

At inference the reranker picks the right clip among the stage-1 top-50 of a gallery of
thousands. A random batch of ~128 clips contains almost none of a caption's look-alikes, so an
ITM head trained on in-batch negatives never meets that problem. scripts/mine_hard_negatives.py
ranks the whole training corpus with the stage-1 model once; this sampler then fills each
global batch with groups of (a clip + its mined neighbours), so the in-batch negatives ARE the
clips stage 1 confuses with the caption. Every clip is used once per epoch, so an epoch costs
what a normal epoch costs.

Deterministic: all DDP ranks build the same global batches from (seed, epoch) and each takes
its own slice.
"""
import os
import random

import torch
from torch.utils.data import Sampler

ID_KEYS = ('clip_id', 'video_id', 'image_id', 'image', 'id')    # IndexAnno.__getitem__'s order


def dataset_ids(dataset, allow_duplicates=False):
    """Clip id of every dataset index, by the dataset's own rule. Test galleries may repeat an
    id (allow_duplicates=True); hard-batch mining needs them unique."""
    annos = getattr(dataset, 'annos', None)
    if annos is None:
        raise RuntimeError('hard batches need dataset.annos to map clip ids to indices; '
                           '%s has none.' % type(dataset).__name__)
    out = []
    for a in annos:
        key = next((k for k in ID_KEYS if k in a), None)
        if key is None:
            raise RuntimeError('annotation without a clip id (%s): %r' % ('/'.join(ID_KEYS), a))
        out.append(str(a[key]))
    if not allow_duplicates and len(set(out)) != len(out):
        raise RuntimeError('duplicate clip ids in the dataset: neighbours would be ambiguous.')
    return out


def merge_ranked(lists, k):
    """Interleave ranked index lists (best first) into one list of k distinct entries: the
    1st of each list, then the 2nd of each, ... Used to mine one neighbour list from the
    stage-1 rankings of the modality sets the reranker is evaluated with."""
    out, seen = [], set()
    for pos in range(max(len(l) for l in lists)):
        for l in lists:
            if pos < len(l) and l[pos] not in seen:
                seen.add(l[pos])
                out.append(l[pos])
                if len(out) == k:
                    return out
    return out


def load_neighbours(path, dataset, allow_subset=False):
    """(members, nbrs): dataset indices that have mined neighbours, and {index: [indices]}.

    The mined file must cover exactly the dataset's clips. allow_subset (smoke runs only)
    accepts a file mined on part of the corpus and trains on that part alone.
    """
    path = os.path.expandvars(path)
    if '$' in path:
        raise KeyError('unset variable in hard_batches=%s' % path)
    d = torch.load(path, map_location='cpu')
    ids, nb = [str(i) for i in d['ids']], d['neighbours']
    if nb.dim() != 2 or nb.shape[0] != len(ids):
        raise RuntimeError('%s: neighbours %s does not match %d ids' % (path, tuple(nb.shape), len(ids)))
    index_of = {cid: i for i, cid in enumerate(dataset_ids(dataset))}
    unknown = [i for i in ids if i not in index_of]
    if unknown:
        raise RuntimeError('%s lists %d clips the dataset does not have (e.g. %s): it was mined '
                           'on a different annotation file.' % (path, len(unknown), unknown[:3]))
    # clips the loader could not read when mining are listed, not dropped silently: they take
    # no part in this training (the loader would replace each with a random other clip)
    excluded = {str(i) for i in d.get('excluded', [])}
    if excluded & set(ids):
        raise RuntimeError('%s: clips both mined and excluded.' % path)
    if not allow_subset and set(ids) | excluded != set(index_of):
        raise RuntimeError('%s covers %d clips (+%d unreadable) of the dataset\'s %d. Mine the '
                           'whole corpus, or set hard_batches_subset for a smoke run.'
                           % (path, len(ids), len(excluded), len(index_of)))
    members = [index_of[i] for i in ids]
    nbrs = {}
    for row, m in enumerate(members):
        js = nb[row].tolist()
        if row in js:
            raise RuntimeError('%s: clip %s is listed as its own neighbour.' % (path, ids[row]))
        nbrs[m] = [members[j] for j in js]
    return members, nbrs


class NeighbourBatchSampler(Sampler):
    """Yields this rank's share of each global batch of `batch_size * world_size` clips.

    A global batch is filled group by group: an unused seed clip, then its mined neighbours
    (nearest first) that are still unused, up to `group` clips per group. Each clip appears
    once per epoch; the tail that does not fill a batch is dropped, as with drop_last.
    """

    def __init__(self, members, nbrs, batch_size, world_size, rank, group, seed=0, skip=0):
        if group < 2:
            raise ValueError('group=%d: a group is a clip plus at least one neighbour.' % group)
        if not 0 <= rank < world_size:
            raise ValueError('rank %d outside world of %d' % (rank, world_size))
        self.members, self.nbrs = list(members), nbrs
        self.batch_size, self.world_size, self.rank = int(batch_size), int(world_size), int(rank)
        self.global_batch = self.batch_size * self.world_size
        self.group, self.seed, self.epoch = int(group), int(seed), 0
        if len(self.members) < self.global_batch:
            raise ValueError('%d clips cannot fill one global batch of %d.'
                             % (len(self.members), self.global_batch))
        # a resumed run has already trained `skip` global batches: continue with the next one
        # (same epoch, same batches -- the order depends only on seed and epoch)
        if skip < 0:
            raise ValueError('skip=%d' % skip)
        self.epoch, self._skip = divmod(int(skip), len(self))

    def __len__(self):
        return len(self.members) // self.global_batch

    def global_batches(self, epoch):
        rng = random.Random(self.seed * 1000003 + epoch)
        order = list(self.members)
        rng.shuffle(order)
        used, batches, cur = set(), [], []
        for s in order:
            if s in used:
                continue
            grp = [s]
            used.add(s)
            for n in self.nbrs[s]:
                if len(grp) >= self.group or len(cur) + len(grp) >= self.global_batch:
                    break
                if n not in used:
                    grp.append(n)
                    used.add(n)
            cur += grp
            if len(cur) == self.global_batch:
                rng.shuffle(cur)            # no rank always gets the seeds
                batches.append(cur)
                cur = []
        return batches

    def __iter__(self):
        batches = self.global_batches(self.epoch)[self._skip:]
        self._skip = 0
        self.epoch += 1
        for b in batches:
            yield b[self.rank::self.world_size]
