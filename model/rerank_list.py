"""List-wise reranker training: the pieces that need no model (tested on CPU).

Why. The reranker is scored on one task: given a short query and the first stage's 50 candidates,
put the right clip first. The 5 Dec retraining fitted it on another one (long training caption
against one negative at a time) and lost 3-16 R@1. The premise test on training clips
(experiments/results/harvest/rerank_premise.txt) shows where the scored task can be learned from
the training set: with a clip's short vision caption as the query the reranker is right on 48% of
51 candidates; with the long caption and subtitles it is right on 97% already.

One training step:
  draw       one query type (caption / vision caption / audio caption, by fixed shares) and one
             clip-side modality set (va / vas), the same on every GPU
  queries    n of the batch's clips that are not held out
  candidates for each query, the k clips of the gathered batch the FIRST STAGE ranks highest for
             that query text -- what the reranker meets at inference -- plus the query's own clip
  ambiguous  a candidate whose own text of the same type is as close to the query text as only
             the closest (1 - q) of all text pairs in the batch are: the query fits it about as
             well as its own clip, so calling it wrong would be label noise. Left out of the loss.
  loss       cross-entropy over each list (the own clip against its candidates) on the match
             logit, plus the usual match / no-match loss on the same pairs, which keeps the
             match probability the evaluation ranks by calibrated.
"""
import hashlib
import random

import torch
import torch.nn.functional as F

QUERY_KEYS = {            # type -> (text feature, tokens, raw text) as the model's batch_get names them
    'caption': ('feat_t', 'caption_tokens', 'raw_captions'),
    'vision': ('feat_t_vision_caption', 'vision_caption_tokens', 'vision_captions'),
    'audio': ('feat_t_audio_caption', 'audio_caption_tokens', 'audio_captions'),
}


def is_heldout(clip_id, per_mille):
    """True for about per_mille/1000 of all clip ids, decided by the id alone, so training and the
    held-out check agree without sharing a file."""
    if not 0 <= int(per_mille) < 1000:
        raise ValueError('held-out share must be 0..999 per mille, got %r' % (per_mille,))
    h = int(hashlib.sha256(str(clip_id).encode()).hexdigest()[:8], 16)
    return h % 1000 < int(per_mille)


def check_mix(mix):
    """{type: share} -> [(type, share)] in a fixed order; the shares must be positive and sum to 1."""
    bad = [k for k in mix if k not in QUERY_KEYS]
    if bad or not mix:
        raise ValueError('rerank_query_mix %r: types are %s' % (mix, sorted(QUERY_KEYS)))
    items = [(k, float(mix[k])) for k in sorted(mix)]
    if any(v <= 0 for _, v in items) or abs(sum(v for _, v in items) - 1.0) > 1e-6:
        raise ValueError('rerank_query_mix %r: shares must be positive and sum to 1' % (mix,))
    return items


def draw(step, seed, mix_items, views):
    """(query type, modality set) of a training step: a function of the step alone, so all GPUs
    of a step score the same kind of query against the same clip side."""
    r = random.Random(int(seed) * 1000003 + int(step))
    u, acc, qtype = r.random(), 0.0, mix_items[-1][0]
    for k, v in mix_items:
        acc += v
        if u < acc:
            qtype = k
            break
    return qtype, views[r.randrange(len(views))]


def ambiguous_mask(tt, own, q):
    """(B, P) bool: pool texts as close to the query text as the q-quantile of all other pairs.
    tt: (B, P) cosine between each local text and every gathered text; own: (B,) pool index of
    each local clip (never ambiguous with itself)."""
    if not 0.5 <= q < 1.0:
        raise ValueError('rerank_ambiguous_q=%r: a quantile in [0.5, 1)' % (q,))
    other = torch.ones_like(tt, dtype=torch.bool)
    other[torch.arange(tt.shape[0], device=tt.device), own] = False
    thr = torch.quantile(tt[other].float(), q)
    return (tt >= thr) & other, float(thr)


def build_lists(sim, ambiguous, own, eligible, n_queries, k, generator=None):
    """Pick the queries and their candidate lists.

    sim: (B, P) first-stage score of each local query text against the gathered clips;
    ambiguous: (B, P) bool; own: (B,) pool index of the query's own clip; eligible: (B,) bool
    (not held out). -> (rows, cand, valid): the chosen local rows (Q,), pool indices (Q, 1 + k)
    with the own clip in column 0, and which entries count in the loss (column 0 always).
    A query left without a single usable candidate is dropped."""
    B, P = sim.shape
    if k + 1 > P:
        raise ValueError('rerank_list_k=%d needs a pool of at least %d clips, the gathered batch has %d'
                         % (k, k + 1, P))
    idx = torch.nonzero(eligible, as_tuple=True)[0]
    if idx.numel() > n_queries:
        perm = torch.randperm(idx.numel(), generator=generator, device='cpu')[:n_queries]
        idx = idx[perm.to(idx.device)].sort().values
    s = sim[idx].float().clone()
    ar = torch.arange(idx.numel(), device=sim.device)
    usable = ~ambiguous[idx]
    usable[ar, own[idx]] = False
    s[~usable] = float('-inf')
    top = s.topk(k, dim=1)
    cand = torch.cat([own[idx].unsqueeze(1), top.indices], dim=1)
    valid = torch.cat([torch.ones(idx.numel(), 1, dtype=torch.bool, device=sim.device),
                       torch.isfinite(top.values)], dim=1)
    keep = valid[:, 1:].any(dim=1)
    return idx[keep], cand[keep], valid[keep]


def list_losses(logits, valid):
    """logits: (Q * (1 + k), 2) ITM head outputs (no match, match), lists row-major with the own
    clip first; valid: (Q, 1 + k) bool. -> (list loss, pair loss, share of lists whose own clip
    has the highest match logit). Entries that are not valid take no part in either loss."""
    Q, L = valid.shape
    logits = logits.float()
    s = (logits[:, 1] - logits[:, 0]).view(Q, L).masked_fill(~valid, float('-inf'))
    target = torch.zeros(Q, dtype=torch.long, device=logits.device)
    loss_list = F.cross_entropy(s, target)
    labels = torch.zeros(Q, L, dtype=torch.long, device=logits.device)
    labels[:, 0] = 1
    pair = F.cross_entropy(logits, labels.view(-1), reduction='none').view(Q, L)
    loss_pair = (pair * valid).sum() / valid.sum().clamp(min=1)
    top1 = (s.argmax(dim=1) == 0).float().mean()
    return loss_list, loss_pair, top1


def is_listwise_param(name):
    """What list-wise reranker training updates: the ITM head and the LoRA factors inside the
    cross-attention blocks -- tensors that the reported run already trained and that only the
    reranker reads (the BERT skips cross-attention when it encodes text for the first stage). No
    new parameter is added, and the first stage cannot move."""
    name = name[7:] if name.startswith('module.') else name
    if name.startswith('itm_head.'):
        return True
    return (name.startswith('multimodal_encoder.') and '.crossattention.' in name
            and ('lora_A' in name or 'lora_B' in name))
