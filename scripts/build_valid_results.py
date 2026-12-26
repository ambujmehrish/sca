#!/usr/bin/env python3
"""The results that can be used, and only those.  -> experiments/results/valid/RESULTS.md

    python3 scripts/build_valid_results.py

Every number is read from an evaluation log; nothing is typed in. A cell prints "--" when it
has no usable result, and the reason is listed under the tables.

What may appear here
  - Baselines (GRAM, PMRL, BaryBind, HyperGRAM, VAST): released checkpoints or their authors'
    code. The adapter bug (below) does not touch them.
  - SCALAR: ONLY checkpoints trained after the gradient-checkpointing fix of 2 Dec 2026
    (utils/grad_checkpoint.py). Before it, no LoRA run trained its vision or audio adapters.
    Runs made with fixed code write their eval cells under workdir/fixed/, and this file reads
    SCALAR from nowhere else -- so no earlier SCALAR number can leak in.
  - Nothing from experiments/results/tables_final/, tables_archive/ or the pre-fix harvest files.
"""
import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_parity as sp  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps')
LABEL = {'msrvtt': 'MSR-VTT', 'didemo': 'DiDeMo', 'activitynet': 'ActivityNet', 'vatex': 'VATEX',
         'audiocaps': 'AudioCaps'}

# cells that have a log but whose number must not be used, or that cannot be produced
BLOCKED = {
    # their data/IndexAnno.py (f2e0554), audiocaps branch: a live `import pdb; pdb.set_trace()`,
    # and clip ids cut at the first dot, which no AudioCaps file name here matches. Running it
    # would need changes to how their code behaves, so the cell stays empty (user, 24 Dec 2026).
    ('BaryBind (T-VA)', 'audiocaps'): "BaryBind on AudioCaps: its released code cannot evaluate this benchmark (its "
                                      "data loader stops at a debugger breakpoint on the AudioCaps branch), and it is "
                                      "not modified here.",
}

# AudioCaps: 621 of 704 test videos declared more frames in their header than they hold, so every
# method's loader mis-sampled 1-3 of 8 frames (harvest/frame_counts_audiocaps.txt). The videos are
# re-encoded (slurm_scripts/reencode_audiocaps.sh) and the configs point there; an AudioCaps cell
# counts only if its own logs show it was evaluated on the re-encoded copy, after any earlier run.
AC_NEW, AC_OLD = 'AudioCaps_reenc/videos', '/AudioCaps/videos'
AC_PENDING = ('AudioCaps: the original test videos mis-state their frame count, so a cell counts only '
              'once it is re-evaluated on the re-encoded copy (slurm_scripts/reencode_audiocaps.sh); '
              'the cells shown as -- have not been.')
# BaryBind on ActivityNet: its own code builds one [texts, videos, 3, 512] tensor (41.9 GiB) and
# runs out of memory. It is scored a block of text rows at a time (scripts/run_with_forkserver.py,
# VOLUME_CHUNK_ROWS; exact). The cell counts only if its log shows the chunked scorer AND a control
# -- MSR-VTT scored the same way -- reproduces the unchunked MSR-VTT cell.
BB_ANET = ('BaryBind (T-VA)', 'activitynet')
BB_CONTROL = ('parity/barybind_fs8_msrvtt_chunked', 'parity/barybind_fs8_msrvtt')
BB_CHUNK_LINE = 'text rows at a time'
BB_PENDING = ('BaryBind on ActivityNet: its own evaluation code runs out of memory on a 64 GB A100; the '
              'chunked scorer is used only once its control (MSR-VTT, chunked) reproduces the unchunked '
              'MSR-VTT cell, and that has not happened yet.')
PENDING = {
    'SCALAR': 'SCALAR: no checkpoint trained after the adapter fix exists yet. Every earlier SCALAR '
              'run was trained with frozen vision and audio encoders by mistake and is not reported.',
    'SCALAR + reranker fix': 'SCALAR + reranker fix: the reranker of the retrained SCALAR, fine-tuned on '
                             'mined hard negatives (slurm_scripts/rerank_fix.sh); not finished yet.',
    'HyperGRAM': 'HyperGRAM: its retraining (authors\' code) did not start before the GPU project '
                 'expired on 1 Dec 2026.',
}

TABLES = [
    ('8 test frames', BENCHES, [
        ('GRAM', 'rerank_swap/own_gram_%s'),
        ('PMRL', 'pmrl_eval/%s'),
        ('BaryBind (T-VA)', 'parity/barybind_fs8_%s'),
        ('HyperGRAM', 'hgeval/%s'),
        ('VAST (starting point)', 'rerank_swap/own_vast_%s'),
        ('SCALAR', 'fixed/sca_fs8_%s'),
        ('SCALAR + reranker fix', 'fixed/sca_rerank_fs8_%s'),
    ]),
    ("BaryBind's test frames (MSR-VTT 8, DiDeMo 32, ActivityNet 32, VATEX 16, AudioCaps 8)", BENCHES, [
        ('GRAM', 'parity/gram_fsbb_%s'),
        ('BaryBind (T-VA)', 'parity/barybind_fsbb_%s'),
        ('HyperGRAM', 'hgeval_fsbb/%s'),
        ('SCALAR', 'fixed/sca_fsbb_%s'),
    ]),
]
# Table 1 of the paper: the rows and benchmarks that have usable results, with the number of
# parameters each row's recipe trains (scripts/count_trained_params.py). Third field: the row's
# key in trained_params.json, or None for a row that is a starting point, not a trained method.
TABLE1_BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps')
# the ablations and the missing-modality sweep run on the four benchmarks that had usable
# videos when they were planned
ANALYSIS_BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex')
TABLE1 = [
    ('VAST (starting point)', 'rerank_swap/own_vast_%s', None),
    ('GRAM', 'rerank_swap/own_gram_%s', 'gram'),
    ('PMRL', 'pmrl_eval/%s', 'pmrl'),
    ('BaryBind (T-VA)', 'parity/barybind_fs8_%s', 'barybind'),
    ('SCALAR', 'fixed/sca_fs8_%s', 'scalar'),
]
# The ablation arms: the reported configuration with exactly one setting changed, trained with
# the fixed code by slurm_scripts/retrain_fixed.sh and evaluated by slurm_scripts/ablation_eval.sh
# into workdir/fixed/abl/<arm>_fs8_<benchmark>. The first row re-reads the reported model's own
# Table 1 cells, so the reference of the ablation cannot differ from Table 1.
ABLATION = [
    ('SCALAR (reported)', 'fixed/sca_fs8_%s'),
    ('uniform centroid (no query weighting)', 'fixed/abl/h1_no_qweight_fs8_%s'),
    ('no masked training views', 'fixed/abl/g11_train_nomask_fs8_%s'),
    ('no mask-agreement loss', 'fixed/abl/g10_mask0_fs8_%s'),
    ('no semantic loss', 'fixed/abl/g8_sem0_fs8_%s'),
    ('no uniformity loss', 'fixed/abl/g6_lambda0_fs8_%s'),
    ('full fine-tune (no adapters)', 'fixed/abl/h2_full_ft_fs8_%s'),
]
# Missing-modality sweep (slurm_scripts/ablation_eval.sh, part "missing"): a share of the gallery
# clips loses one modality, the same clips for every model. Third field: the model's Table 1
# cells -- the 0% cell must reproduce them, or the whole row is refused.
# Two evaluations of one checkpoint differ by up to 0.2 R@1 (15 repeated cells measured), so the
# 0% cell counts as reproducing Table 1 within 0.3.
CONTROL_TOL = 0.3
# Test clips each benchmark's evaluation must score (the annotation file, after the documented
# ActivityNet exclusion of clips shorter than the sampled frames: 4,916 at 8 frames, 4,843 at
# 32). A cell counts only if the LAST test-set size logged in each of its logs is this number:
# a loader that cannot read a file drops or replaces that clip, and a smaller gallery is an
# easier benchmark, not the same one. Sizes are logged by our trunk ("Create Dataset <name>
# Success. Len N") and, for other projects' code, by scripts/run_with_forkserver.py
# ("DataLoader over <name>: N items").
EXPECTED_ITEMS = {'msrvtt': 1000, 'didemo': 1003, 'activitynet': 4916, 'vatex': 431, 'audiocaps': 704}
EXPECTED_ITEMS_32 = {'activitynet': 4843}
# ActivityNet on the clips that have audio: PMRL's and BaryBind's own loaders keep a test clip
# only if its audio file exists (their protocol), so their ActivityNet numbers are on 4,684 of the
# 4,916 clips. This table scores every method on that one set: the baselines by their own code,
# unchanged; SCALAR, GRAM and VAST by slurm_scripts/anet_audio_eval.sh on the annotation holding
# exactly those clips. A cell counts only if its logs state the fingerprint of the clip ids it
# scored ("ids sha256 ...") and that fingerprint is SCALAR's, i.e. the clips are identical.
ANET_AUDIO = [
    ('VAST (starting point)', 'anet_audio/vast_fs8_activitynet'),
    ('GRAM', 'anet_audio/gram_fs8_activitynet'),
    ('PMRL', 'pmrl_eval/activitynet'),
    ('BaryBind (T-VA)', 'parity/barybind_fs8_activitynet_audio'),
    ('SCALAR', 'anet_audio/sca_fs8_activitynet'),
]
ANET_AUDIO_REF = 'anet_audio/sca_fs8_activitynet'
IDS_RE = re.compile(r'(\d+) (?:test items scored|items)[^\n]*?ids sha256 ([0-9a-f]{16})')
SIZE_RE = re.compile(r'Create Dataset \S+ Success\. Len (\d+)|\[run_with_forkserver\] DataLoader over \S+: (\d+) items')
# Seed runs: the reported configuration with only the training seed changed (the reported run used
# 50), trained by retrain_fixed.sh and evaluated by ablation_eval.sh. Third field: the arm whose
# final-checkpoint adapter audit (scripts/audit_lora_weights.py, run by the evaluation launchers)
# must show every vision, audio and text adapter trained.
SEEDS = [('seed 50 (reported)', 'fixed/sca_fs8_%s', 't9_qweight_only'),
         ('seed 51', 'fixed/abl/s1_t9_seed51_fs8_%s', 's1_t9_seed51'),
         ('seed 52', 'fixed/abl/s2_t9_seed52_fs8_%s', 's2_t9_seed52')]
HARVEST = os.path.join(REPO, 'experiments', 'results', 'harvest')
AUDIT_ENCODERS = ('vision_encoder', 'audio_encoder', 'multimodal_encoder')
MISSING_RATES = (('r00', '0%'), ('r25', '25%'), ('r50', '50%'), ('r75', '75%'), ('r90', '90%'))
MISSING = [('SCALAR', 'fixed/missing/t9_qweight_only_%s_%s', 'fixed/sca_fs8_%s'),
           ('GRAM', 'fixed/missing/gram_%s_%s', 'rerank_swap/own_gram_%s'),
           ('SCALAR, no masked training views', 'fixed/missing/g11_train_nomask_%s_%s', None)]
ABLATION_PENDING = 'Ablation arms without numbers: not trained and evaluated yet.'
PARAMS_JSON = os.path.join(REPO, 'experiments/results/valid/trained_params.json')
NOT_TRAINED = 'VAST is the checkpoint every method starts from; no recipe in this table trains it.'

TVA = ('Matched modalities (T-VA) on the two subtitle benchmarks',
       (('msrvtt', 'fs8', 'MSR-VTT, 8 frames'), ('vatex', 'fs8', 'VATEX, 8 frames'),
        ('vatex', 'fsbb', 'VATEX, 16 frames')),
       [('GRAM', 'parity/gram_tva_%s_%s'), ('BaryBind (T-VA)', 'parity/barybind_%s_%s'),
        ('SCALAR', 'fixed/sca_tva_%s_%s')])


def workdir():
    """The cluster's workdir when run there, else the cells the runner collected into the repo."""
    live = os.path.join(REPO, 'workdir')
    if os.path.isdir(os.path.join(live, 'rerank_swap')):
        return live
    return os.path.join(REPO, 'experiments', 'results', 'cells', 'workdir')


def cell_texts(path):
    """The text of every log a cell holds (ours: log/log*.txt; launchers' copies: run.log / run.txt)."""
    import glob
    out = []
    for f in sorted(glob.glob(os.path.join(path, 'log', 'log*.txt'))) + \
            [os.path.join(path, n) for n in ('run.log', 'run.txt')]:
        if os.path.isfile(f):
            out.append(open(f, errors='replace').read())
    return out


def expected_items(rel, bench):
    """Test clips a cell must score: 32-frame ActivityNet cells (BaryBind's frames) keep fewer."""
    if bench in EXPECTED_ITEMS_32 and ('fsbb' in rel or '_32' in rel):
        return EXPECTED_ITEMS_32[bench]
    return EXPECTED_ITEMS[bench]


def logged_items(path):
    """The test-set size of the last evaluation in each of a cell's logs that states one."""
    out = []
    for t in cell_texts(path):
        sizes = [int(a or b) for a, b in SIZE_RE.findall(t)]
        if sizes:
            out.append(sizes[-1])
    return out


def size_ok(root, rel, bench, method, reasons):
    """True when every log of the cell states the benchmark's full test-set size; otherwise the
    reason is recorded and the cell gives no number."""
    got = logged_items(os.path.join(root, rel))
    want = expected_items(rel, bench)
    if not got:
        reasons.setdefault('%s on %s: its logs do not state how many test clips were scored, so '
                           'the cell is not used (re-run with the size-logging launcher).'
                           % (method, LABEL[bench]), None)
        return False
    if any(n != want for n in got):
        reasons.setdefault('%s on %s: scored %s test clips, not the benchmark\'s %d (its loader '
                           'drops clips whose files it cannot find), so the cell is not comparable.'
                           % (method, LABEL[bench], '/'.join(str(n) for n in sorted(set(got))), want), None)
        return False
    return True


def read_cell(root, rel, bench, method, reasons):
    """{metric: R@1} of a cell, or {} when it is absent or fails the test-set size check."""
    path = os.path.join(root, rel)
    if not os.path.isdir(path):
        return {}
    if not size_ok(root, rel, bench, method, reasons):
        return {}
    return sp.cell(path)


def scored_clips(path):
    """(clips, fingerprint) of the last evaluation in each log of a cell that states one; None
    when no log does or the logs disagree."""
    found = set()
    for t in cell_texts(path):
        m = IDS_RE.findall(t)
        if m:
            found.add((int(m[-1][0]), m[-1][1]))
    return found.pop() if len(found) == 1 else None


def anet_audio(root, reasons):
    """(rows, clips): [(method, first stage, final)] on the matched-audio ActivityNet subset, and
    the number of clips in it; a cell without the reference fingerprint gives no numbers."""
    ref = scored_clips(os.path.join(root, ANET_AUDIO_REF))
    rows = []
    for method, rel in ANET_AUDIO:
        path = os.path.join(root, rel)
        got = scored_clips(path) if os.path.isdir(path) else None
        ok = ref is not None and got == ref
        if method.startswith('BaryBind') and ok and not barybind_chunk_ok(root, path):
            reasons.setdefault(BB_PENDING, None)
            ok = False
        if not ok:
            if ref is None:
                why = 'the reference evaluation (SCALAR on the clips with audio) has not run yet'
            elif got is None:
                why = 'its logs do not state which clips it scored'
            else:
                why = 'it scored %d clips with fingerprint %s, the reference %d with %s' % (got + ref)
            reasons.setdefault('ActivityNet on the clips with audio, %s: %s.' % (method, why), None)
            rows.append((method, None, None))
            continue
        c = sp.cell(path)
        rows.append((method, c.get('stage1'), c.get('itm')))
    return rows, (ref[0] if ref else None)


def audiocaps_reencoded(path):
    """True when the cell's last evaluation ran on the re-encoded AudioCaps videos: in every log the
    re-encoded path appears after any mention of the original one, and a result follows it."""
    texts = cell_texts(path)
    confirmed = False
    for t in texts:
        new, old, res = t.rfind(AC_NEW), t.rfind(AC_OLD), t.rfind('ret_itm')
        if old > new:
            return False
        if new >= 0 and res >= 0:
            if res < new:
                return False            # results, then a run on the new videos that gave none
            confirmed = True
        # a log that never carries results (another project's launcher output) decides nothing
    return confirmed


def barybind_chunk_ok(root, path):
    """The chunked BaryBind cell counts only when its own log shows the chunked scorer and the
    control (MSR-VTT, chunked) reproduces the unchunked MSR-VTT cell."""
    if not any(BB_CHUNK_LINE in t for t in cell_texts(path)):
        return False
    ctl, ref = (os.path.join(root, r) for r in BB_CONTROL)
    if not (os.path.isdir(ctl) and os.path.isdir(ref)):
        return False
    if not any(BB_CHUNK_LINE in t for t in cell_texts(ctl)):
        return False
    a, b = sp.cell(ctl), sp.cell(ref)
    return all(k in a and k in b and abs(a[k] - b[k]) <= CONTROL_TOL for k in ('itm', 'stage1'))


def number(root, method, bench, rel, reasons):
    """The cell's R@1, or None (with the reason recorded) when it has no usable result."""
    for key in ((method, bench), ('*', bench)):
        if key in BLOCKED:
            reasons.setdefault(BLOCKED[key], None)
            return None
    path = os.path.join(root, rel)
    if bench == 'audiocaps' and not audiocaps_reencoded(path):
        reasons.setdefault(AC_PENDING, None)
        return None
    if (method, bench) == BB_ANET and not barybind_chunk_ok(root, path):
        reasons.setdefault(BB_PENDING, None)
        return None
    if os.path.isdir(path) and not size_ok(root, rel, bench, method, reasons):
        return None
    v = sp.cell(path).get('itm') if os.path.isdir(path) else None
    if v is None:
        if method in PENDING:
            reasons.setdefault(PENDING[method], None)
        else:
            reasons.setdefault('%s: no result in %s' % (method, rel), None)
    return v


def stage1(root, method, bench, rel, reasons):
    """First-stage R@1 of a cell that has a usable final result, else None."""
    if number(root, method, bench, rel, reasons) is None:
        return None
    return sp.cell(os.path.join(root, rel)).get('stage1')


def ablation(root, reasons=None):
    """[(row, [(first stage, final) per benchmark])]; None where an arm has no result yet."""
    reasons = {} if reasons is None else reasons
    out = []
    for name, pat in ABLATION:
        cells = []
        for b in ANALYSIS_BENCHES:
            c = read_cell(root, pat % b, b, name, reasons)
            cells.append((c.get('stage1'), c.get('itm')))
        out.append((name, cells))
    return out


def adapters_all_trained(arm, harvest=None):
    """True when the final-checkpoint audit of `arm` shows every adapter of every encoder trained
    (no lora_B tensor still all zero)."""
    path = os.path.join(harvest or HARVEST, 'lora_weights_fixed_%s.txt' % arm)
    if not os.path.isfile(path):
        return False
    seen = {}
    for line in open(path):
        m = re.match(r'^(\w+_encoder)\s+(\d+)\s+(\d+)\s', line)
        if m:
            seen[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return all(e in seen and seen[e][0] > 0 and seen[e][1] == 0 for e in AUDIT_ENCODERS)


def seed_rows(root, reasons, harvest=None):
    """[(row, [(first stage, final) per benchmark])] for the seed runs, then the mean and sample sd
    over seeds once every seed has every cell; a seed whose audit fails gets no numbers."""
    rows, complete = [], True
    for name, pat, arm in SEEDS:
        if not adapters_all_trained(arm, harvest):
            reasons.setdefault('Seed table, %s: its final-checkpoint adapter audit is missing or shows an '
                               'untrained adapter.' % name, None)
            rows.append((name, [(None, None)] * len(ANALYSIS_BENCHES)))
            complete = False
            continue
        cells = []
        for b in ANALYSIS_BENCHES:
            c = read_cell(root, pat % b, b, 'Seed table, %s' % name, reasons)
            cells.append((c.get('stage1'), c.get('itm')))
        complete = complete and all(a is not None and v is not None for a, v in cells)
        rows.append((name, cells))
    stats = None
    if complete:
        stats = []
        for j in range(len(ANALYSIS_BENCHES)):
            s1 = [r[1][j][0] for r in rows]
            it = [r[1][j][1] for r in rows]
            stats.append((statistics.mean(s1), statistics.stdev(s1), statistics.mean(it), statistics.stdev(it)))
    return rows, stats


def missing_row(root, pat, ref, bench, reasons, name):
    """[(first stage, final) per rate] for one model on one benchmark; None while the row is not
    complete, and None with the reason recorded when its 0% cell does not reproduce Table 1."""
    cells = []
    for rate, _ in MISSING_RATES:
        c = read_cell(root, pat % (bench, rate), bench, '%s (missing modality %s)' % (name, rate), reasons)
        cells.append((c.get('stage1'), c.get('itm')))
    if any(a is None or b is None for a, b in cells):
        return None
    if ref is not None:
        r = read_cell(root, ref % bench, bench, name, reasons)
        if abs(cells[0][1] - r.get('itm', -1)) > CONTROL_TOL or abs(cells[0][0] - r.get('stage1', -1)) > CONTROL_TOL:
            reasons.setdefault('Missing-modality sweep, %s on %s: the 0%% cell reads %.1f / %.1f but Table 1\'s cell '
                               'reads %s / %s, so the sweep is not reported.'
                               % (name, LABEL[bench], cells[0][0], cells[0][1], r.get('stage1'), r.get('itm')), None)
            return None
    return cells


def value(root, method, bench, rel, reasons):
    v = number(root, method, bench, rel, reasons)
    return '--' if v is None else '%.1f' % v


def load_params(path=None):
    """The measured counts, {} when the count has not run. Never a number from anywhere else."""
    path = path or PARAMS_JSON
    if not os.path.isfile(path):
        return {}
    return json.load(open(path)).get('rows', {})


def trained(params, method, key, reasons):
    """(trained, all) parameters of a row, or None with the reason recorded."""
    if key is None:
        reasons.setdefault(NOT_TRAINED, None)
        return None
    row = params.get(key)
    if not row or 'trained' not in row:
        why = (row or {}).get('error', 'scripts/count_trained_params.py has not run')
        reasons.setdefault('Trained parameters of %s: not measured (%s).' % (method, why), None)
        return None
    return row['trained'], row['all']


def fmt_params(t):
    if t is None:
        return '--'
    n, total = t
    share = 100.0 * n / total
    return '%.1f M (%s%%)' % (n / 1e6, '100' if n == total else '%.2f' % share)


def table1(root, params, reasons):
    """[(method, (trained, all) or None, [R@1 or None per benchmark])]"""
    return [(m, trained(params, m, key, reasons),
             [number(root, m, b, pat % b, reasons) for b in TABLE1_BENCHES])
            for m, pat, key in TABLE1]


def ranks(rows):
    """Per benchmark column: (best, second best) of the printed values, None where there are none."""
    out = []
    for j in range(len(TABLE1_BENCHES)):
        vals = sorted({round(r[2][j], 1) for r in rows if r[2][j] is not None}, reverse=True)
        out.append((vals[0] if vals else None, vals[1] if len(vals) > 1 else None))
    return out


def table1_tex(rows):
    """Table 1 as LaTeX (booktabs): best per column in bold, second best underlined."""
    rk = ranks(rows)

    def cell(v, j):
        if v is None:
            return '--'
        t = '%.1f' % v
        if round(v, 1) == rk[j][0]:
            return '\\textbf{%s}' % t
        if round(v, 1) == rk[j][1]:
            return '\\underline{%s}' % t
        return t

    out = ['% Generated by scripts/build_valid_results.py -- do not edit by hand.',
           '\\begin{table}[t]', '\\centering',
           '\\caption{Text-to-video R@1 (\\%) after reranking, 8 test frames, all rows evaluated in one '
           'environment. \\emph{Trained}: parameters the method\'s recipe updates, in millions, with '
           'their share of the model. Best in bold, second best underlined.}',
           '\\label{tab:main}',
           '\\begin{tabular}{l r ' + 'c' * len(TABLE1_BENCHES) + '}', '\\toprule',
           'Method & Trained & ' + ' & '.join(LABEL[b] for b in TABLE1_BENCHES) + ' \\\\', '\\midrule']
    for m, t, vals in rows:
        if m == 'SCALAR':
            out.append('\\midrule')
        par = '--' if t is None else fmt_params(t).replace(' M', '\\,M').replace('%', '\\%')
        out.append('%s & %s & %s \\\\' % (m, par, ' & '.join(cell(v, j) for j, v in enumerate(vals))))
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
    return '\n'.join(out)


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'experiments/results/valid/RESULTS.md'))
    args = ap.parse_args()
    root = workdir()
    reasons, sources = {}, []
    lines = ['# Valid results', '',
             'Generated by `scripts/build_valid_results.py` from the evaluation logs. Do not edit by hand,',
             'and do not copy numbers in from any other file.', '',
             'Final two-stage text-to-video R@1, one evaluation environment. GRAM, PMRL and BaryBind are',
             "their authors' models (PMRL and BaryBind run by their own code). ActivityNet is",
             'the subset without clips too short for the sampled frames (4,916 clips at 8 frames, 4,843 at',
             '32); VATEX is the 431-clip gallery. In every cell shown the data loader replaced no test clip.',
             '', '`--` = no usable result; the reasons are listed below the tables.', '']
    params = load_params()
    t1 = table1(root, params, reasons)
    rk = ranks(t1)
    lines += ['## Table 1: 8 test frames, with the parameters each method trains', '']
    body = []
    for m, t, vals in t1:
        body.append([m, fmt_params(t)] + [
            '--' if v is None else ('**%.1f**' if round(v, 1) == rk[j][0] else '%.1f') % v
            for j, v in enumerate(vals)])
    lines += md_table(['', 'Trained parameters'] + [LABEL[b] for b in TABLE1_BENCHES], body) + ['']
    lines += ['Best per benchmark in bold. LaTeX: `experiments/results/valid/table1.tex`.', '',
              '- Trained parameters = the parameters the recipe\'s optimizer may update, counted as',
              '  floating-point tensors of the evaluated checkpoint (`trained_params.json`,',
              '  `scripts/count_trained_params.py`); the share is of that model\'s own parameters.',
              '- GRAM, PMRL and BaryBind update every parameter: their configurations freeze no module and',
              '  their optimizer registers every parameter.']
    sc = params.get('scalar', {})
    if 'trained' in sc:
        upd = sc.get('optimizer', {}).get('updated')
        lines += ['- SCALAR freezes the vision, audio and text backbones and trains rank-8 adapters on them',
                  '  (%s parameters) plus the heads, projections and embeddings outside them (%s in all).'
                  % (format(sc['adapters'], ','), format(sc['trained'], ','))]
        if upd is not None:
            lines += ['  Of these, %s received at least one update; the rest belong to heads this recipe'
                      % format(upd, ','), '  never calls.']
    lines += ['- Not in Table 1, because it has no usable result: the HyperGRAM row (reason below).',
              '  AudioCaps cells appear once re-evaluated on the re-encoded videos. The reranker fix',
              '  lowered R@1 on every benchmark and is not part of the method; its row is kept in the',
              '  next table as a record.', '']
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(os.path.join(os.path.dirname(args.out), 'table1.tex'), 'w') as f:
        f.write(table1_tex(t1))
    for m, pat, _ in TABLE1:
        sources.append(('Table 1', m, pat % '<benchmark>'))
    lines += ['## First stage: R@1 before reranking, 8 test frames', '']
    body = [[m] + ['--' if v is None else '%.1f' % v
                   for v in (stage1(root, m, b, pat % b, reasons) for b in TABLE1_BENCHES)]
            for m, pat, _ in TABLE1]
    lines += md_table([''] + [LABEL[b] for b in TABLE1_BENCHES], body) + ['']
    lines += ['The ranking each method hands to its reranker, read from the same evaluation logs as',
              "Table 1. PMRL's row is the ranking its own code takes the rerank candidates from (text",
              'against its fused video-audio-subtitle feature). Table 1 is the final result.', '']
    abl = ablation(root, reasons)
    lines += ['## Ablation: the reported configuration with one setting changed', '']
    body = []
    for name, cells in abl:
        body.append([name] + ['--' if a is None or b is None else '%.1f / %.1f' % (a, b) for a, b in cells])
    lines += md_table([''] + [LABEL[b] for b in ANALYSIS_BENCHES], body) + ['']
    lines += ['First stage / final R@1, 8 test frames, final checkpoint, one training run per row.', '']
    if any(a is None or b is None for _, cells in abl for a, b in cells):
        reasons.setdefault(ABLATION_PENDING, None)
    for name, pat in ABLATION[1:]:
        sources.append(('Ablation', name, pat % '<benchmark>'))
    seeds, stats = seed_rows(root, reasons)
    lines += ['## Seeds: the reported configuration trained with three seeds', '']
    body = [[name] + ['--' if a is None or b is None else '%.1f / %.1f' % (a, b) for a, b in cells]
            for name, cells in seeds]
    body.append(['mean ± sd'] + (['--'] * len(ANALYSIS_BENCHES) if stats is None else
                                  ['%.1f ± %.1f / %.1f ± %.1f' % s for s in stats]))
    lines += md_table([''] + [LABEL[b] for b in ANALYSIS_BENCHES], body) + ['']
    lines += ['First stage / final R@1, 8 test frames, final checkpoint; only the training seed differs.',
              'sd is the sample standard deviation over the three seeds. Table 1 reports seed 50, the',
              'configuration fixed before the seed runs. The baselines are single evaluations of their',
              'released checkpoints, so this spread is ours only.', '']
    for name, pat, _ in SEEDS[1:]:
        sources.append(('Seeds', name, pat % '<benchmark>'))
    lines += ['## Missing modality at test time: a share of the gallery clips loses one modality', '']
    body, pending = [], False
    for name, pat, ref in MISSING:
        for b in ANALYSIS_BENCHES:
            cells = missing_row(root, pat, ref, b, reasons, name)
            pending = pending or cells is None
            body.append([name, LABEL[b]] + (['--'] * len(MISSING_RATES) if cells is None
                                            else ['%.1f / %.1f' % c for c in cells]))
        sources.append(('Missing modality', name, pat % ('<benchmark>', '<rate>')))
    lines += md_table(['', ''] + [lab for _, lab in MISSING_RATES], body) + ['']
    lines += ['First stage / final R@1, 8 test frames. The same clips are masked for every model, and a',
              'higher rate masks a superset of a lower one. The 0% column must reproduce Table 1 within',
              '%.1f (two evaluations of one checkpoint differ by up to 0.2).' % CONTROL_TOL, '']
    if pending:
        reasons.setdefault('Missing-modality rows without numbers: the sweep has not finished for them '
                           '(the no-masked-views arm also has to be trained first).', None)
    aa, aa_clips = anet_audio(root, reasons)
    lines += ['## ActivityNet on the clips that have audio: all five methods on one set', '']
    lines += md_table(['', 'First stage', 'Final'],
                      [[m, '--' if a is None else '%.1f' % a, '--' if b is None else '%.1f' % b]
                       for m, a, b in aa]) + ['']
    lines += ["R@1, 8 test frames%s. PMRL's and BaryBind's own loaders keep a test clip only if its"
              % ('' if aa_clips is None else ', %s clips' % format(aa_clips, ',')),
              'audio file exists, so by their own code they score this set, not the 4,916 clips of',
              'Table 1; SCALAR, GRAM and VAST are scored here on exactly the same clips (same',
              'checkpoints and settings as their Table 1 cells). Every cell shown logged the same',
              'fingerprint of the clip ids it scored.', '']
    for m, rel in ANET_AUDIO:
        sources.append(('ActivityNet, clips with audio', m, rel))
    for title, benches, rows in TABLES:
        lines += ['## ' + title, '']
        body = []
        for method, pat in rows:
            body.append([method] + [value(root, method, b, pat % b, reasons) for b in benches])
            sources.append((title, method, pat % '<benchmark>'))
        lines += md_table([''] + [LABEL[b] for b in benches], body) + ['']
    title, cols, rows = TVA
    lines += ['## ' + title, '']
    body = []
    for method, pat in rows:
        body.append([method] + [value(root, method, b, pat % (fs, b), reasons) for b, fs, _ in cols])
        sources.append((title, method, pat % ('<frames>', '<benchmark>')))
    lines += md_table([''] + [c[2] for c in cols], body) + ['']
    lines += ['## Why a cell is `--`', ''] + ['- ' + r for r in reasons] + ['']
    lines += ['## Where each row is read from', '',
              'Paths are under `workdir/` on the cluster (collected into `experiments/results/cells/workdir/`).', '']
    lines += md_table(['Table', 'Row', 'Evaluation cell'],
                      [[t.split(' (')[0], m, '`%s`' % p] for t, m, p in sources]) + ['']
    lines += ['## Rules for this file', '',
              '- SCALAR rows are read only from `workdir/fixed/`, which holds evaluations of checkpoints',
              '  trained after the adapter fix (`utils/grad_checkpoint.py`, 2 Dec 2026). A training run',
              "  counts only if its log shows every encoder's adapters receiving gradient on the first",
              '  step (`[LoRA] <encoder>: N of N adapter B tensors received gradient`), or, for the seed',
              '  runs, the final-checkpoint audit (`harvest/lora_weights_fixed_<arm>.txt`) shows every',
              '  adapter of every encoder trained. Both seed runs logged 22 of 24 audio adapters on the',
              '  first step and all 24 trained in the final checkpoint (accepted 23 Dec 2026).',
              '- Real data, all of it: a cell counts only if every one of its logs states that the last',
              '  evaluation scored the benchmark\'s full test set (MSR-VTT 1,000, DiDeMo 1,003, ActivityNet',
              '  4,916 at 8 frames / 4,843 at 32, VATEX 431, AudioCaps 704). Our evaluation also stops if',
              '  the clips it scored differ from the annotation file in any way (evaluation_mm.check_test_items),',
              '  and every launcher refuses a cell in which the loader replaced a test clip.',
              '- SCALAR is reported at its final checkpoint, one configuration; baselines keep their own',
              "  recipe's checkpoint selection.",
              '- Numbers in `experiments/results/tables_final/`, `tables_archive/`, the arXiv v1 paper and',
              '  `STATUS_2026-12-02.md` predate the fix for every SCALAR row and are not carried over.', '']
    text = '\n'.join(lines)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
