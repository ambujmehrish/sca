#!/usr/bin/env python3
"""Run another project's entry point with a non-fork multiprocessing start method.

    python3 -m torch.distributed.launch ... run_with_forkserver.py ./run.py --config ...

WHY. Their `utils/build_dataloader.py` constructs `DataLoader(..., num_workers=8)` without
passing `multiprocessing_context`, so workers are forked. Something in this environment
refuses to operate in a forked child:

    This operation is not valid in a forked process. Original PID=..., current PID=...
    Avoid using os.fork() and make sure your multiprocessing start method is
    'forkserver' or 'spawn'.

In a DataLoader worker that exception lands inside `AudioMapper.read`, whose `except
Exception` prints it and returns None; `IndexAnno.__getitem__` then raises a bare ValueError
because `self.training` is False. The visible failure is thirteen frames away from the cause.

Our own fork sets the context from $GRAM_MP_CTX for exactly this reason. Theirs has no such
option, and editing their code would make the result ours under their name -- so the start
method is set here, in the process that launches theirs, before torch or CUDA is touched.

This changes no behaviour of their model: it changes how worker processes are created.
"""
import multiprocessing
import os
import runpy
import sys


def find_script(argv):
    """The target script, wherever it sits in argv.

    `torch.distributed.launch` without --use-env PREPENDS `--local-rank=N` to the script's
    arguments, so the script is NOT argv[1]:

        run_with_forkserver.py --local-rank=0 ./run.py --config ...

    Their run.py reads that rank through utils/args.py, so it has to be passed along rather
    than swallowed. Returns (script, args_for_it) with the rank preserved in order.
    """
    for i, a in enumerate(argv):
        if a.endswith('.py') and os.path.exists(a):
            return a, argv[:i] + argv[i + 1:]
    return None, argv


VOLUME_FUNCS = ('volume_computation2', 'volume_computation3', 'volume_computation4',
                'volume_computation5')


def chunk_rows(fn, rows):
    """fn(language, *others) -> [B1, B2], computed `rows` language rows at a time.

    Exact: every output row i depends only on language[i] and the full gallery, so evaluating
    rows in blocks and concatenating gives the same matrix -- the same arithmetic per entry,
    only never the whole [B1, B2, k, D] intermediate at once."""
    import functools
    import torch

    @functools.wraps(fn)
    def wrapped(language, *others):
        if language.shape[0] <= rows:
            return fn(language, *others)
        return torch.cat([fn(language[i:i + rows], *others)
                          for i in range(0, language.shape[0], rows)], dim=0)
    wrapped.chunk_rows = rows
    return wrapped


def chunk_volume_functions(rows):
    """Opt-in (VOLUME_CHUNK_ROWS): their utils/volume.py builds one [B1, B2, k, D] tensor for the
    whole test set, which needs 41.9 GiB on ActivityNet and does not fit a 64 GB A100. Replace
    the functions in their module before anything imports them; their file is not edited."""
    import importlib
    vol = importlib.import_module('utils.volume')
    done = []
    for name in VOLUME_FUNCS:
        fn = getattr(vol, name, None)
        if fn is None or getattr(fn, 'chunk_rows', None):
            continue
        setattr(vol, name, chunk_rows(fn, rows))
        done.append(name)
    if not done:
        sys.exit('FATAL: VOLUME_CHUNK_ROWS is set but %s defines none of %s'
                 % (getattr(vol, '__file__', 'utils.volume'), ', '.join(VOLUME_FUNCS)))
    print('[run_with_forkserver] %s from %s scored %d text rows at a time (exact: each score '
          'depends only on its own row)' % (', '.join(done), vol.__file__, rows), flush=True)


ID_KEYS = ('clip_id', 'video_id', 'image_id', 'image', 'id')    # their IndexAnno's id order


def log_dataset_sizes():
    """Print the size of every dataset a DataLoader is built over, so that an evaluation by
    THEIR code states how many test clips it scored (their logs do not). Their own loader
    keeps a clip only if its files exist, so a missing file shrinks the gallery silently;
    with this line the result builder can refuse a cell scored on fewer clips than the
    benchmark has. Behaviour is unchanged: the original __init__ runs with the same arguments."""
    import torch.utils.data as tud
    orig = tud.DataLoader.__init__

    def init(self, dataset, *args, **kwargs):
        orig(self, dataset, *args, **kwargs)
        try:
            n = len(dataset)
        except TypeError:
            return
        name = getattr(dataset, 'dataset_name', None) or getattr(dataset, 'name', None) or type(dataset).__name__
        annos = getattr(dataset, 'annos', None)
        uniq = ''
        if isinstance(annos, list) and annos and isinstance(annos[0], dict):
            keys = [next((k for k in ID_KEYS if k in a), None) for a in annos]
            if None not in keys:
                import hashlib
                ids = sorted(str(a[k]) for a, k in zip(annos, keys))
                # the same fingerprint our own evaluation logs ([DATA] ... ids sha256): two
                # methods scored the same clips exactly when these agree
                uniq = ', %d unique ids, ids sha256 %s' % (
                    len(set(ids)), hashlib.sha256('\n'.join(ids).encode()).hexdigest()[:16])
        print('[run_with_forkserver] DataLoader over %s: %d items%s' % (name, n, uniq), flush=True)

    tud.DataLoader.__init__ = init


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: run_with_forkserver.py [--local-rank=N] <script.py> [args...]')

    method = os.environ.get('GRAM_MP_CTX', 'forkserver')
    if method not in multiprocessing.get_all_start_methods():
        sys.exit('FATAL: multiprocessing start method %r is unavailable here (have: %s).'
                 % (method, ', '.join(multiprocessing.get_all_start_methods())))
    # force=True because torch may already have set 'fork' as a side effect of being imported
    # by something earlier in the launcher chain.
    multiprocessing.set_start_method(method, force=True)
    got = multiprocessing.get_start_method()
    if got != method:
        sys.exit('FATAL: asked for start method %r, got %r.' % (method, got))

    script, rest = find_script(sys.argv[1:])
    if script is None:
        sys.exit('FATAL: no existing .py file among %r (cwd is %s). torch.distributed.launch\n'
                 '       prepends --local-rank=N, so the script is not necessarily the first\n'
                 '       argument.' % (sys.argv[1:], os.getcwd()))
    print('[run_with_forkserver] start method %s, running %s %s'
          % (got, script, ' '.join(rest)), flush=True)

    # Their run.py reads sys.argv through utils/args.py and expects argv[0] to be itself.
    # --local-rank stays in the arguments: their code needs it.
    sys.argv = [script] + rest
    rows = os.environ.get('VOLUME_CHUNK_ROWS', '')
    if rows:
        if not rows.isdigit() or int(rows) < 1:
            sys.exit('FATAL: VOLUME_CHUNK_ROWS=%r is not a positive row count' % rows)
        # their run.py imports utils.* relative to its own directory (the cwd)
        sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
        chunk_volume_functions(int(rows))
    log_dataset_sizes()
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
