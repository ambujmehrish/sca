"""os.path.exists answered from one directory listing, while a dataset is being built.

The training dataset keeps a clip only if its video and its audio file exist, and asks the
filesystem once per file: 150,154 clips x 2 files, about 15 ms each on the cluster's scratch
filesystem -- 30 to 75 minutes of every training launch, on each of the four ranks. Listing
the two directories once takes seconds and answers the same question.

Same answers, not approximately the same:
  - a name in the listing that is not a symbolic link exists;
  - a symbolic link is passed to the real check (only that knows whether it resolves);
  - a name not in the listing does not exist;
  - any path outside the listed directories goes to the real check unchanged.
Before the listing is used, a sample of present and absent names is compared against the real
check, and any disagreement is an error. The real function is restored on exit.
"""
import contextlib
import os
import random


def _list(directory):
    names, links = set(), set()
    with os.scandir(directory) as it:
        for e in it:
            (links if e.is_symlink() else names).add(e.name)
    return names, links


@contextlib.contextmanager
def listed_dirs(dirs, logger=None, sample=200):
    """Within the block, os.path.exists(<one of dirs>/<name>) is answered from a listing."""
    real = os.path.exists
    tables = {}
    for d in dirs:
        key = os.path.normpath(os.fspath(d))
        if key in tables or not os.path.isdir(key):
            continue
        names, links = _list(key)
        rng = random.Random(0)
        present = rng.sample(sorted(names), min(sample, len(names)))
        absent = ['%s.absent-%d' % (n, i) for i, n in enumerate(present)] or ['absent-0']
        wrong = [n for n in present if not real(os.path.join(key, n))] + \
                [n for n in absent if n not in names and n not in links and real(os.path.join(key, n))]
        if wrong:
            raise RuntimeError('directory listing of %s disagrees with the filesystem for %d of %d '
                               'sampled names (e.g. %s); refusing to use it.'
                               % (key, len(wrong), len(present) + len(absent), wrong[:3]))
        tables[key] = (names, links)
        if logger is not None:
            logger.info('[FAST-EXISTS] %s: %d entries listed (%d symbolic links go to the real check); '
                        '%d sampled names agree with the filesystem'
                        % (key, len(names) + len(links), len(links), len(present) + len(absent)))

    def exists(path):
        try:
            p = os.fspath(path)
        except TypeError:
            return real(path)
        if not isinstance(p, str):
            return real(path)
        head, tail = os.path.split(p)
        table = tables.get(os.path.normpath(head)) if head and tail else None
        if table is None:
            return real(path)
        if tail in table[0]:
            return True
        if tail in table[1]:
            return real(path)
        return False

    if not tables:
        yield
        return
    os.path.exists = exists
    try:
        yield
    finally:
        os.path.exists = real


def media_dirs(d_cfg):
    """The media directories a dataset entry names (the ones its existence filter looks into)."""
    out = []
    for k in ('vision', 'audio'):
        v = d_cfg.get(k) if hasattr(d_cfg, 'get') else None
        if isinstance(v, str) and os.path.isdir(v):
            out.append(v)
    return out
