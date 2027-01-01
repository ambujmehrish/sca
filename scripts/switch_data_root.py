#!/usr/bin/env python3
"""Point DATA_ROOT in sca_env.rc at the preserved copy of the datasets (asked for by the user on
1 Jan 2027, after scripts/check_data_switch.py found every file the jobs read in the copy).

    python3 scripts/switch_data_root.py --rc <sca_env.rc> --new-root <dir> [--report FILE]

Rewrites exactly one line, the assignment of DATA_ROOT, and nothing else. The file as it was is
kept beside it as <rc>.bak.<date>. Refuses if the file assigns DATA_ROOT not exactly once (it
would not be clear which assignment the jobs end up with). Already pointing at the new root is
not an error and changes nothing.
"""
import argparse
import datetime
import os
import re
import shutil
import sys

LINE = re.compile(r'^(\s*)(export\s+)?DATA_ROOT=(.*)$')


def value_of(rest):
    """The assigned path: quotes and a trailing comment removed."""
    v = rest.split(' #', 1)[0].split('\t#', 1)[0].strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
        v = v[1:-1]
    return v


def rewrite(text, new_root, stamp):
    """-> (new text or None if unchanged, old value). Raises ValueError unless DATA_ROOT is
    assigned exactly once."""
    lines = text.split('\n')
    hits = [i for i, l in enumerate(lines) if LINE.match(l)]
    if len(hits) != 1:
        raise ValueError('DATA_ROOT is assigned %d times in the file (lines %s): not rewriting'
                         % (len(hits), [h + 1 for h in hits]))
    m = LINE.match(lines[hits[0]])
    old = value_of(m.group(3))
    if os.path.normpath(old) == os.path.normpath(new_root):
        return None, old
    lines[hits[0]] = ('%sexport DATA_ROOT=%s   # switched %s from %s (scratch purge); copy checked by '
                      'scripts/check_data_switch.py' % (m.group(1), new_root, stamp, old))
    return '\n'.join(lines), old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rc', required=True)
    ap.add_argument('--new-root', required=True)
    ap.add_argument('--report', default='')
    args = ap.parse_args()
    new_root = os.path.abspath(args.new_root)
    stamp = datetime.date.today().isoformat()
    out, rc = [], 0
    try:
        if not os.path.isdir(new_root):
            raise ValueError('new root %s is not a directory' % new_root)
        text = open(args.rc).read()
        new_text, old = rewrite(text, new_root, stamp)
        if new_text is None:
            out.append('unchanged: %s already sets DATA_ROOT=%s' % (args.rc, new_root))
        else:
            backup = '%s.bak.%s' % (args.rc, stamp)
            if not os.path.exists(backup):
                shutil.copy2(args.rc, backup)
            tmp = '%s.tmp.%d' % (args.rc, os.getpid())
            with open(tmp, 'w') as f:
                f.write(new_text)
            shutil.copymode(args.rc, tmp)
            os.replace(tmp, args.rc)
            out += ['switched: %s' % args.rc, '  DATA_ROOT was %s' % old, '  DATA_ROOT is  %s' % new_root,
                    'backup: %s' % backup]
    except (ValueError, OSError) as e:
        out.append('NOT SWITCHED: %s' % e)
        rc = 1
    text = '\n'.join(out)
    print(text)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, 'w') as f:
            f.write(text + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
