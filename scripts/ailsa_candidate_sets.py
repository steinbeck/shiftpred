#!/usr/bin/env python3
"""(Copied from AILSA tooling ~/candidate_sets.py on Sheldon, 2026-11-09; arms extended.)
Recover the candidate structures LSD generated in each iteration of selected benchmark runs.

For every directory under <arm>/<CASE>/analysis/ that holds a compound.lsd:
  - if the run archived its LSD solution file (compound.sol), convert it with `outlsd 5`
    (SMILES, one per solution): this is exactly the candidate set the run generated. A .sol
    without an OUTLSD block (LSD copies its input in first) means no solution was written; it is
    recorded as an empty set, not re-solved;
  - otherwise re-solve a temporary copy with `lucy lsd run` (same LSD install, --timeout cap)
    and convert the result.
Writes <out>/<CASE>/<iteration path with '/' replaced by '__'>.smi and one summary.tsv row per
iteration: case, iteration, source (archived/resolved/failed), solutions, MAXS and MAXT from the
file, truncated (solutions >= MAXS, or the re-solve timed out). Reads no answer key; the
comparison with the truth happens elsewhere. Run on the compute host from ~ with python3 -I:

    cd ~ && python3 -I candidate_sets.py --root <results-root> --out regen_out --timeout 900 <case id> [<case id> ...]
"""
import argparse, glob, json, os, re, shutil, signal, subprocess, tempfile

ARMS = ['case-uat-results-opus5-rest', 'case-uat-results-opus5-baseline', 'case-uat-results',
        'case-uat-results-opus5-paired']


def lsd_limit(txt, key):
    m = re.search(rf'^\s*{key}\s+(\d+)', txt, re.M)
    return int(m.group(1)) if m else None


def outlsd(sol, outlsd_bin):
    # LSD copies its input in front of the solutions; some of those headers make outlsd refuse
    # the file ("This is not a file for OUTLSD"). Feed it only the block from the OUTLSD line on.
    raw = open(sol, 'rb').read()
    i = raw.find(b'\nOUTLSD')
    if i < 0:
        return [], 'no OUTLSD block: LSD wrote no solution'
    try:
        p = subprocess.run([outlsd_bin, '5'], input=raw[i + 1:], capture_output=True, timeout=3600)
    except subprocess.TimeoutExpired:
        return None, 'outlsd timed out after 3600 s (very large solution set)'
    lines = [l for l in p.stdout.decode(errors='ignore').splitlines() if l.strip()]
    return (lines if p.returncode == 0 else None), p.stderr.decode(errors='ignore')[:120]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True, help='folder holding the arm result folders')
    ap.add_argument('--out', required=True)
    ap.add_argument('--timeout', type=int, default=900, help='cap per re-solve, seconds')
    ap.add_argument('--outlsd', default=os.path.expanduser('~/.local/bin/outlsd'))
    ap.add_argument('--lucy', default='lucy', help='CLI used to re-solve (lucy or ailsa)')
    ap.add_argument('--arm-of', default=None, help='TSV: arm<TAB>case; use that arm first for the case')
    ap.add_argument('cases', nargs='+')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = open(os.path.join(a.out, 'summary.tsv'), 'w')
    summary.write('case\titeration\tsource\tsolutions\tMAXS\tMAXT\ttruncated\tnote\n')
    for case in a.cases:
        arms = ARMS
        if a.arm_of:
            pref = {l.split()[1]: l.split()[0] for l in open(a.arm_of) if len(l.split()) == 2}
            if case in pref:
                arms = [pref[case]] + [x for x in ARMS if x != pref[case]]
        dirs = [d for arm in arms for d in glob.glob(os.path.join(a.root, arm, case))]
        if not dirs:
            summary.write(f'{case}\t-\tmissing\t0\t\t\t\tno result folder\n'); continue
        ana = os.path.join(dirs[0], 'analysis')
        os.makedirs(os.path.join(a.out, case), exist_ok=True)
        for lsd in sorted(glob.glob(os.path.join(ana, '**', 'compound.lsd'), recursive=True)):
            it_dir = os.path.dirname(lsd)
            rel = os.path.relpath(it_dir, ana)
            txt = open(lsd, errors='ignore').read()
            maxs, maxt = lsd_limit(txt, 'MAXS'), lsd_limit(txt, 'MAXT')
            sol = os.path.join(it_dir, 'compound.sol')
            smiles, source, note, timed_out = None, 'failed', '', False
            if os.path.exists(sol) and os.path.getsize(sol) > 0:
                if not re.search(r'^OUTLSD\s*$', open(sol, errors='ignore').read(), re.M):
                    # LSD copies its input into the .sol; without an OUTLSD block it found no
                    # solution (or was stopped before writing one). Record as an empty set.
                    smiles, source, note = [], 'archived', 'no OUTLSD block: no solution written'
                else:
                    smiles, err = outlsd(sol, a.outlsd)
                    source = 'archived' if smiles is not None else 'failed'
                    note = '' if smiles is not None else 'outlsd: ' + err
            if smiles is None:
                tmp = tempfile.mkdtemp(prefix='regen_')
                try:
                    shutil.copytree(it_dir, tmp, dirs_exist_ok=True)
                    for f in ('compound.sol', 'solutions.smi'):
                        if os.path.exists(os.path.join(tmp, f)):
                            os.remove(os.path.join(tmp, f))
                    # Own process group, so a timeout kills LSD itself too. Otherwise the orphaned
                    # LSD keeps the output pipes open and the wait hangs until LSD finishes on its
                    # own; many agent-written files set no MAXT.
                    proc = subprocess.Popen(['bash', '-lc', f'{a.lucy} lsd run {tmp}/compound.lsd --timeout {a.timeout} --format json'],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    try:
                        proc.wait(timeout=a.timeout + 60)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    s2 = os.path.join(tmp, 'compound.sol')
                    if os.path.exists(s2) and os.path.getsize(s2) > 0:
                        smiles, err = outlsd(s2, a.outlsd)
                        source = 'resolved' if smiles is not None else 'failed'
                        note = (note + ' | ' if note else '') + (err if smiles is not None and not smiles else
                                                                 '' if smiles is not None else 'outlsd: ' + err)
                    else:
                        note = (note + ' | ' if note else '') + 're-solve produced no solution file'
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
            n = len(smiles or [])
            trunc = bool(timed_out or (maxs and n >= maxs))
            if smiles is not None:
                with open(os.path.join(a.out, case, rel.replace(os.sep, '__') + '.smi'), 'w') as fh:
                    fh.write('\n'.join(smiles) + ('\n' if smiles else ''))
            summary.write(f'{case}\t{rel}\t{source}\t{n}\t{maxs or ""}\t{maxt or ""}\t{trunc}\t{note.strip()}\n')
            summary.flush()
    summary.close()
    print('done ->', a.out)


if __name__ == '__main__':
    main()
