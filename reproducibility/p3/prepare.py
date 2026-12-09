"""Stage exact audited source and two authorized upstream assets, without Drive."""
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent

def digest(data): return hashlib.sha256(data).hexdigest()
def check(data, expected, name):
    if digest(data)!=expected: raise RuntimeError(f'SHA-256 mismatch: {name}; got {digest(data)}, expected {expected}')
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reno',required=True,type=Path,help='Official RENO checkout or original ZIP')
    p.add_argument('--work',required=True,type=Path,help='New runtime directory outside git checkout')
    args=p.parse_args(); root=args.work.resolve()
    if root.exists(): raise SystemExit('Choose a new --work directory (no overwrite).')
    if any(c.isspace() for c in str(root)): raise SystemExit('Choose a path without spaces.')
    manifest=json.loads((HERE/'manifest.json').read_text()); staged={}
    for name,h in manifest['sources'].items():
        staged[name]=check((HERE/'sources'/name).read_bytes(),h,name)
    if args.reno.is_dir():
        for name,h in manifest['assets'].items(): staged[name]=check((args.reno/name).read_bytes(),h,name)
    else:
        with zipfile.ZipFile(args.reno) as z:
            for name,h in manifest['assets'].items():
                matches=[n for n in z.namelist() if n==name or n.endswith('/'+name)]
                if len(matches)!=1: raise RuntimeError(f'Expected one archive entry for {name}, got {matches}')
                staged[name]=check(z.read(matches[0]),h,name)
    root.mkdir(parents=True)
    for name,data in staged.items():
        dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        print('PASS',digest(data),name)
    print('Preparation PASS:',root)
if __name__=='__main__': main()
