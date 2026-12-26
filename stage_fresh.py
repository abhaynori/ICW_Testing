"""Build a new local, immutable-by-convention code snapshot. No cluster operations."""
from pathlib import Path
import hashlib, shutil,sys

base=Path(__file__).resolve().parent
audit=base/'amr_audit_20261222'
manifest=audit/'final.i8Basz/code.sha256'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stage(dest):
    if sha(manifest)!='37c54ab3c4964a35df73b3879f9a4c960b50996aaaa86a945f743552badfc2f3':
        raise ValueError('Wrong historical code manifest')
    dest.mkdir()
    files={}
    for line in manifest.read_text().splitlines():
        h,name=line.split()
        if name.endswith('.py') or name.endswith('LICENSE'):
            if sha(base/name)!=h:
                raise ValueError(name)
            files[name]=base/name
    files['design.json']=audit/'snapshot.BdZIir/amr_placement_20261222_v1/design.json'
    for name in ('fresh_objectives.py','fresh_train.py','test_fresh.py','fresh.sbatch','fresh_protocol.md',
                 'fresh_score.py','check_fresh_cpu.py','quality_reward.py','audit_fresh.py'):
        files[name]=base/name
    for name,src in files.items():
        (dest/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dest/name)
    (dest/'code.sha256').write_text(''.join(f'{sha(dest/k)}  {k}\n' for k in sorted(files)))
    print(dest,sha(dest/'code.sha256'))

if __name__=='__main__':
    stage(Path(sys.argv[1]))
