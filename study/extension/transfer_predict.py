"""Recompute external PRnet and LDM responses without access to labels or treated RNA."""
import argparse,os,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--models',type=Path,required=True)
a=p.parse_args()
out=a.out.resolve()/'transfer'
root=a.archive.resolve()
home=out/'checkpoints'
home.mkdir(parents=True,exist_ok=True)
if not (home/'models').exists():
    (home/'models').symlink_to(a.models.resolve(),target_is_directory=True)
assert (home/'models').resolve()==a.models.resolve()
os.environ.update(MS=str(root/'study'),PR=str(home),DD=str(root/'design'))
sys.path.insert(0,str(root/'src'))
import external_frozen as prediction
import shutil
(out/'raw').mkdir(exist_ok=True)
shutil.copyfile(root/'raw/external_HepaRG.tsv',out/'raw/external_HepaRG.tsv')
prediction.W=out
prediction.main()
