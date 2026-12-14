"""Recreates the exact MaFaulDa portion (113 CSV files) used by the reference model.

Needs internet access to www02.smt.ufrj.br and `pip install remotezip` inside your .venv.
Writes data/mafaulda_raw/ and data/mafaulda_raw/download_manifest.json.
The features cache (data/mafaulda_features.csv) is already included, so this script is
only needed if you want to rebuild features from raw signals.
"""
import os, json
from remotezip import RemoteZip
base='https://www02.smt.ufrj.br/~offshore/mfs/database/mafaulda/'
HERE=os.path.dirname(os.path.abspath(__file__))
out=os.path.join(HERE,'..','data','mafaulda_raw')   # ~1.9 GB, not shipped in the project zip
os.makedirs(out,exist_ok=True)
# portion from each package: spread across subfolders / speeds
plan={
 'normal': 25,
 'imbalance': 24,
 'horizontal-misalignment': 16,
 'vertical-misalignment': 16,
 'underhang': 16,
 'overhang': 16,
}
manifest={}
for pkg, want in plan.items():
    with RemoteZip(base+pkg+'.zip') as z:
        names=[i.filename for i in z.infolist() if i.filename.endswith('.csv')]
        # evenly spaced selection across whole package (covers speeds/subtypes)
        idx=[round(i*(len(names)-1)/(want-1)) for i in range(want)]
        chosen=[names[i] for i in sorted(set(idx))]
        manifest[pkg]={'total_csv_in_package':len(names),'downloaded':chosen}
        for n in chosen:
            dest=os.path.join(out,n)
            if os.path.exists(dest) and os.path.getsize(dest)>1000000:
                print('skip',n); continue
            z.extract(n,out)
            print('got',n,os.path.getsize(dest),flush=True)
with open(os.path.join(out,'download_manifest.json'),'w') as f:
    json.dump(manifest,f,indent=2)
print('DONE')
