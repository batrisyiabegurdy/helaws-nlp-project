"""Optional: download the original pinned dataset as Parquet (requires network)."""
from pathlib import Path
from datasets import load_dataset
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Dataset/01_source'
DATASET='endomorphosis/ipfs_malaysia_laws'
REVISION='fdbc45d753b5936097c27e07bf2803f866a58795'
for config,n in [('laws',1501),('articles',131422)]:
    ds=load_dataset(DATASET,config,revision=REVISION,split='train')
    assert len(ds)==n,(config,len(ds))
    ds.to_parquet(str(OUT/f'{config}.parquet'))
    print(config,len(ds))
