"""Read-only verification of stored partitions; never regenerates splits."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
def main(with_data=False):
    manifest=json.loads((ROOT/'experiments/configs/dataset_manifest.json').read_text());historical=pd.read_csv(ROOT/'experiments/reproduction/inputs/historical_cv_partitions.csv');matched=0;archives=0
    for e in manifest['datasets']:
        if not e['eligible']:continue
        if with_data:
            sys.path.insert(0,str(ROOT))
            from experiments.protocol.datasets import load_dataset
            from experiments.protocol.infrastructure import validate_dataset,load_splits
            obj=load_dataset(e['dataset'],ROOT/e['local_path']);validate_dataset(obj,e,ROOT/e['local_path'])
        for seed in [7,21,42,84,123]:
            path=ROOT/'experiments/splits/saved_cv_indices'/manifest['protocol_version']/e['dataset']/f'seed_{seed}.npz';meta=json.loads(path.with_suffix('.json').read_text())
            for field in ['dataset','dataset_fingerprint','file_sha256']:assert meta[field]==e[field]
            assert meta['seed']==seed and meta['index_base']==0
            with np.load(path,allow_pickle=False) as z:
                assert set(z.files)=={f'{p}_{i:02d}' for p in ['train','valid'] for i in range(15)}
                for i in range(15):
                    train=z[f'train_{i:02d}'];valid=z[f'valid_{i:02d}'];n=e['n_observations']
                    for a in [train,valid]:assert a.dtype.kind in 'iu' and len(np.unique(a))==len(a) and a.min()>=0 and a.max()<n
                    assert not np.intersect1d(train,valid).size and len(train)+len(valid)==n
                    identity=json.dumps([manifest['protocol_version'],e['dataset'],e['dataset_fingerprint'],seed,i],sort_keys=True,indent=2,allow_nan=False).encode()
                    sha=hashlib.sha256(identity+train.astype('<i8').tobytes()+valid.astype('<i8').tobytes()).hexdigest();assert sha==meta['partitions'][i]['split_id']
                    if seed==42:
                        row=historical[(historical.dataset==e['dataset'])&(historical.repeat==i//5+1)&(historical.fold==i%5+1)].iloc[0]
                        np.testing.assert_array_equal(train,json.loads(row.train_indices));np.testing.assert_array_equal(valid,json.loads(row.test_indices));matched+=1
                for rep in range(3):np.testing.assert_array_equal(np.sort(np.concatenate([z[f'valid_{i:02d}'] for i in range(rep*5,rep*5+5)])),np.arange(n))
            if with_data:load_splits(path,e,obj['y'],verify_regeneration=False)
            archives+=1
    assert archives==85 and matched==255
    print(json.dumps(dict(archives=archives,partitions=archives*15,historical_ordered_pairs_matched=matched,original_data_checked=with_data,split_regeneration=False)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--with-data',action='store_true');main(p.parse_args().with_data)
