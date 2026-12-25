"""Read-only CPU audit of saved inference exports against final checkpoints.
No retraining or GPU allocation. Only the JSON audit report is written.
"""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import torch

def unpack(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z['metadata'].tobytes())
        if meta['version']!=1:raise ValueError('Unsupported export version')
        out={};payload=sum(z[k].nbytes for k in z.files if k!='metadata')
        for e in meta['entries']:
            k=e['key']
            if e['storage']=='dense':a=z[k].copy()
            elif e['storage']=='csr':
                a=np.zeros(e['shape'],dtype=z[k+'_values'].dtype)
                values,columns,pointers=(z[k+s] for s in ['_values','_columns','_pointers'])
                assert len(pointers)==a.shape[0]+1 and pointers[0]==0 and pointers[-1]==len(values)==len(columns)
                assert np.all(np.diff(pointers)>=0)
                assert np.all((columns>=0)&(columns<a.shape[1]))
                for row in range(a.shape[0]):
                    lo,hi=pointers[row:row+2];a[row,columns[lo:hi]]=values[lo:hi]
            else:raise ValueError('Unknown storage')
            assert list(a.shape)==e['shape']
            assert e['name'] not in out
            out[e['name']]=torch.from_numpy(a)
        return meta['architecture'],out,payload

def audit(runs):
    runs=runs.resolve()
    def locate(value):
        old=Path(value)
        if old.is_file():return old
        parts=old.parts
        for marker in ['continuity_input',runs.name]:
            if marker in parts:
                i=parts.index(marker)+(marker==runs.name)
                candidate=runs.joinpath(*parts[i:])
                if candidate.is_file():return candidate
        raise FileNotFoundError(value)
    rows=list(csv.DictReader((runs/'continuity_input/results_csv/final_model_sizes.csv').open()))
    source=list(csv.DictReader((runs/'statistics/all_results.csv').open()))
    key=lambda x:(int(x['seed']),x['arm'],float(x['sparsity']))
    ck_rows={key(x):x for x in source}
    assert len(ck_rows)==len(source)==len(rows)==1320,'Expected 1320 unique cases'
    assert len({key(x) for x in rows})==1320 and {key(x) for x in rows}==set(ck_rows)
    baseline={int(x['seed']):int(x['dense_file_B']) for x in rows if x['arm']=='dense'}
    assert len(baseline)==24
    checked=0;denominator_differences=0
    for r in rows:
        ident=key(r)
        dense,csr=locate(r['dense_file']),locate(r['csr_file'])
        assert dense.stat().st_size==int(r['dense_file_B']),(ident,'dense file size')
        assert csr.stat().st_size==int(r['csr_file_B']),(ident,'CSR file size')
        saving=100*(1-csr.stat().st_size/dense.stat().st_size)
        assert math.isclose(saving,float(r['saving_pct']),abs_tol=1e-9),(ident,'saving percentage')
        arch_d,state_d,payload_d=unpack(dense);arch_s,state_s,payload_s=unpack(csr)
        assert arch_d==arch_s and state_d.keys()==state_s.keys(),(ident,'architecture/keys')
        assert payload_d==int(r['dense_payload_B']) and payload_s==int(r['csr_payload_B'])
        ck=torch.load(locate(ck_rows[ident]['checkpoint']),map_location='cpu',weights_only=False)
        reference={**ck['model_state_dict'],'raw_nu':ck['raw_nu']}
        assert state_d.keys()==reference.keys(),(ident,'export includes missing/extra tensors')
        for name,tensor in reference.items():
            for state in [state_d,state_s]:
                assert tensor.dtype==state[name].dtype and torch.equal(tensor,state[name]),(ident,name,'tensor mismatch')
        assert math.isclose(float(state_s['raw_nu'].exp()),float(ck['nu']),rel_tol=1e-6),(ident,'viscosity mismatch')
        assert r['tensors_exact']=='True' and float(r['prediction_max_abs_diff'])==0,(ident,'recorded prediction verification')
        denominator_differences+=dense.stat().st_size!=baseline[ident[0]]
        checked+=1
    return {'passed':True,'cases_checked':checked,'final_checkpoints_and_inference_exports_only':True,'full_file_sizes_include_metadata_and_sparse_indices':True,'dense_and_CSR_tensors_match_final_checkpoint':True,'reported_prediction_checks_all_zero':True,'predictions_recomputed_in_this_audit':False,'dense_encoding_size_differs_from_same_seed_dense_baseline_cases':denominator_differences,'note':'This verifies serialized file storage, not GPU memory. Prediction equality was recorded by original analysis; this audit independently compares every tensor and dtype. No model architecture or shared runtime-code size is included in either export.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('runs_40k_2k'))
    p.add_argument('--report',type=Path,default=Path('model_size_audit.json'))
    a=p.parse_args()
    result=audit(a.runs)
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
