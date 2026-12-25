"""40k/2k configuration and independent single-GPU case dispatch; original training is unchanged."""
import argparse,copy,csv,fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
import torch
import main as exp
from run_config import common_parser,normalize,protocol
ROOT=Path(__file__).resolve().parent

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def configuration(cli):
    c=json.loads((ROOT/'experiment.json').read_text())
    count=cli.seed_count if cli.seed_count is not None else c['seed_count']
    if not 1<=count<=101:raise ValueError('Seed count must be 1–101')
    # Preparation/analysis work on login nodes without a GPU; device is not part of protocol hashes.
    device='cuda' if cli.action in ('run-case','run-selected') else 'cpu'
    a=normalize(common_parser().parse_args(['--steps',str(c['adam_steps']),'--pruning-steps',str(c['pruning_steps']),'--lbfgs-iter',str(c['lbfgs_iterations']),'--dataset',str(ROOT/c['dataset']),'--device',device]))
    a.output=Path(cli.output).expanduser().resolve() if cli.output else ROOT/'runs_40k_2k'
    a.seeds=list(range(c['seed_start'],c['seed_start']+count));a.sparsities=c['sparsities'];a.angles=list(map(float,c['angles']));a.models=c['models'];a.criteria=ROOT/c['criteria'];a.permutations=c['permutations'];a.protocol=protocol(a)
    return a,c

def plan_for(a):
    return dict(protocol=a.protocol,seeds=a.seeds,sparsities=a.sparsities,angles=a.angles,models=a.models)

def require_plan(a):
    path=a.output/'plan.json'
    if not path.exists():raise ValueError('Run prepare first using the same --seed-count and --output')
    if json.loads(path.read_text())!=plan_for(a):raise ValueError('Output plan differs from requested settings or source hashes; use a fresh output')

def prepare(a):
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'.prepare.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (a.output/'plan.json').exists():require_plan(a)
        else:write_json(a.output/'plan.json',plan_for(a))
        cases=[{k:str(v) if isinstance(v,Path) else v for k,v in c.items()} for c in exp.cases(a)]
        write_json(a.output/'cases.json',cases)
    return cases

def run_case(a,index):
    require_plan(a);cases=list(exp.cases(a))
    if not 0<=index<len(cases):raise ValueError('Case index out of range')
    case=cases[index];folder=case['folder'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.case.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        single=copy.copy(a);single.seeds=[case['seed']];single.models=[case['model']];single.sparsities=[case['sparsity']];single.angles=[case['angle']] if case['angle'] is not None else a.angles
        reused={s:exp.checkpoint_for(case,s).exists() for s in ['adam','lbfgs']}
        original=exp.subprocess.run
        def timed(cmd,*args,**kwargs):
            stage='adam' if Path(cmd[1]).stem in ('model1','model2','modelbase') else 'lbfgs'
            kwargs['env']={**os.environ,'PYTHONUNBUFFERED':'1'};t=time.perf_counter();code=-1
            try:
                result=original(cmd,*args,**kwargs);code=result.returncode;return result
            except subprocess.CalledProcessError as exc:
                code=exc.returncode;raise
            finally:
                event=dict(stage=stage,seconds=time.perf_counter()-t,returncode=code,command=list(map(str,cmd)),gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__)
                with (folder/'stage_timings.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        exp.subprocess.run=timed;t=time.perf_counter()
        try:exp.train(single)
        finally:exp.subprocess.run=original
        ck=exp.validate_checkpoint(exp.checkpoint_for(case,'lbfgs'),a,case);nu=float(ck['nu']);error=100*abs(nu-.01/math.pi)/(.01/math.pi)
        latest={}
        if (folder/'stage_timings.jsonl').exists():
            for text in (folder/'stage_timings.jsonl').read_text().splitlines():
                row=json.loads(text)
                if row['returncode']==0:latest[row['stage']]=row
        seconds=sum(latest[s]['seconds'] for s in ['adam','lbfgs']) if all(s in latest for s in ['adam','lbfgs']) else None
        metrics=dict(index=index,seed=case['seed'],arm=case['arm'],sparsity=case['sparsity'],nu=nu,relative_error_pct=error,acceptable_1pct=error<=1,preferred_0p1pct=error<=.1,reused_checkpoints=reused,invocation_seconds=time.perf_counter()-t,measured_training_seconds=seconds,gpu=torch.cuda.get_device_name(0),checkpoint=str(exp.checkpoint_for(case,'lbfgs')))
        write_json(folder/'case_metrics.json',metrics);print(json.dumps(metrics,indent=2),flush=True)

def analyze(a):
    require_plan(a)
    with (a.output/'.analysis.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exp.analyze(a)
        rows=[]
        for case in exp.cases(a):
            path=exp.checkpoint_for(case,'lbfgs')
            if not path.exists():continue
            ck=exp.validate_checkpoint(path,a,case);nu=float(ck['nu']);err=100*abs(nu-.01/math.pi)/(.01/math.pi)
            rows.append(dict(seed=case['seed'],arm=case['arm'],sparsity=case['sparsity'],relative_error_pct=err,acceptable_1pct=err<=1,preferred_0p1pct=err<=.1))
        if rows:
            with (a.output/'statistics/accuracy_targets.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def selected_index(a,seed,model,sparsity=None,angle=None):
    if seed not in a.seeds:raise ValueError('Seed outside prepared experiment')
    if model=='model1' and angle is None:raise ValueError('Model1 requires --angle')
    if model!='dense' and sparsity is None:raise ValueError('Sparse model requires --sparsity')
    target=0. if model=='dense' else sparsity
    selected=[i for i,c in enumerate(exp.cases(a)) if c['seed']==seed and c['model']==model and c['sparsity']==target and (model!='model1' or c['angle']==angle)]
    if len(selected)!=1:raise ValueError('Selection does not match exactly one prepared case')
    return selected[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','prepare','run-case','run-selected','analyze'])
    parser.add_argument('--seed-count',type=int)
    parser.add_argument('--output',help='Fresh shared output directory')
    parser.add_argument('--index',type=int,help='One zero-based case index, for run-case')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--model',choices=['model1','model2','random','dense'])
    parser.add_argument('--sparsity',type=float)
    parser.add_argument('--angle',type=float)
    cli=parser.parse_args();a,c=configuration(cli);count=len(list(exp.cases(a)))
    if cli.action=='plan':
        print(json.dumps(dict(seed_start=a.seeds[0],seed_end=a.seeds[-1],seed_count=len(a.seeds),cases_per_seed=count//len(a.seeds),total_cases=count,adam_steps=a.steps,pruning_end=a.pruning_steps,lbfgs_cap=a.lbfgs_iter,acceptable_error_pct=1,preferred_error_pct=.1,output=str(a.output)),indent=2))
    elif cli.action=='prepare':
        prepare(a);print(f'Prepared {count} cases. No training submitted.')
    elif cli.action=='run-case':
        if cli.index is None:parser.error('run-case requires --index')
        run_case(a,cli.index)
    elif cli.action=='run-selected':
        if cli.seed is None or cli.model is None:parser.error('run-selected requires --seed and --model')
        if torch.cuda.device_count()!=1:raise RuntimeError('Each case must see exactly one allocated GPU')
        run_case(a,selected_index(a,cli.seed,cli.model,cli.sparsity,cli.angle))
    else:analyze(a)

if __name__=='__main__':main()
