"""Validate exact distribution equivalence and the full 24-seed inference path; no training."""
import contextlib,io,json,math,tempfile,unittest
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import main

def exhaustive(values,alternative):
    v=np.asarray(values,float);v=v[v!=0]
    if not len(v):return 1.
    ranks=stats.rankdata(np.abs(v))
    signs=((np.arange(2**len(v))[:,None]>>np.arange(len(v)))&1)
    possible=signs@ranks;observed=ranks[v>0].sum()
    lower=float((possible<=observed).mean());upper=float((possible>=observed).mean())
    return lower if alternative=='less' else upper if alternative=='greater' else min(1.,2*min(lower,upper))

class ExactDPTests(unittest.TestCase):
    def test_matches_exhaustive_with_ties_and_zeros(self):
        rng=np.random.default_rng(8042)
        for n in [1,2,3,6,9,12]:
            for _ in range(10):
                v=rng.integers(-4,5,size=n)
                for alternative in ['less','greater','two-sided']:
                    self.assertEqual(main.signed_p(v,alternative),exhaustive(v,alternative))
    def test_24_seed_analytic_tails(self):
        values=np.arange(1,25)
        self.assertEqual(main.signed_p(values),2/(2**24))
        self.assertEqual(main.signed_p(values,'greater'),1/(2**24))
        self.assertEqual(main.signed_p(-values,'less'),1/(2**24))
        self.assertEqual(main.signed_p(np.zeros(24)),1.)
    def test_24_seed_tied_rank_binomial_distribution(self):
        values=np.r_[np.ones(12),-np.ones(12)]
        tail=sum(math.comb(24,k) for k in range(13))/(2**24)
        self.assertEqual(main.signed_p(values,'less'),tail)
        self.assertEqual(main.signed_p(values,'greater'),tail)
        self.assertEqual(main.signed_p(values),1.)
    def test_counts_do_not_overflow_above_64_pairs(self):
        self.assertEqual(main.signed_p(np.arange(1,102)),2/(2**101))
    def test_default_design_is_24_seeds_and_1320_cases(self):
        c=json.loads((main.ROOT/'experiment.json').read_text())
        self.assertEqual((c['seed_start'],c['seed_count']),(2022,24))
        args=Namespace(output=Path('/unused'),seeds=list(range(2022,2046)),sparsities=c['sparsities'],angles=c['angles'],models=c['models'])
        cases=list(main.cases(args))
        self.assertEqual(len(cases),1320)
        self.assertEqual(len({str(c['folder']) for c in cases}),1320)
    def test_24_seed_end_to_end_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=Namespace(output=Path(temporary),seeds=list(range(2022,2046)),sparsities=[.3,.9],angles=[0.,45.,90.,135.],models=['model1','model2','random','dense'],criteria=main.ROOT/'analysis_criteria.json',permutations=9)
            records=[]
            for c in main.cases(args):
                shift={'m2':.08,'random':.15,'dense':.02}.get(c['arm'],0.)
                error=.00001*(1+.02*(c['seed']-2022)+.1*c['sparsity']+.03*(c['angle'] or 0)/135+shift)
                records.append(dict(seed=c['seed'],arm=c['arm'],sparsity=c['sparsity'],nu=float(main.NU_TRUE)+error,abs_err_lbfgs=error,stage='lbfgs',protocol={'synthetic_test':True}))
            sizes=pd.DataFrame([dict(arm=r['arm'],seed=r['seed'],sparsity=r['sparsity'],dense_file_B=100,csr_file_B=80,saving_pct=20,prediction_max_abs_diff=0,tensors_exact=True) for r in records])
            with contextlib.redirect_stdout(io.StringIO()):
                report=main.run_previous_analyses(args,records,[],sizes,historical=True)
            self.assertEqual(report['statistics_status'],'complete')
            self.assertEqual(report['angle_seed_friedman']['n_blocks'],24)
            table=pd.read_csv(args.output/'statistics/final_statistics/seed_wilcoxon_holm.csv')
            self.assertTrue(table.n_seeds.eq(24).all())
            self.assertEqual(table.groupby('family').size().to_dict(),{'ablations_seed':9,'angles_seed':6})
            eq=pd.read_csv(args.output/'statistics/final_statistics/angle_equivalence_seed.csv')
            self.assertEqual(len(eq),6)
            self.assertTrue(eq.p_tost_holm.between(0,1).all())

if __name__=='__main__':unittest.main()
