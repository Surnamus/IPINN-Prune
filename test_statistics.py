"""Synthetic checks and source-identity checks; no training or scientific results."""
import ast
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import main


class StatisticsTests(unittest.TestCase):
    def test_holm_known_values(self):
        np.testing.assert_allclose(main.holm([.01, .04, .03]), [.03, .06, .06])

    def test_all_ties_have_no_angle_effect(self):
        result = main.friedman(pd.DataFrame(np.ones((6, 4))))
        self.assertEqual(result['p'], 1.)
        self.assertEqual(result['kendall_W'], 0.)
        self.assertEqual(main.signed_p(np.zeros(6)), 1.)

    def test_functions_and_training_files_unchanged(self):
        manifest=json.loads((main.ROOT/'analysis_sources.json').read_text())
        source=(main.ROOT/'main.py').read_text()
        bodies={hashlib.sha256(ast.get_source_segment(source,n).encode()).hexdigest()
                for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
        for entry in manifest['functions']:
            self.assertIn(entry['sha256'],bodies,entry['binding'])
        for name,digest in manifest['training_files_sha256'].items():
            self.assertEqual(hashlib.sha256((main.ROOT/name).read_bytes()).hexdigest(),digest,name)

    def test_seed_aggregation_and_incomplete_design(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=Namespace(output=Path(temporary),seeds=list(range(2022,2028)),
                           sparsities=[.2,.8],angles=[0.,45.,90.,135.],
                           models=['model1','model2','random','dense'],
                           criteria=main.ROOT/'analysis_criteria.json',permutations=9)
            records=[]
            for c in main.cases(args):
                error=.0001*(1+.02*(c['seed']-2022)+.1*c['sparsity']+.03*(c['angle'] or 0)/135)
                records.append(dict(seed=c['seed'],arm=c['arm'],sparsity=c['sparsity'],
                                    nu=float(main.NU_TRUE)+error,abs_err_lbfgs=error,
                                    stage='lbfgs',protocol={'synthetic_test':True}))
            # Explicit synthetic size fixture in a temporary directory, not measured model files.
            sizes=pd.DataFrame([dict(arm=r['arm'],seed=r['seed'],sparsity=r['sparsity'],
                                     dense_file_B=100,csr_file_B=80,saving_pct=20,
                                     prediction_max_abs_diff=0,tensors_exact=True) for r in records])
            with contextlib.redirect_stdout(io.StringIO()):
                report=main.run_previous_analyses(args,records,[],sizes,historical=True)
            self.assertEqual(report['statistics_status'],'complete')
            self.assertEqual(report['angle_seed_friedman']['n_blocks'],6)
            table=pd.read_csv(args.output/'statistics/final_statistics/seed_wilcoxon_holm.csv')
            self.assertTrue(table.n_seeds.eq(6).all())
            self.assertEqual(table.groupby('family').size().to_dict(),{'ablations_seed':9,'angles_seed':6})
            aggregate=pd.read_csv(args.output/'statistics/final_statistics/seed_aggregate_log_errors.csv')
            expected=np.mean([np.log10(r['abs_err_lbfgs']) for r in records if r['seed']==2022 and r['arm']=='th45'])
            self.assertEqual(float(aggregate.loc[aggregate.seed.eq(2022),'th45'].iloc[0]),expected)
            with contextlib.redirect_stdout(io.StringIO()):
                partial=main.run_previous_analyses(args,records[1:],[],sizes,historical=True)
            self.assertFalse(partial['complete'])
            self.assertFalse((args.output/'statistics/final_statistics/seed_wilcoxon_holm.csv').exists())
            self.assertEqual(partial['missing_sparse_cells'],1)

    def test_original_export_round_trip_with_main_architecture(self):
        with tempfile.TemporaryDirectory() as temporary:
            model=main.IPINN().eval()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.ndim==2:
                        parameter.view(-1)[::2]=0
            raw_nu=torch.tensor(-4.83)
            path=Path(temporary)/'synthetic_model.npz'
            main.save_model(path,model.state_dict(),raw_nu,True)
            loaded,restored_nu=main.load_model(path)
            self.assertTrue(torch.equal(raw_nu,restored_nu))
            for name,value in model.state_dict().items():
                self.assertTrue(torch.equal(value,loaded.state_dict()[name]))
            x=torch.linspace(-1,1,20)[:,None]
            with torch.no_grad():
                self.assertTrue(torch.equal(model(x,x.square()),loaded(x,x.square())))

    def test_seed_paths_are_separate(self):
        args=Namespace(output=Path('/unused'),models=['model1'],seeds=[2022,2023],
                       sparsities=[.8],angles=[45.])
        paths=[c['folder'] for c in main.cases(args)]
        self.assertEqual(len(set(paths)),2)
        self.assertIn('seed2022',str(paths[0]))
        self.assertIn('seed2023',str(paths[1]))


if __name__=='__main__':
    unittest.main()
