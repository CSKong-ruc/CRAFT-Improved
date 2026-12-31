"""CPU checks for the new experiment path. No data, packages or model weights required."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import fresh
from fresh_env import check_data
from improved.fresh_grid import GRIDS, grid_keys, locked_plan, validation_cells
from improved.fresh_report import build, contrasts, stats


def make_grid():
    # Tied optima check which temporal settings win without archive files.
    return validation_cells({key: 0.5 + key[1]/100 for key in grid_keys()})


def fixture(job, name, seed):
    """Synthetic counts and scores for exercising the report layout, never model results."""
    job.mkdir()
    cells = make_grid()
    plan = locked_plan(cells)
    meta = dict(dataset=name, seed=seed, count=256, smoke=True,
                fingerprint=name, seconds=1., peak_mib=20)
    rows = [dict(**setting, mrr=0.3+seed/10, read_s=1., last_s=1., head_s=1., sequence_s=1.,
                 rank_s=1., features_s=1., inference_s=6.) for setting in plan]
    features = [dict(index=i, name=f"x{i}", changed=1, mrr=.4) for i in range(1,19)]
    fresh.write(job/"validation.json", dict(**meta, cells=cells, plan=plan))
    fresh.write(job/"test.json", dict(**meta, results=rows[:-1], temporal_only=rows[-1], features=features))
    (job/"backbone").mkdir()
    fresh.write(job/"backbone/metrics.json", dict(best_epoch=1, train_seconds=0.5))
    for n in (1,32):
        folder = job / f"head{n}"
        folder.mkdir()
        curves = [dict(epoch=i, train_loss=.8, val_loss=.8, val_mrr=.5) for i in (1,2)] if n==32 else []
        fresh.write(folder/"head.json", dict(loss=[.8,.8], feature_seconds=1., head_seconds=1.,
                                            validation_fingerprint=name, curves=curves))
    return job


class ProtocolTests(unittest.TestCase):
    def test_all_grids_and_locked_choices(self):
        self.assertEqual([len(GRIDS[k]) for k in ("Joint36","Joint216","Joint176")], [36,216,176])
        cells = make_grid()
        self.assertEqual(len(cells), 856)
        self.assertEqual(len(grid_keys()), 484)
        self.assertEqual(sum(r["selected"] for r in cells), 6)
        plan = locked_plan(cells)
        self.assertEqual(len(plan),29)
        self.assertEqual(len({(r["method"],r["negatives"]) for r in plan}),29)
        for r in plan:
            if r["method"] == "ABC":
                self.assertEqual((r["alpha"],r["decay"],r["mix"]), (1.,.25,True))
            if r["method"].startswith("Joint"):
                self.assertEqual((r["alpha"],r["decay"],r["mix"]), (16.,0.,False))

    def test_grid_refuses_changes_and_missing_entries(self):
        cells = make_grid()
        for bad in (cells[:-1], cells + cells[:1], [dict(cells[0], selected=True)] + cells[1:],
                    [dict(cells[0], mrr=.65)] + cells[1:]):
            with self.assertRaises(ValueError):
                locked_plan(bad)

    def test_remove_signs_and_interactions(self):
        d = contrasts(dict(Baseline=.5,A=.6,B=.6,C=.5,AB=.7,AC=.6,BC=.6,ABC=.75))
        self.assertAlmostEqual(d["remove_A"],-.15)
        self.assertAlmostEqual(d["interaction_ABC"],.05)

    def test_macro_pairs_seeds_before_sd(self):
        rows = [dict(seed=s,dataset=n,x=x) for s,n,x in
                [(0,"a",.3),(1,"a",.5),(0,"b",.5),(1,"b",.3)]]
        self.assertAlmostEqual(stats(rows,(),{"all":["a","b"]})[0]["x_sd"],0.)
        self.assertIsNone(stats(rows[:1],(),{"one":["a"]})[0]["x_sd"])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)

    def test_full_report_shape(self):
        jobs = [fixture(self.root/f"{n}-{s}", n, s) for n in fresh.DATASETS for s in fresh.SEEDS]
        summary = self.root/"summary"
        summary.mkdir()
        build(jobs, summary, True)
        expected = {"validation":10272, "test_runs":348, "features":216, "winners":72,
                    "alpha_curve":44, "lambda_curve":32, "interactions":840}
        for file, size in expected.items():
            with (summary/(file+".csv")).open(encoding="utf-8-sig",newline="") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),size,file)
                self.assertTrue(all(r["smoke"]=="True" for r in rows))
        for stem in ("alpha","lambda","heatmap_recent","heatmap_mix","GraphHead"):
            ET.parse(summary/(stem+".svg"))
        self.assertIn("自检",(summary/"REPORT.md").read_text(encoding="utf8"))

    def test_cross_seed_candidate_mismatch(self):
        jobs = [fixture(self.root/str(s),"GoogleLocal",s) for s in (0,1)]
        path = jobs[1]/"test.json"
        fresh.write(path, dict(fresh.read(path),fingerprint="different"))
        with self.assertRaisesRegex(ValueError,"Candidate mismatch"):
            build(jobs, self.root, True)

    def test_receipt_requires_weights_and_unchanged_lock(self):
        dest = self.root/"head1"
        def work():
            dest.mkdir()
            (dest/"head.pkl").write_bytes(b"sample")
        def run():
            return fresh.stage(self.root,"head1",dest,["head.pkl"],{"config":"v1"},work)
        first=run()
        self.assertEqual(first,run())
        (dest/"head.pkl").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            run()
        (dest/"head.pkl").unlink()
        with self.assertRaises(ValueError):
            run()

    def test_resuming_after_last_epoch_preserves_checkpoint(self):
        dest=self.root/"backbone"
        dest.mkdir()
        (dest/"resume.pkl").write_bytes(b"optimizer")
        fresh.write(dest/"metrics.json", {"partial":True})
        def finish():
            self.assertEqual((dest/"resume.pkl").read_bytes(),b"optimizer")
            self.assertFalse((dest/"metrics.json").exists())
            fresh.write(dest/"metrics.json", {"partial":False})
        fresh.stage(self.root,"backbone",dest,["metrics.json"],{},finish)
        self.assertFalse((dest/"resume.pkl").exists())

    def test_changed_experiment_rejected(self):
        fresh.protect_run(self.root, {"mode":"smoke"})
        fresh.protect_run(self.root, {"mode":"smoke"})
        with self.assertRaisesRegex(ValueError,"Inputs changed"):
            fresh.protect_run(self.root, {"mode":"full"})

    def test_no_silent_validation_override(self):
        with patch.object(Path,"exists",return_value=True):
            with self.assertRaisesRegex(ValueError,"val_ns"):
                check_data(["GoogleLocal"])


if __name__=="__main__":
    unittest.main()
