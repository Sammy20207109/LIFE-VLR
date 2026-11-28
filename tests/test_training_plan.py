"""Check published 3B budgets and shared MONET stage dependencies."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run


def options(step):
    return dict(zip(step.options[::2], step.options[1::2]))


class TrainingPlanTests(unittest.TestCase):
    def plan(self, method, *args):
        a = run.arguments(method, list(args))
        return run.build_plan(method, a)

    def test_lvr_paper_budgets_match(self):
        for method in ('lvr', 'lvr_life_vlr'):
            a = run.arguments(method, [])
            self.assertEqual(a.gpus, 8)
            s = options(run.build_plan(method, a)[0])
            for key, value in {'--max_steps': 5000, '--per_device_train_batch_size': 4,
                '--gradient_accumulation_steps': 1, '--max_instance_per_batch': 1,
                '--max_packed_tokens': 16384, '--weight_decay': .1, '--warmup_ratio': .03,
                '--lr_scheduler_type': 'cosine', '--max_grad_norm': 1.,
                '--image_min_pixels': 100352, '--image_max_pixels': 4014080,
                '--seed': 42, '--data_seed': 42, '--random_seed': 42}.items():
                self.assertEqual(s[key], value, (method, key))
        a = options(self.plan('lvr')[0]); b = options(self.plan('lvr_life_vlr')[0])
        for key in ('--max_steps', '--per_device_train_batch_size', '--gradient_accumulation_steps'):
            self.assertEqual(a[key], b[key])

    def test_monet_shared_preparation_is_identical(self):
        a, b = self.plan('monet'), self.plan('monet_life_vlr')
        self.assertEqual(a[:2], b[:2])
        for plan in (a, b):
            stage1, obs, stage2, cache, stage3 = map(options, plan)
            self.assertEqual(stage1['--bsz'], 8)
            self.assertEqual(stage1['--grad_accum_steps'], 2)
            self.assertEqual(stage1['--epochs'], 4)
            self.assertEqual(stage1['--max_steps'], -1)
            shared = stage1['--save_model_path']
            self.assertEqual(stage2['--load_model_path'], shared)
            self.assertEqual(stage3['--load_model_path'], shared)
            self.assertEqual(obs['--load_model_path'], shared)
            self.assertEqual(stage2['--teacher_reps_dir'], obs['--save_model_path'])
            self.assertEqual(cache['--load_model_path'], stage2['--save_model_path'])
            self.assertEqual(stage3['--teacher_latent_dir'], cache['--save_model_path'])
            for step in (stage2, stage3):
                self.assertEqual((step['--bsz'], step['--grad_accum_steps'], step['--max_steps']), (4, 4, 1000))
                self.assertEqual(step['--ce_emphasize_factor'], 4)
                self.assertEqual(step['--lr_scheduler_type'], 'linear')
                self.assertEqual(step['--warmup_steps'], 10)
                self.assertEqual(step['--weight_decay'], .01)
                self.assertEqual(step['--save_freq'], 250)
            self.assertEqual(stage1['--ce_emphasize_factor'], 2)
            self.assertEqual(stage1['--sft_stage2_global_img_tokens'], 1500)
            self.assertEqual(stage3['--sft_stage3_img_tokens'], 2000)
        self.assertNotEqual(options(a[3])['--save_model_path'], options(b[3])['--save_model_path'])

    def test_memory_overrides_preserve_effective_batches(self):
        self.assertEqual(options(self.plan('lvr', '--gpus', '4', '--microbatch', '2')[0])['--gradient_accumulation_steps'], 4)
        plan = self.plan('monet', '--microbatch', '2', '--stage1-microbatch', '4')
        self.assertEqual(options(plan[0])['--grad_accum_steps'], 4)
        self.assertEqual(options(plan[2])['--grad_accum_steps'], 8)
        for method in run.METHODS:
            with self.assertRaises(ValueError):
                self.plan(method, '--microbatch', '3')

    def test_monet_phases_and_explicit_paths(self):
        self.assertEqual(len(self.plan('monet', '--phase', 'prepare')), 2)
        self.assertEqual(len(self.plan('monet_life_vlr', '--phase', 'branch')), 3)
        plan = self.plan('monet', '--shared-dir', 'outputs/shared_custom', '--output', 'outputs/custom')
        self.assertEqual(options(plan[0])['--save_model_path'], '../outputs/shared_custom/stage1')
        self.assertEqual(options(plan[-1])['--save_model_path'], '../outputs/custom/stage3')

    def test_baseline_keeps_requested_batch(self):
        import ast
        tree = ast.parse((ROOT / 'lvr/src/train/train_lvr.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                self.assertFalse(any(isinstance(t, ast.Attribute) and t.attr == 'per_device_train_batch_size' for t in node.targets))

    def test_shared_reuse_and_mismatch(self):
        # All temporary test artifacts stay inside the repository's ignored outputs.
        parent = ROOT / 'outputs' / 'checks'; parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as work:
            work = Path(work); model = work / 'model'; model.mkdir()
            (model / 'config.json').write_text('{}')
            data = work / 'data.json'; data.write_text('[]')
            shared = work / 'shared'
            argv = ['--model', str(model), '--data', str(data), '--images', str(work), '--shared-dir', str(shared), '--phase', 'prepare']
            a = run.arguments('monet', argv); plan = run.build_plan('monet', a); calls = []
            def launch(step):
                calls.append(step.name)
                target = ROOT / 'monet' / str(options(step)['--save_model_path'])
                target.mkdir(parents=True, exist_ok=True)
                if step.name == 'shared.stage1':
                    (target / 'config.json').write_text(json.dumps({'stage': 'sft_stage1', 'monet_completed_updates': 4}))
                    (target / 'model.safetensors').write_bytes(b'test weights')
                    (target / 'tokenizer_config.json').write_text('{}')
                else:
                    (target / 'cache_manifest.json').write_text('{"complete": true}')
            run.prepare_shared(a, plan, launch)
            b = run.arguments('monet_life_vlr', argv)
            run.prepare_shared(b, run.build_plan('monet_life_vlr', b), launch)
            self.assertEqual(calls, ['shared.stage1', 'shared.observations'])
            data.write_text('[{}]')
            with self.assertRaisesRegex(ValueError, 'changed'):
                run.prepare_shared(a, plan, launch)

    def test_shared_artifact_tampering_is_rejected(self):
        parent = ROOT / 'outputs' / 'checks'; parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as work:
            work = Path(work); model = work / 'model'; model.mkdir(); (model / 'config.json').write_text('{}')
            data = work / 'data.json'; data.write_text('[]')
            shared = work / 'shared'
            a = run.arguments('monet', ['--model', str(model), '--data', str(data), '--shared-dir', str(shared), '--phase', 'prepare'])
            plan = run.build_plan('monet', a)
            def launch(step):
                target = ROOT / 'monet' / str(options(step)['--save_model_path']); target.mkdir(parents=True)
                name, value = ('config.json', {'stage': 'sft_stage1', 'monet_completed_updates': 1}) if step.name == 'shared.stage1' else ('cache_manifest.json', {'complete': True})
                (target / name).write_text(json.dumps(value))
                if step.name == 'shared.stage1':
                    (target / 'model.safetensors').write_bytes(b'test weights')
                    (target / 'tokenizer_config.json').write_text('{}')
            run.prepare_shared(a, plan, launch)
            (shared / 'stage1/config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                run.prepare_shared(a, plan, launch)


if __name__ == '__main__':
    unittest.main()
