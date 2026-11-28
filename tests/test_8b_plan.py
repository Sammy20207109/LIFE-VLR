"""Validate native 8B dispatch, paper budgets, and clean inference exports."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run
from tools.prepare_hf_release import prepare


def options(step):
    return dict(zip(step.options[::2], step.options[1::2]))


class EightBPlanTests(unittest.TestCase):
    def test_native_lvr_dispatch_and_budget(self):
        for method in ('lvr', 'lvr_life_vlr'):
            a = run.arguments(method, ['--backbone', '8b'])
            plan = run.build_plan(method, a)
            self.assertEqual(plan[0].module, 'src.native8b.train')
            values = options(plan[0])
            self.assertEqual(values['--profile'], 'base_8b')
            self.assertEqual(values['--max_steps'], 5000)
            self.assertEqual(values['--image_min_pixels'], 131072)
            self.assertEqual(values['--image_max_pixels'], 5242880)
            self.assertEqual(values['--per_device_train_batch_size'], 4)
            self.assertEqual(values['--gradient_accumulation_steps'], 1)
            self.assertNotIn('--coconut', values)
            self.assertEqual(values['--variant'], 'life_vlr' if method.endswith('life_vlr') else 'origin')

    def test_monet_stage_batches_and_shared_pool(self):
        plans = [run.build_plan(method, run.arguments(method, ['--backbone', '8b'])) for method in ('monet', 'monet_life_vlr')]
        self.assertEqual(plans[0][:2], plans[1][:2])
        for plan in plans:
            first, second, third = [options(plan[i]) for i in (0, 2, 4)]
            self.assertEqual((first['--bsz'], first['--grad_accum_steps']), (4, 4))
            for value in (second, third):
                self.assertEqual((value['--bsz'], value['--grad_accum_steps']), (2, 8))
                self.assertEqual(value['--max_steps'], 1000)
                self.assertEqual(value['--load_model_path'], '../outputs/monet_8b_shared/stage1')
            self.assertEqual(first['--epochs'], 4)
            self.assertEqual(first['--profile'], 'base_8b')

    def test_sizes_do_not_share_default_outputs(self):
        for method in run.METHODS:
            three = run.arguments(method, [])
            eight = run.arguments(method, ['--backbone', '8b'])
            self.assertNotEqual(three.output, eight.output)
            self.assertNotEqual(three.model, eight.model)
            if method.startswith('monet'):
                self.assertNotEqual(three.shared_dir, eight.shared_dir)

    def test_inference_export_excludes_training_state(self):
        parent = ROOT / 'outputs/checks'; parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as work:
            work = Path(work); source = work / 'checkpoint'; source.mkdir()
            (source / 'config.json').write_text(json.dumps({'model_type': 'qwen3_vl', '_name_or_path': str(source)}))
            (source / 'tokenizer_config.json').write_text('{}')
            (source / 'model.safetensors').write_bytes(b'test weights')
            (source / 'training_args.bin').write_bytes(b'training state')
            (source / 'trainer_state.json').write_text('{}')
            (source / 'train.log').write_text('training log')
            dest = work / 'release'
            prepare(source, dest, 'lvr_life_vlr', '8b')
            self.assertFalse((dest / 'training_args.bin').exists())
            self.assertFalse((dest / 'trainer_state.json').exists())
            self.assertFalse((dest / 'train.log').exists())
            self.assertNotIn('_name_or_path', json.loads((dest / 'config.json').read_text()))
            self.assertEqual((dest / 'model.safetensors').read_bytes(), b'test weights')


if __name__ == '__main__':
    unittest.main()
