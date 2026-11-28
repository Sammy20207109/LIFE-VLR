import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run


def options(step):
    return dict(zip(step.options[::2], step.options[1::2]))


class Training27BTests(unittest.TestCase):
    def test_lvr_packing_and_backend(self):
        for method in ('lvr', 'lvr_life_vlr'):
            a = run.arguments(method, ['--backbone', '27b'])
            step, = run.build_plan(method, a)
            value = options(step)
            self.assertEqual(step.module, 'src.native27b.train')
            self.assertEqual(value['--max_steps'], 2500)
            self.assertEqual(value['--per_device_train_batch_size'], 1)
            self.assertEqual(value['--max_instance_per_batch'], 4)
            self.assertTrue(value['--origin_packing'])
            self.assertEqual(value['--formation_layer'], 3)
            self.assertEqual(value['--deepspeed'], '../zero3.json')
            self.assertNotIn('--disable_flash_attn2', value)

    def test_monet_shared_preparation_and_stage_offload(self):
        plans = [run.build_plan(m, run.arguments(m, ['--backbone', '27b']))
                 for m in ('monet', 'monet_life_vlr')]
        self.assertEqual(plans[0][:2], plans[1][:2])
        for plan in plans:
            for index in (0, 2, 4):
                value = options(plan[index])
                self.assertEqual(value['--bsz'], 1)
                self.assertEqual(value['--grad_accum_steps'], 16)
                self.assertEqual(value['--sft_stage2_global_img_tokens'], 768)
                self.assertEqual(value['--sft_stage3_img_tokens'], 1024)
                if index == 0:
                    self.assertEqual(value['--epochs'], 1)
                    self.assertEqual(value['--deepspeed'], '../zero3_cpu.json')
                else:
                    self.assertEqual(value['--max_steps'], 500)
                    self.assertEqual(value['--deepspeed'], '../zero2_cpu.json')

    def test_reader_curriculum_scales_with_duration(self):
        import importlib.util
        # Read only the pure schedule function to keep this test dependency-free.
        import ast
        source = ast.parse((ROOT / 'monet/life_vlr/reader.py').read_text())
        fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'readout_context')
        scope = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<schedule>', 'exec'), scope)
        context = scope['readout_context']
        self.assertEqual([context(i, 500) for i in (99, 100, 299, 300)],
                         ['full', 'question_latent', 'question_latent', 'image_latent'])
        self.assertEqual([context(i) for i in (199, 200, 599, 600)],
                         ['full', 'question_latent', 'question_latent', 'image_latent'])


if __name__ == '__main__':
    unittest.main()
