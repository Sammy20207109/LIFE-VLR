"""Dependency-free source, anonymity and launch-plan checks."""
import ast
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
files = list(root.rglob('*.py'))
for path in files:
    text = path.read_text()
    compile(text, str(path.relative_to(root)), 'exec')
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r'(?:https?://|/(?:volume|home|dockerx|mnt)/|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})', node.value):
                raise AssertionError(f'Identity or concrete address in {path.relative_to(root)}')
for backbone in ('3b', '8b', '27b'):
    for method in ('lvr', 'lvr_life_vlr', 'monet', 'monet_life_vlr'):
        result = subprocess.run([sys.executable, str(root / f'train_{method}.py'), '--backbone', backbone, '--dry-run'],
                                check=True, text=True, capture_output=True)
        lines = result.stdout.strip().splitlines()
        assert len(lines) == (1 if method.startswith('lvr') else 5)
        if method.startswith('monet'):
            shared = 'monet_shared' if backbone == '3b' else 'monet_' + backbone + '_shared'
            suffix = '' if backbone == '3b' else '_' + backbone
            assert '--load_model_path ../outputs/' + shared + '/stage1' in lines[-1]
            assert '--teacher_latent_dir ../outputs/' + method + suffix + '/latents' in lines[-1]
print(f'PASS: {len(files)} Python files; twelve plans; shared Stage1 initialization; source anonymity scan')
