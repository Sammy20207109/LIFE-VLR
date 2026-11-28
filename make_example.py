"""Create artificial examples to illustrate the two input schemas."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='assets')
    a = p.parse_args()
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    image = Image.new('RGB', (112, 112), 'white')
    ImageDraw.Draw(image).rectangle((28, 28, 84, 84), fill='black')
    image.save(root / 'image.png')
    image.crop((28, 28, 84, 84)).save(root / 'region.png')
    def save(name, value):
        (root / name).write_text(json.dumps(value, indent=2) + '\n')
    save('lvr_train.json', [{'image': 'image.png', 'bboxes': [[.25, .25, .75, .75]],
        'conversations': [{'from': 'human', 'value': '<image>\nWhat color is the square?'},
                          {'from': 'gpt', 'value': '<lvr>The square is black.'}]}])
    # LVR metadata paths are relative to the lvr runtime directory.
    import os
    runtime = Path(__file__).resolve().parent / 'lvr'
    save('lvr_meta.json', [{'ds_name': 'group_0',
        'data_path': os.path.relpath(root.resolve() / 'lvr_train.json', runtime),
        'image_folder': os.path.relpath(root.resolve(), runtime)}])
    save('monet_train.json', [{'metadata': {'dataset_name': 'group_0', 'sample_id': '0'},
        'preserve_boxed_instruction': False,
        'data': [{'role': 'user', 'content': [{'type': 'image', 'image': 'image.png'},
                {'type': 'text', 'text': 'What color is the square?'}]},
                 {'role': 'assistant', 'content': [
                {'type': 'text', 'text': '<abs_vis_token></abs_vis_token>'},
                {'type': 'image', 'image': 'region.png'},
                {'type': 'text', 'text': '<observation>The square is black.</observation> The answer is black.'}]}]}])
    print('Created synthetic images and input-schema examples. Supply training data before running an experiment.')


if __name__ == '__main__':
    main()
