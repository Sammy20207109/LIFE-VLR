import copy
import json
import torch
from src.task import Monet_single_input_images_preprocess_function
from src.utils import prepare_sft_images_by_sample, select_sft_question_images, replace_latent_placeholder_with_img_pad, add_latent_pad_after_auxiliary_img, replace_img_pad_with_latent_pad, build_4d_attn, find_ids_poss, generate_labels_after_multi_token_start
GENERIC_QUESTION = 'Answer the original question using the latent information.'

def load_training_data(a):
    rows = []
    for path in a.data_path:
        with open(path, encoding='utf-8') as f:
            source = [json.loads(line) for line in f if line.strip()] if path.endswith('.jsonl') else json.load(f)
        for sample in source:
            value = Monet_single_input_images_preprocess_function(copy.deepcopy(sample), dataset_root=a.dataset_root, allow_no_observation=False)
            if value is not None:
                rows.append(value)
    if not rows:
        raise ValueError('No valid MONET observation training samples')
    keys = [(r['metadata']['dataset_name'], str(r['metadata']['sample_id'])) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate sample identities would collide in teacher cache')
    if a.shuffle_train:
        import random
        random.Random(42).shuffle(rows)
    return rows

class LifeVLRCollator:

    def __init__(self, processor, args, stage=None, include_readers=True):
        (self.processor, self.args) = (processor, args)
        self.stage = stage or args.stage
        self.include_readers = include_readers
        self.ids = {name: int(processor.tokenizer.convert_tokens_to_ids(token)) for (name, token) in {'v_start': '<|vision_start|>', 'v_end': '<|vision_end|>', 'img_pad': '<|image_pad|>', 'abs_start': '<abs_vis_token>', 'abs_end': '</abs_vis_token>', 'abs_pad': '<abs_vis_token_pad>', 'obs_start': '<observation>', 'obs_end': '</observation>', 'end_pad': '<|endoftext|>'}.items()}
        self.answer_pattern = torch.tensor(processor.tokenizer.encode('<|im_start|>assistant', add_special_tokens=False))

    def _observations(self, ids, offset):
        starts = find_ids_poss(ids, self.answer_pattern, torch.tensor([self.ids['obs_start']]))
        ends = find_ids_poss(ids, self.answer_pattern, torch.tensor([self.ids['obs_end']]))
        result = []
        for (left, right) in zip(starts, ends):
            if len(left) != len(right):
                raise ValueError('Unmatched observation markers')
            result.append([p for (a, b) in zip(left, right) for p in range(a + offset, b)])
        return result

    def _assistant_starts(self, ids):
        pattern = self.answer_pattern.to(ids.device)
        result = []
        for row in ids:
            matches = (row.unfold(0, len(pattern), 1) == pattern).all(-1).nonzero().flatten()
            if len(matches) != 1:
                raise ValueError('Each training example must contain exactly one assistant response')
            result.append(int(matches[0]) + len(pattern))
        return result

    def _reader_prefix(self, conversation):
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        if not text.endswith('<|im_start|>assistant\n'):
            raise ValueError('Unexpected MONET assistant generation template')
        return text[:-1]

    def __call__(self, examples):
        (a, p, ids) = (self.args, self.processor, self.ids)
        conversations = [example['data'] for example in examples]
        texts = [p.apply_chat_template(c, tokenize=False) for c in conversations]
        texts = [replace_latent_placeholder_with_img_pad(t) for t in texts]
        if self.stage == 'sft_stage2':
            kwargs = dict(global_max_pixels=a.sft_stage2_global_img_tokens * 28 * 28, per_img_max_pixels=a.sft_stage2_per_img_tokens * 28 * 28) if a.image_resize == 'global' else {}
            groups = prepare_sft_images_by_sample(conversations, a.image_resize, **kwargs)
            texts = add_latent_pad_after_auxiliary_img(texts, a.latent_size, '<abs_vis_token_pad>')
            images = [image for group in groups for image in group]
        else:
            groups = prepare_sft_images_by_sample(conversations, 'global', global_max_pixels=a.sft_stage3_img_tokens * 28 * 28, per_img_max_pixels=a.sft_stage3_img_tokens * 28 * 28)
            texts = replace_img_pad_with_latent_pad(texts, a.latent_size, '<abs_vis_token_pad>')
            images = select_sft_question_images(conversations, groups)
        packed = dict(p(text=texts, images=images, return_tensors='pt', padding=True))
        tokens = packed['input_ids']
        labels = generate_labels_after_multi_token_start(tokens, self.answer_pattern, ignore_ids=[torch.tensor([ids[name]]) for name in ('end_pad', 'abs_pad', 'abs_end', 'img_pad', 'v_start', 'v_end', 'obs_start', 'obs_end')])
        result = {'metadata': [ex['metadata'] for ex in examples]}
        if self.stage == 'sft_stage2':
            result.update(packed)
            result['labels'] = labels
            special = {k: torch.tensor([v]) for (k, v) in ids.items() if k != 'end_pad'}
            special['ans_start'] = self.answer_pattern
            (mask, _) = build_4d_attn(input_ids=tokens, pad_mask=packed['attention_mask'], token_ids=special, latent_can_see_all_previous=True, return_type='bool')
            result['attention_mask_4d'] = {'full_attention': mask}
            result['observation_poss'] = self._observations(tokens, 0)
        else:
            result.update({'student_' + key: value for (key, value) in packed.items()})
            result['student_labels'] = labels
            result['student_alignment_poss'] = find_ids_poss(tokens, self.answer_pattern, torch.tensor([ids['abs_pad']]))
            result['observation_poss'] = self._observations(tokens, 1)
        (regions, counts) = ([], [])
        for (row, (conversation, group)) in enumerate(zip(conversations, groups)):
            (pointer, blocks) = (0, [])
            for turn in conversation:
                for item in turn['content']:
                    if item['type'] == 'image':
                        if turn['role'] == 'assistant':
                            regions.append(group[pointer])
                            blocks.append(1)
                        pointer += 1
            if pointer != len(group) or not blocks:
                raise ValueError('Missing/misaligned auxiliary region images')
            count = int(tokens[row].eq(ids['abs_pad']).sum())
            if count != len(blocks) * a.latent_size:
                raise ValueError(f'Latent/region mismatch: {count} slots for {len(blocks)} blocks')
            counts.append(blocks)
        region = p.image_processor(images=regions, return_tensors='pt')
        result['life_vlr_region_pixel_values'] = region['pixel_values']
        result['life_vlr_region_grid_thw'] = region['image_grid_thw']
        result['life_vlr_region_counts'] = counts
        if self.stage == 'sft_stage3' and self.include_readers:
            result['life_vlr_assistant_starts'] = self._assistant_starts(tokens)
            (question_prefixes, image_prefixes) = ([], [])
            for conversation in conversations:
                question = []
                image_content = []
                for turn in conversation:
                    if turn['role'] == 'assistant':
                        break
                    content = [copy.deepcopy(x) for x in turn['content'] if x['type'] != 'image']
                    if content:
                        question.append({'role': turn['role'], 'content': content})
                    if turn['role'] == 'user':
                        image_content.extend((copy.deepcopy(x) for x in turn['content'] if x['type'] == 'image'))
                image_content.append({'type': 'text', 'text': GENERIC_QUESTION})
                question_prefixes.append(self._reader_prefix(question))
                image_prefixes.append(self._reader_prefix([{'role': 'user', 'content': image_content}]))
            result['life_vlr_reader_question_latent'] = dict(p(text=question_prefixes, return_tensors='pt', padding=True))
            result['life_vlr_reader_image_latent'] = dict(p(text=image_prefixes, images=images, return_tensors='pt', padding=True))
        return result
