import copy
import torch
from life_vlr.data import LifeVLRCollator, load_training_data, GENERIC_QUESTION
from src.utils import resize_by_token_budget, resize_diff, select_sft_question_images, replace_latent_placeholder_with_img_pad, add_latent_pad_after_auxiliary_img, replace_img_pad_with_latent_pad, build_4d_attn, find_ids_poss, generate_labels_after_multi_token_start
TOKENS = ('<abs_vis_token_pad>', '<abs_vis_token>', '</abs_vis_token>', '<observation>', '</observation>')

def prepare_processor(processor, config, add_tokens=False):
    tok = processor.tokenizer
    if add_tokens:
        tok.add_tokens(list(TOKENS), special_tokens=True)
    values = [tok.convert_tokens_to_ids(t) for t in TOKENS]
    if len(set(values)) != len(values) or any((v is None or v == tok.unk_token_id for v in values)):
        raise ValueError('Missing or aliased MONET special tokens')
    (config.latent_token_id, config.latent_start_token_id, config.latent_end_token_id) = values[:3]
    (config.latent_start_id, config.latent_end_id) = values[1:3]
    (config.observation_start_token_id, config.observation_end_token_id) = values[3:]
    config.answer_start_pattern = tok.encode('<|im_start|>assistant', add_special_tokens=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    config.pad_token_id = tok.pad_token_id
    tok.padding_side = 'right'
    return values

class MonetCollator(LifeVLRCollator):

    def __init__(self, processor, args, stage=None, include_readers=True, include_regions=True):
        super().__init__(processor, args, stage, include_readers)
        self.include_regions = include_regions
        self.combo = args.variant == 'life_vlr'
        image = processor.image_processor
        self.patch = int(getattr(image, 'patch_size', 14))
        self.factor = self.patch * int(getattr(image, 'merge_size', 2))

    def _template(self, conversation, generation=False):
        return self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=generation, enable_thinking=False)

    def _reader_prefix(self, conversation):
        text = self._template(conversation, True)
        role = '<|im_start|>assistant'
        point = text.rfind(role)
        if point < 0:
            raise ValueError('Missing native assistant generation prefix')
        return text[:point + len(role)]

    def _groups(self, conversations):
        from qwen_vl_utils import process_vision_info
        (a, groups, factor) = (self.args, [], self.factor)
        for conversation in conversations:
            kwargs = {'image_patch_size': self.patch} if self.patch != 14 else {}
            (images, videos) = process_vision_info([conversation], **kwargs)
            if videos:
                raise ValueError('MONET SFT expects images, not videos')
            images = images or []
            if self.stage == 'sft_stage2' and a.image_resize == 'clear_question_img':
                (images, _) = resize_diff(images, question_img_max_pixels=1280 * factor * factor, remain_global_max_pixels=800 * factor * factor, remain_per_img_max_pixels=800 * factor * factor, divisor=factor)
            else:
                total = getattr(a, self.stage + '_global_img_tokens', 2000)
                per = getattr(a, self.stage + '_per_img_tokens', 1280)
                if self.stage == 'sft_stage3':
                    total = per = a.sft_stage3_img_tokens
                (images, _) = resize_by_token_budget(images, global_max_pixels=total * factor * factor, per_img_max_pixels=per * factor * factor, divisor=factor)
            groups.append(images)
        return groups

    def __call__(self, examples):
        (a, p, ids) = (self.args, self.processor, self.ids)
        conversations = [x['data'] for x in examples]
        texts = [replace_latent_placeholder_with_img_pad(self._template(c)) for c in conversations]
        groups = self._groups(conversations)
        if self.stage == 'sft_stage2':
            texts = add_latent_pad_after_auxiliary_img(texts, a.latent_size, '<abs_vis_token_pad>')
        elif self.stage == 'sft_stage3':
            texts = replace_img_pad_with_latent_pad(texts, a.latent_size, '<abs_vis_token_pad>')
        images = select_sft_question_images(conversations, groups) if self.stage == 'sft_stage3' else [image for group in groups for image in group]
        packed = dict(p(text=texts, images=images or None, return_tensors='pt', padding=True, do_resize=False))
        tokens = packed['input_ids']
        labels = generate_labels_after_multi_token_start(tokens, self.answer_pattern, ignore_ids=[torch.tensor([ids[k]]) for k in ('end_pad', 'abs_pad', 'abs_end', 'img_pad', 'v_start', 'v_end', 'obs_start', 'obs_end')])
        labels[packed['attention_mask'] == 0] = -100
        result = {'metadata': [x['metadata'] for x in examples]}
        if self.stage == 'sft_stage3':
            result.update({'student_' + k: v for (k, v) in packed.items()})
            result['student_labels'] = labels
            result['student_alignment_poss'] = find_ids_poss(tokens, self.answer_pattern, torch.tensor([ids['abs_pad']]))
            result['observation_poss'] = self._observations(tokens, 1)
        else:
            result.update(packed)
            result['labels'] = labels
            result['observation_poss'] = self._observations(tokens, 0)
            if self.stage == 'sft_stage2':
                special = {k: torch.tensor([v]) for (k, v) in ids.items() if k != 'end_pad'}
                special['ans_start'] = self.answer_pattern
                (mask, _) = build_4d_attn(input_ids=tokens, pad_mask=packed['attention_mask'], token_ids=special, latent_can_see_all_previous=True, return_type='bool')
                result['attention_mask_4d'] = {'full_attention': mask}
        if self.combo and self.stage != 'sft_stage1' and self.include_regions:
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
                    raise ValueError('Missing or misaligned MONET region images')
                if int(tokens[row].eq(ids['abs_pad']).sum()) != len(blocks) * a.latent_size:
                    raise ValueError('Latent slots do not match region blocks')
                counts.append(blocks)
            region = p.image_processor(images=regions, return_tensors='pt', do_resize=False)
            result.update(life_vlr_region_pixel_values=region['pixel_values'], life_vlr_region_grid_thw=region['image_grid_thw'], life_vlr_region_counts=counts)
        if self.combo and self.stage == 'sft_stage3' and self.include_readers:
            result['life_vlr_assistant_starts'] = self._assistant_starts(tokens)
            (question_texts, image_texts) = ([], [])
            for conversation in conversations:
                (question, image_content) = ([], [])
                for turn in conversation:
                    if turn['role'] == 'assistant':
                        break
                    content = [copy.deepcopy(x) for x in turn['content'] if x['type'] != 'image']
                    if content:
                        question.append({'role': turn['role'], 'content': content})
                    if turn['role'] == 'user':
                        image_content.extend((copy.deepcopy(x) for x in turn['content'] if x['type'] == 'image'))
                image_content.append({'type': 'text', 'text': GENERIC_QUESTION})
                question_texts.append(self._reader_prefix(question))
                image_texts.append(self._reader_prefix([{'role': 'user', 'content': image_content}]))
            result['life_vlr_reader_question_latent'] = dict(p(text=question_texts, return_tensors='pt', padding=True))
            result['life_vlr_reader_image_latent'] = dict(p(text=image_texts, images=images or None, return_tensors='pt', padding=True, do_resize=False))
        return result
