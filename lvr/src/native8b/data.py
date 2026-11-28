import copy
import logging
import os
import re
from typing import Optional
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import ujson as json
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset
from src.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IGNORE_INDEX, LLAVA_IMAGE_TOKEN, LVR_END_TOKEN, LVR_LATENT_END_TOKEN, LVR_PLACEHOLDER, LVR_START_TOKEN, LVR_TOKEN, VISION_END_TOKEN, VISION_START_TOKEN
from src.dataset.lvr_sft_dataset_packed import PackedDataset
logger = logging.getLogger(__name__)

def _get_image_info(image_path, min_pixels, max_pixels, width, height):
    content = {'type': 'image', 'image': image_path, 'min_pixels': min_pixels, 'max_pixels': max_pixels}
    if width is not None and height is not None:
        content['resized_width'] = width
        content['resized_height'] = height
    messages = [{'role': 'user', 'content': [content]}]
    (image_input, _) = process_vision_info(messages, image_patch_size=16)
    return image_input[0]

def _replace_image_tokens(text):
    pattern = '\\n*' + re.escape(LLAVA_IMAGE_TOKEN) + '\\n*'
    replacement = VISION_START_TOKEN + DEFAULT_IMAGE_TOKEN + VISION_END_TOKEN
    return re.sub(pattern, replacement, text)

def _replace_lvr_tokens(text, lvr_token_indices, latent_end_token=False):
    pattern = '\\n?' + re.escape(LVR_PLACEHOLDER) + '\\n?'
    if not re.search(pattern, text):
        return text
    segments = text.split(LVR_PLACEHOLDER)[1:]
    output = []
    for (segment, indices) in zip(segments, lvr_token_indices):
        replacement = LVR_START_TOKEN + LVR_TOKEN * len(indices)
        if latent_end_token:
            replacement += LVR_LATENT_END_TOKEN
        replacement += LVR_END_TOKEN
        output.append(replacement + segment)
    return ''.join(output)

def _llava_to_qwen_lvr(conversations, lvr_token_indices, latent_end_token=False):
    role_mapping = {'human': 'user', 'gpt': 'assistant'}
    transformed = []
    for conversation in conversations:
        content = _replace_image_tokens(conversation['value'])
        content = _replace_lvr_tokens(content, lvr_token_indices, latent_end_token=latent_end_token)
        transformed.append({'role': role_mapping.get(conversation['from'], conversation['from']), 'content': content})
    return transformed

def _get_mm_token_type_ids(inputs, input_ids):
    mm_token_type_ids = inputs.get('mm_token_type_ids')
    if mm_token_type_ids is None:
        return torch.zeros_like(input_ids, dtype=torch.long)
    return mm_token_type_ids.to(dtype=torch.long)

def _bbox_to_token_indices(bboxes, image_grid_thw):
    (_, height, width) = image_grid_thw[0].tolist()
    token_indices = []
    for (x0, y0, x1, y1) in bboxes:
        x0_grid = max(0, min(int(np.floor(x0 * width)), width - 1))
        x1_grid = max(0, min(int(np.ceil(x1 * width)), width))
        y0_grid = max(0, min(int(np.floor(y0 * height)), height - 1))
        y1_grid = max(0, min(int(np.ceil(y1 * height)), height))
        x0_token = x0_grid // 2
        x1_token = (x1_grid + 1) // 2
        y0_token = y0_grid // 2
        y1_token = (y1_grid + 1) // 2
        merged_width = width // 2
        token_indices.append([int(y * merged_width + x) for y in range(y0_token, y1_token) for x in range(x0_token, x1_token)])
    return token_indices

def _process_lvr_sample(sample, *, image_folder, processor, data_args, model_type, latent_end_token=False):
    image_files = sample['image']
    if isinstance(image_files, str):
        image_files = [image_files]
    images = []
    for image_file in image_files:
        if not os.path.exists(image_file) and (not image_file.startswith('http')):
            image_file = os.path.join(image_folder, image_file)
        images.append(_get_image_info(image_file, data_args.image_min_pixels, data_args.image_max_pixels, data_args.image_resized_width, data_args.image_resized_height))
    grid_probe = processor(text=[''], images=images, videos=None, padding=False, do_resize=False, return_tensors='pt')
    lvr_token_indices = _bbox_to_token_indices(sample['bboxes'], grid_probe['image_grid_thw'])
    conversations = copy.deepcopy(_llava_to_qwen_lvr(sample['conversations'], lvr_token_indices, latent_end_token=latent_end_token))
    all_input_ids = []
    all_labels = []
    all_mm_token_type_ids = []
    all_pixel_values = []
    all_image_grid_thw = []
    for index in range(0, len(conversations), 2):
        user_turn = conversations[index]
        assistant_turn = conversations[index + 1]
        assistant_prefill = '<think>\n\n</think>\n\n' if model_type == 'qwen3_5' else ''
        prompt = f"{DEFAULT_IM_START_TOKEN}{user_turn['role']}\n{user_turn['content']}{DEFAULT_IM_END_TOKEN}\n{DEFAULT_IM_START_TOKEN}{assistant_turn['role']}\n{assistant_prefill}"
        response = f"{assistant_turn['content']}{DEFAULT_IM_END_TOKEN}\n"
        if DEFAULT_IMAGE_TOKEN in prompt:
            inputs = processor(text=[prompt], images=images, videos=None, padding=False, do_resize=False, return_tensors='pt')
            prompt_input_ids = inputs['input_ids']
            prompt_mm_token_type_ids = _get_mm_token_type_ids(inputs, prompt_input_ids)
            all_pixel_values.append(inputs['pixel_values'])
            all_image_grid_thw.append(inputs['image_grid_thw'])
        else:
            prompt_input_ids = processor.tokenizer(prompt, add_special_tokens=False, padding=False, return_tensors='pt')['input_ids']
            prompt_mm_token_type_ids = torch.zeros_like(prompt_input_ids, dtype=torch.long)
        response_input_ids = processor.tokenizer(response, add_special_tokens=False, padding=False, return_tensors='pt')['input_ids']
        response_mm_token_type_ids = torch.zeros_like(response_input_ids, dtype=torch.long)
        input_ids = torch.cat([prompt_input_ids, response_input_ids], dim=1).squeeze(0)
        labels = torch.cat([torch.full_like(prompt_input_ids.squeeze(0), IGNORE_INDEX), response_input_ids.squeeze(0)], dim=0)
        mm_token_type_ids = torch.cat([prompt_mm_token_type_ids, response_mm_token_type_ids], dim=1).squeeze(0)
        all_input_ids.append(input_ids)
        all_labels.append(labels)
        all_mm_token_type_ids.append(mm_token_type_ids)
    input_ids = torch.cat(all_input_ids).long()
    labels = torch.cat(all_labels).long()
    mm_token_type_ids = torch.cat(all_mm_token_type_ids).long()
    data = {'input_ids': input_ids, 'attention_mask': torch.ones_like(input_ids, dtype=torch.long), 'labels': labels, 'mm_token_type_ids': mm_token_type_ids, 'lvr_tokens': [torch.tensor(group, dtype=torch.int) for group in lvr_token_indices], 'pixel_values': torch.cat(all_pixel_values), 'image_grid_thw': torch.cat(all_image_grid_thw), 'input_lengths': torch.tensor([input_ids.size(0)])}
    return data

class IterableSupervisedDatasetLVRQwen3(Dataset):

    def __init__(self, *, data_path, image_folder, ds_name, processor, data_args, model_type, data_rank=0, data_world_size=1, distributed_mode=True, random_seed=None, latent_end_token=False):
        self.raw_data = json.load(open(data_path, 'r'))
        self.image_folder = image_folder
        self.ds_name = ds_name
        self.processor = processor
        self.data_args = data_args
        self.model_type = model_type
        self.data_rank = data_rank
        self.data_world_size = data_world_size
        self.distributed_mode = distributed_mode
        self.worker_distributed = False
        self.worker_id = None
        self.worker_state_key = None
        self._state_dict = {}
        self.latent_end_token = latent_end_token
        if random_seed:
            rng = np.random.default_rng(seed=random_seed)
            rng.shuffle(self.raw_data)

    def __len__(self):
        return len(self.raw_data)

    def load_state_dict(self, state_dict):
        self._state_dict.update(state_dict)

    def _enable_worker_distributed(self):
        if self.distributed_mode and (not self.worker_distributed) and (self.worker_id is not None):
            self.worker_distributed = True
            self.raw_data = self.raw_data[self.worker_id::self.num_workers]

    def __iter__(self):
        self._enable_worker_distributed()
        start_idx = 0
        if self.worker_state_key in self._state_dict and self._state_dict[self.worker_state_key]:
            start_idx = self._state_dict.pop(self.worker_state_key)['current_idx']
        for index in range(start_idx, len(self.raw_data)):
            yield _process_lvr_sample(self.raw_data[index], image_folder=self.image_folder, processor=self.processor, data_args=self.data_args, model_type=self.model_type, latent_end_token=self.latent_end_token)

class PackedDatasetQwen3(PackedDataset):

    @staticmethod
    def split_buffer(buffer, max_tokens, img_start_token_id, img_token_id, img_end_token_id, lvr_token_id, long_seq_threshold, max_instance_per_batch):
        if not long_seq_threshold:
            long_seq_threshold = max_tokens // 2
        sequence_keys = {'input_ids', 'labels', 'attention_mask', 'position_ids', 'mm_token_type_ids', 'data_index'}

        def image_is_split(input_ids, cut_idx):
            if cut_idx >= input_ids.size(0):
                return False
            token = input_ids[cut_idx].item()
            return token in {img_start_token_id, img_token_id, img_end_token_id}
        if buffer['data_index'][-1].item() == 0:
            if buffer['input_ids'].size(0) >= long_seq_threshold:
                cut_id = min(max_tokens, buffer['input_ids'].size(0))
                if image_is_split(buffer['input_ids'], cut_id):
                    return ([], [])
                num_discarded = (buffer['input_ids'][cut_id:] == lvr_token_id).sum().item()
                cut_id_lvr = buffer['lvr_tokens'][0].size(0) - num_discarded
                for key in buffer:
                    if key in sequence_keys:
                        buffer[key] = buffer[key][:cut_id]
                    elif key in {'pixel_values', 'image_flags', 'image_grid_thw'}:
                        pass
                    elif key == 'lvr_tokens':
                        buffer[key][0] = buffer[key][0][:cut_id_lvr]
                    elif key == 'input_lengths':
                        pass
                    else:
                        raise NotImplementedError(f'Unsupported packed key {key!r}: {buffer.keys()}')
                buffer['input_lengths'][0] = buffer['input_ids'].size(0)
                return ([buffer], [])
            return ([], [buffer])
        if buffer['input_ids'].size(0) < max_tokens and buffer['input_lengths'].size(0) < max_instance_per_batch:
            return ([], [buffer])
        if buffer['input_ids'].size(0) < max_tokens and buffer['input_lengths'].size(0) == max_instance_per_batch:
            return ([buffer], [])
        ready = []
        while buffer['input_ids'].size(0) >= max_tokens:
            right = {}
            cut_tokens = buffer['input_lengths'][-1].item()
            cut_pixels = buffer['image_grid_thw'][-1].prod()
            for key in buffer:
                if key in sequence_keys:
                    right[key] = buffer[key][-cut_tokens:]
                    buffer[key] = buffer[key][:-cut_tokens]
                elif key in {'pixel_values', 'image_flags'}:
                    right[key] = buffer[key][-cut_pixels:]
                    buffer[key] = buffer[key][:-cut_pixels]
                elif key in {'lvr_tokens', 'image_grid_thw', 'input_lengths'}:
                    right[key] = buffer[key][-1:]
                    buffer[key] = buffer[key][:-1]
                else:
                    raise NotImplementedError(f'Unsupported packed key {key!r}: {buffer.keys()}')
            if buffer['input_ids'].size(0) >= right['input_ids'].size(0):
                ready.append(buffer)
                buffer = right
            else:
                ready.append(right)
        return (ready, [buffer])

    def update_buffer_list(self, buffer_list, buffer_max_len_list, buffer):
        (ready, unready) = self.split_buffer(buffer, self.max_packed_tokens, self.img_start_token_id, self.img_token_id, self.img_end_token_id, self.lvr_token_id, self.long_seq_threshold, self.max_instance_per_batch)
        buffer_max_len_list.extend(ready)
        for item in unready:
            insert_at = len(buffer_list)
            item_tokens = item['input_ids'].size(0)
            for (index, existing) in enumerate(buffer_list):
                if existing['input_ids'].size(0) < item_tokens:
                    insert_at = index
                    break
            buffer_list.insert(insert_at, item)
        return (buffer_list, buffer_max_len_list)

class PackedDataCollatorForSupervisedDatasetLVRQwen3:

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        if not isinstance(features, list):
            features = [features]
        input_ids = []
        attention_masks = []
        labels = []
        mm_token_type_ids = []
        lvr_tokens = []
        pixel_values = []
        image_grid_thw = []
        for feature in features:
            lengths = feature['input_lengths'].tolist()
            input_ids.extend(torch.split(feature['input_ids'], lengths))
            attention_masks.extend(torch.split(feature['attention_mask'], lengths))
            labels.extend(torch.split(feature['labels'], lengths))
            mm_token_type_ids.extend(torch.split(feature['mm_token_type_ids'], lengths))
            lvr_tokens.extend(feature['lvr_tokens'])
            pixel_values.append(feature['pixel_values'])
            image_grid_thw.append(feature['image_grid_thw'])
        max_length = max((len(sequence) for sequence in input_ids))

        def pad(sequence, value):
            return torch.stack([F.pad(item, (0, max_length - len(item)), value=value) for item in sequence])
        return {'input_ids': pad(input_ids, self.pad_token_id), 'attention_mask': pad(attention_masks, 0), 'labels': pad(labels, IGNORE_INDEX), 'mm_token_type_ids': pad(mm_token_type_ids, 0), 'lvr_tokens': lvr_tokens, 'pixel_values': torch.cat(pixel_values), 'image_grid_thw': torch.cat(image_grid_thw)}

class SupervisedDatasetLVRQwen3(Dataset):

    def __init__(self, records, processor, data_args, model_type):
        self.records = records
        self.processor = processor
        self.data_args = data_args
        self.model_type = model_type

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        (sample, image_folder) = self.records[index]
        data = _process_lvr_sample(sample, image_folder=image_folder, processor=self.processor, data_args=self.data_args, model_type=self.model_type)
        data.pop('input_lengths')
        return data

class DataCollatorForSupervisedDatasetLVRQwen3:

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        max_length = max((item['input_ids'].size(0) for item in examples))

        def pad(key, value):
            return torch.stack([F.pad(item[key], (0, max_length - item[key].size(0)), value=value) for item in examples])
        return {'input_ids': pad('input_ids', self.pad_token_id), 'attention_mask': pad('attention_mask', 0), 'labels': pad('labels', IGNORE_INDEX), 'mm_token_type_ids': pad('mm_token_type_ids', 0), 'lvr_tokens': [group for item in examples for group in item['lvr_tokens']], 'pixel_values': torch.cat([item['pixel_values'] for item in examples]), 'image_grid_thw': torch.cat([item['image_grid_thw'] for item in examples])}

def make_qwen3_lvr_data_module(*, processor, data_args, training_args, model_type, packed=True):
    meta_data = json.load(open(data_args.data_path, 'r'))
    if packed:
        data_rank = dist.get_rank()
        data_world_size = dist.get_world_size()
        datasets = []
        total_data_len = 0
        for meta in meta_data:
            dataset = IterableSupervisedDatasetLVRQwen3(data_path=meta['data_path'], image_folder=meta['image_folder'], ds_name=meta['ds_name'], processor=processor, data_args=data_args, model_type=model_type, data_rank=data_rank, data_world_size=data_world_size, distributed_mode=True, random_seed=data_args.random_seed)
            datasets.append(dataset)
            total_data_len += len(dataset)
        train_dataset = PackedDatasetQwen3(tokenizer=processor.tokenizer, datasets=datasets, data_rank=data_rank, data_world_size=data_world_size, max_packed_tokens=training_args.max_packed_tokens, max_buffer_size=100, long_seq_threshold=training_args.long_seq_threshold, max_instance_per_batch=training_args.max_instance_per_batch)
        collator = PackedDataCollatorForSupervisedDatasetLVRQwen3(processor.tokenizer.pad_token_id)
        return ({'train_dataset': train_dataset, 'eval_dataset': None, 'data_collator': collator}, total_data_len)
    records = []
    for meta in meta_data:
        for sample in json.load(open(meta['data_path'], 'r')):
            records.append((sample, meta['image_folder']))
    train_dataset = SupervisedDatasetLVRQwen3(records, processor, data_args, model_type)
    return ({'train_dataset': train_dataset, 'eval_dataset': None, 'data_collator': DataCollatorForSupervisedDatasetLVRQwen3(processor.tokenizer.pad_token_id)}, len(records))
__all__ = ['make_qwen3_lvr_data_module']
