import torch

def readout_context(global_step, total_steps=1000):
    step = int(global_step)
    if step < 0:
        raise ValueError('global_step must be nonnegative')
    if step < total_steps // 5:
        return 'full'
    if step < total_steps * 3 // 5:
        return 'question_latent'
    return 'image_latent'

def build_restricted_reader(inputs, latent_output, context, pad_token_id, latent_token_id=None):
    if context not in ('question_latent', 'image_latent'):
        raise ValueError(f'Expected a restricted context, got {context}')
    prefix = inputs[f'life_vlr_reader_{context}']
    original = inputs['student_input_ids']
    original_mask = inputs['student_attention_mask'].bool()
    original_labels = inputs['student_labels']
    starts = inputs['life_vlr_assistant_starts']
    prefix_ids = prefix['input_ids']
    prefix_mask = prefix['attention_mask'].bool()
    batch = original.shape[0]
    if original.shape != original_mask.shape or original.shape != original_labels.shape or prefix_ids.shape != prefix_mask.shape or (prefix_ids.shape[0] != batch) or (len(starts) != batch) or (len(latent_output.ce_patch_pos) != batch) or (len(latent_output.ce_patch_vec) != batch):
        raise ValueError('Inconsistent reader batch, labels, prefixes or latent slots')
    if context == 'question_latent' and any((prefix.get(key) is not None for key in ('pixel_values', 'image_grid_thw'))):
        raise ValueError('The question-only reader prefix must not carry image tensors')
    (sequences, labels, patch_positions, emphasize_positions) = ([], [], [], [])
    for row in range(batch):
        start = int(starts[row])
        if not 0 <= start < original.shape[1] or not bool(original_mask[row, start]):
            raise ValueError(f'Invalid assistant suffix start for sample {row}: {start}')
        old_positions = torch.nonzero(original_mask[row], as_tuple=False).flatten()
        old_positions = old_positions[old_positions >= start]
        head = prefix_ids[row][prefix_mask[row]].to(original.device)
        if head.numel() == 0:
            raise ValueError('Reader prefixes must include an assistant header')
        suffix = original[row].index_select(0, old_positions)
        sequences.append(torch.cat((head, suffix)))
        labels.append(torch.cat((original_labels.new_full((head.numel(),), -100), original_labels[row].index_select(0, old_positions))))
        position_map = {int(old): head.numel() + offset for (offset, old) in enumerate(old_positions.tolist())}
        slots = latent_output.ce_patch_pos[row]
        vectors = latent_output.ce_patch_vec[row]
        if len(slots) != len(vectors) or len(set(slots)) != len(slots):
            raise ValueError(f'Invalid latent slot/vector mapping for sample {row}')
        if any((int(position) not in position_map for position in slots)):
            raise ValueError('A latent feedback slot falls outside the original assistant suffix')
        if latent_token_id is not None:
            if any((int(original[row, int(position)]) != latent_token_id for position in slots)):
                raise ValueError('A latent feedback slot does not point to the latent placeholder token')
        patch_positions.append([position_map[int(position)] for position in slots])
        obs = inputs.get('observation_poss', [[] for _ in range(batch)])[row]
        if any((int(position) not in position_map for position in obs)):
            raise ValueError('An observation position falls outside the original assistant suffix')
        emphasize_positions.append([position_map[int(position)] for position in obs])
    width = max((len(row) for row in sequences))
    ids = original.new_full((batch, width), int(pad_token_id))
    mask = inputs['student_attention_mask'].new_zeros((batch, width))
    targets = original_labels.new_full((batch, width), -100)
    for (row, (sequence, target)) in enumerate(zip(sequences, labels)):
        size = len(sequence)
        ids[row, :size] = sequence
        mask[row, :size] = 1
        targets[row, :size] = target
    result = {'input_ids': ids, 'attention_mask': mask, 'labels': targets, 'latent_mode': False, 'use_cache': False, 'ce_patch_pos': patch_positions, 'ce_patch_vec': latent_output.ce_patch_vec, 'ce_emphasize_poss': emphasize_positions}
    if context == 'image_latent':
        for key in ('pixel_values', 'image_grid_thw'):
            if prefix.get(key) is not None:
                result[key] = prefix[key]
    return result
