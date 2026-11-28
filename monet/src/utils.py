import torch
import logging
from typing import List, Union
import math
from PIL import Image
import math

def replace_latent_placeholder_with_img_pad(text, image_pad='<|vision_start|><|image_pad|><|vision_end|>', latent_placeholder='<abs_vis_token></abs_vis_token>', sep_token='<|im_start|>assistant') -> str:
    text = text.split(sep_token)
    res_text = process_multiple_question_img(text[0])
    assistant_texts = text[1:]
    for text in assistant_texts:
        if latent_placeholder in text:
            text = text.replace(image_pad, '')
            text = text.replace(latent_placeholder, image_pad)
        res_text += sep_token + text
    return res_text

def process_multiple_question_img(question_str):
    if '<abs_vis_token></abs_vis_token>' in question_str:
        question_str = question_str.replace('<|vision_start|><|image_pad|><|vision_end|>', '').replace('<abs_vis_token></abs_vis_token>', '<|vision_start|><|image_pad|><|vision_end|>')
    return question_str

def replace_img_pad_with_latent_pad(texts, latent_size, latent_pad_str='<abs_vis_token_pad>'):
    update_texts = []
    latent_pad_strs = latent_pad_str * latent_size
    for (i, text) in enumerate(texts):
        turns = text.split('<|im_start|>assistant')
        upd_text = process_multiple_question_img(turns[0])
        for turn in turns[1:]:
            upd_text += '<|im_start|>assistant' + turn.replace('<|vision_start|><|image_pad|><|vision_end|>', f'<abs_vis_token>{latent_pad_strs}</abs_vis_token>')
        update_texts.append(upd_text)
    return update_texts

def add_latent_pad_after_auxiliary_img(texts, latent_size, latent_pad_str='<abs_vis_token_pad>'):
    update_texts = []
    latent_pad_strs = latent_pad_str * latent_size
    for (i, text) in enumerate(texts):
        turns = text.split('<|im_start|>assistant')
        upd_text = process_multiple_question_img(turns[0])
        for turn in turns[1:]:
            upd_text += '<|im_start|>assistant' + turn.replace('<|vision_start|><|image_pad|><|vision_end|>', f'<|vision_start|><|image_pad|><|vision_end|><abs_vis_token>{latent_pad_strs}</abs_vis_token>')
        update_texts.append(upd_text)
    return update_texts

def find_subsequence(row: torch.Tensor, pattern: Union[torch.Tensor, List[torch.Tensor]], start: int=0) -> int:
    seq_len = row.size(0)
    if isinstance(pattern, torch.Tensor):
        max_pat_len = pattern.size(0)
    elif isinstance(pattern, list):
        max_pat_len = max((pat.size(0) for pat in pattern))
    for start_idx in range(start, seq_len - max_pat_len + 1):
        if isinstance(pattern, torch.Tensor):
            pat_len = pattern.size(0)
            if torch.all(row[start_idx:start_idx + pat_len] == pattern):
                return start_idx
        elif isinstance(pattern, list):
            for pat in pattern:
                if isinstance(pat, torch.Tensor):
                    pat_len = pat.size(0)
                    if torch.all(row[start_idx:start_idx + pat_len] == pat):
                        return start_idx
    return -1

def find_ids_poss(input_ids: torch.Tensor, answer_start_token_pattern: torch.Tensor, ids_tensor_or_list: Union[torch.Tensor, List[torch.Tensor]]) -> List[List[int]]:
    batch_poss = []
    for i in range(input_ids.shape[0]):
        manipulation_result_poss = []
        start_idx = find_subsequence(input_ids[i], answer_start_token_pattern, 0)
        while start_idx != -1:
            start_idx = find_subsequence(input_ids[i], ids_tensor_or_list, start_idx + 1)
            if start_idx != -1:
                manipulation_result_poss.append(start_idx)
        manipulation_result_poss = manipulation_result_poss[:]
        batch_poss.append(manipulation_result_poss)
    return batch_poss

def generate_labels_after_multi_token_start(input_ids: torch.Tensor, start_sequence: torch.Tensor, ignore_ids: List[int]=None) -> torch.Tensor:
    (batch_size, seq_len) = input_ids.shape
    labels = input_ids.clone()
    for b in range(batch_size):
        row = labels[b]
        start_idx = find_subsequence(row, start_sequence)
        if start_idx == -1:
            logging.warning(f"Couldn't find the <|im_start|>assistant, all labels are -100")
            row[:] = -100
        else:
            sub_len = start_sequence.size(0)
            end_of_subseq = start_idx + sub_len
            row[:end_of_subseq] = -100
        for id in ignore_ids:
            row[row == id] = -100
    return labels

def resize_by_token_budget(images, global_max_pixels=2000 * 28 * 28, per_img_max_pixels=1280 * 28 * 28, divisor=28):
    total = sum((img.width * img.height for img in images))
    if total <= global_max_pixels:
        return (images, None)
    ratio = math.sqrt(global_max_pixels / total)
    processed = []
    new_sizes = []
    for img in images:
        (w, h) = (int(img.width * ratio), int(img.height * ratio))
        w = max(divisor, w // divisor * divisor)
        h = max(divisor, h // divisor * divisor)
        if w * h > per_img_max_pixels:
            r = math.sqrt(per_img_max_pixels / (w * h))
            w = max(divisor, int(w * r) // divisor * divisor)
            h = max(divisor, int(h * r) // divisor * divisor)
        processed.append(img.resize((w, h), Image.BICUBIC))
        new_sizes.append((w, h))
    return (processed, new_sizes)

def resize_diff(images, question_img_max_pixels=1280 * 28 * 28, remain_global_max_pixels=800 * 28 * 28, remain_per_img_max_pixels=800 * 28 * 28, divisor=28):
    processed = []
    new_sizes = []
    (question_img_processed, question_img_new_sizes) = resize_by_token_budget([images[0]], global_max_pixels=question_img_max_pixels, per_img_max_pixels=question_img_max_pixels, divisor=divisor)
    processed.append(question_img_processed[0])
    new_sizes.append(question_img_new_sizes[0] if question_img_new_sizes is not None else None)
    (remain_img_processed, remain_img_new_sizes) = resize_by_token_budget(images[1:], global_max_pixels=remain_global_max_pixels, per_img_max_pixels=remain_per_img_max_pixels, divisor=divisor)
    processed.extend(remain_img_processed)
    new_sizes.extend(remain_img_new_sizes if remain_img_new_sizes is not None else [None] * len(remain_img_processed))
    return (processed, new_sizes)

def prepare_sft_images_by_sample(examples, image_resize='global', **resize_kwargs):
    from qwen_vl_utils import process_vision_info
    if image_resize not in ('global', 'clear_question_img'):
        raise ValueError(f'Unsupported image resize mode: {image_resize}')
    resize = resize_by_token_budget if image_resize == 'global' else resize_diff
    images_by_sample = []
    for example in examples:
        (images, _) = process_vision_info([example])
        images = images or []
        (resized, _) = resize(images, **resize_kwargs) if images else ([], None)
        images_by_sample.append(resized)
    return images_by_sample

def select_sft_question_images(examples, images_by_sample):
    if len(examples) != len(images_by_sample):
        raise ValueError('Image groups must match the number of conversations')
    question_images = []
    for (example, images) in zip(examples, images_by_sample):
        keep = []
        for turn in example:
            content = turn.get('content', [])
            if isinstance(content, str):
                continue
            for item in content:
                if 'image' in item or 'image_url' in item:
                    keep.append(turn.get('role') != 'assistant')
        if len(keep) != len(images):
            raise ValueError('Image count does not match the conversation content')
        question_images.extend((image for (image, wanted) in zip(images, keep) if wanted))
    return question_images

def find_segments_1d(ids, token_ids):
    L = ids.numel()
    device = ids.device

    def between(start_pos, end_pos, wanted_id=None):
        s = start_pos + 1
        e = end_pos
        if s >= e:
            return torch.empty(0, dtype=torch.long, device=device)
        if wanted_id is None:
            return torch.arange(s, e, device=device, dtype=torch.long)
        mask = ids[s:e] == wanted_id
        return torch.nonzero(mask, as_tuple=False).squeeze(-1) + s
    v_starts = torch.nonzero(ids == token_ids['v_start'], as_tuple=False).squeeze(-1)
    v_ends = torch.nonzero(ids == token_ids['v_end'], as_tuple=False).squeeze(-1)
    (v_ptr, e_ptr) = (0, 0)
    (Vs, Ve) = ([], [])
    while v_ptr < v_starts.numel() and e_ptr < v_ends.numel():
        if v_starts[v_ptr] < v_ends[e_ptr]:
            Vs.append(v_starts[v_ptr].item())
            Ve.append(v_ends[e_ptr].item())
            v_ptr += 1
            e_ptr += 1
        else:
            e_ptr += 1
    Q_img_idx = between(Vs[0], Ve[0], wanted_id=token_ids['img_pad'])
    if len(Vs) > 0 and len(Ve) > 0:
        Vs = Vs[1:]
        Ve = Ve[1:]
    a_starts = torch.nonzero(ids == token_ids['abs_start'], as_tuple=False).squeeze(-1)
    a_ends = torch.nonzero(ids == token_ids['abs_end'], as_tuple=False).squeeze(-1)
    (a_ptr, b_ptr) = (0, 0)
    (As, Ae) = ([], [])
    while a_ptr < a_starts.numel() and b_ptr < a_ends.numel():
        if a_starts[a_ptr] < a_ends[b_ptr]:
            As.append(a_starts[a_ptr].item())
            Ae.append(a_ends[b_ptr].item())
            a_ptr += 1
            b_ptr += 1
        else:
            b_ptr += 1
    obs_starts_all = torch.nonzero(ids == token_ids['obs_start'], as_tuple=False).squeeze(-1)
    obs_ends_all = torch.nonzero(ids == token_ids['obs_end'], as_tuple=False).squeeze(-1)
    S = []
    n_steps = min(len(Vs), len(As))
    for i in range(n_steps):
        (vs, ve) = (Vs[i], Ve[i])
        (as_, ae) = (As[i], Ae[i])
        I_idx = between(vs, ve, wanted_id=token_ids['img_pad'])
        A_idx = between(as_, ae, wanted_id=token_ids['abs_pad'])
        t_end = Vs[i + 1] if i + 1 < len(Vs) else L
        in_start_win = (obs_starts_all >= ae) & (obs_starts_all < t_end)
        in_end_win = (obs_ends_all > ae) & (obs_ends_all <= t_end)
        o_starts = obs_starts_all[in_start_win]
        o_ends = obs_ends_all[in_end_win]
        O_blocks = []
        (p, q) = (0, 0)
        while p < o_starts.numel() and q < o_ends.numel():
            s_pos = o_starts[p].item()
            e_pos = o_ends[q].item()
            if s_pos < e_pos:
                O_idx = between(s_pos, e_pos, wanted_id=None)
                if O_idx.numel() > 0:
                    O_blocks.append(O_idx)
                p += 1
                q += 1
            else:
                q += 1
        S.append((I_idx, A_idx, O_blocks))
    return (Q_img_idx, S)

def build_4d_attn(input_ids, pad_mask, token_ids, large_neg: float=1e-06, not_mask_image: bool=False, mask_latent: bool=False, observation_tokens_only_see_image_tokens: bool=False, observation_tokens_only_see_latent_tokens: bool=False, observation_tokens_cannot_see_question_image: bool=False, observation_tokens_only_see_question_and_latent: bool=False, latent_can_see_all_previous: bool=True, mask_question_image: bool=False, return_type: str='bool'):
    input_ids = input_ids.cpu()
    pad_mask = pad_mask.cpu()
    (B, L) = input_ids.shape
    device = input_ids.device
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device))
    valid = pad_mask.bool()
    allowed = causal.unsqueeze(0).clone()
    allowed = allowed.repeat(B, 1, 1)
    for b in range(B):
        allowed[b] &= valid[b].unsqueeze(0)
        allowed[b] &= valid[b].unsqueeze(1)
    batch_segs = []
    for b in range(B):
        (Q_img_idx, segs) = find_segments_1d(input_ids[b], token_ids)
        batch_segs.append(segs)
        if not segs:
            continue
        Lb = input_ids.shape[1]
        ids = input_ids[b]
        if mask_question_image:
            allowed[b][:, Q_img_idx] = False
        for (I_idx, A_idx, O_blocks) in segs:
            if A_idx.numel():
                if not latent_can_see_all_previous:
                    allowed[b][A_idx, :] = False
                elif mask_question_image and Q_img_idx is not None and (Q_img_idx.numel() > 0):
                    allowed[b][A_idx.unsqueeze(1), Q_img_idx] = True
                if I_idx.numel():
                    allowed[b][A_idx.unsqueeze(1), I_idx] = True
                n = A_idx.numel()
                ar = torch.arange(n, device=A_idx.device)
                tri = ar.unsqueeze(1) >= ar.unsqueeze(0)
                rows = A_idx.unsqueeze(1).expand(n, n)
                cols = A_idx.unsqueeze(0).expand(n, n)
                allowed[b][rows, cols] = tri
                if I_idx.numel() and (not not_mask_image):
                    not_A = torch.ones(Lb, dtype=torch.bool, device=device)
                    not_A[A_idx] = False
                    not_A_idx = torch.nonzero(not_A, as_tuple=False).squeeze(-1)
                    if not_A_idx.numel():
                        allowed[b][not_A_idx[:, None], I_idx] = False
                if mask_latent:
                    r_idx = torch.arange(Lb, device=device)
                    rows_to_block = (r_idx.unsqueeze(0) > A_idx.unsqueeze(1)).any(dim=0)
                    if rows_to_block.any():
                        allowed[b][rows_to_block.nonzero(as_tuple=False).squeeze(-1)[:, None], A_idx] = False
            if O_blocks and A_idx.numel():
                if observation_tokens_cannot_see_question_image:
                    q_v_starts = torch.nonzero(ids == token_ids['v_start'], as_tuple=False).squeeze(-1)
                    q_v_ends = torch.nonzero(ids == token_ids['v_end'], as_tuple=False).squeeze(-1)
                    if q_v_starts.numel() > 0 and q_v_ends.numel() > 0:
                        question_img_start = q_v_starts[0].item()
                        question_img_end = q_v_ends[0].item()
                        question_img_idx = torch.arange(question_img_start, question_img_end + 1, device=device)
                    else:
                        question_img_idx = None
                else:
                    question_img_idx = None
                if 'ans_start' in token_ids:
                    pat = token_ids['ans_start']
                    if isinstance(pat, torch.Tensor):
                        k = int(pat.numel())
                        ans_start_pos = -1
                        if k == 1:
                            eq = torch.nonzero(ids == pat.item(), as_tuple=False).squeeze(-1)
                            ans_start_pos = int(eq[0].item()) if eq.numel() > 0 else -1
                        else:
                            Lb_local = int(ids.numel())
                            ans_start_pos = -1
                            for s in range(0, Lb_local - k + 1):
                                if torch.equal(ids[s:s + k], pat):
                                    ans_start_pos = s
                                    break
                    else:
                        ans_start_pos = -1
                else:
                    ans_start_pos = -1
                for O_idx in O_blocks:
                    if O_idx.numel() == 0:
                        continue
                    if observation_tokens_only_see_question_and_latent:
                        allowed[b][O_idx, :] = False
                        Lb_local = ids.size(0)
                        ar = torch.arange(Lb_local, device=device)
                        if ans_start_pos != -1:
                            before_ans = ar < ans_start_pos
                        else:
                            before_ans = torch.zeros(Lb_local, dtype=torch.bool, device=device)
                        non_image = (ids != token_ids['img_pad']) & (ids != token_ids['v_start']) & (ids != token_ids['v_end'])
                        question_idx = torch.nonzero(before_ans & non_image, as_tuple=False).squeeze(-1)
                        o_first = int(O_idx[0].item())
                        latent_before_mask = (ids == token_ids['abs_pad']) & (ar < o_first)
                        latent_before_idx = torch.nonzero(latent_before_mask, as_tuple=False).squeeze(-1)
                        if question_idx.numel():
                            allowed[b][O_idx.unsqueeze(1), question_idx] = True
                        if latent_before_idx.numel():
                            allowed[b][O_idx.unsqueeze(1), latent_before_idx] = True
                        n_o = O_idx.numel()
                        ar_o = torch.arange(n_o, device=O_idx.device)
                        tri_o = ar_o.unsqueeze(1) >= ar_o.unsqueeze(0)
                        rows_o = O_idx.unsqueeze(1).expand(n_o, n_o)
                        cols_o = O_idx.unsqueeze(0).expand(n_o, n_o)
                        allowed[b][rows_o, cols_o] = tri_o
                        continue
                    if observation_tokens_only_see_image_tokens:
                        allowed[b][O_idx, :] = False
                        if I_idx.numel():
                            allowed[b][O_idx.unsqueeze(1), I_idx] = True
                    if observation_tokens_only_see_latent_tokens:
                        allowed[b][O_idx, :] = False
                        if not mask_latent and A_idx.numel():
                            allowed[b][O_idx.unsqueeze(1), A_idx] = True
                    if question_img_idx is not None:
                        allowed[b][O_idx.unsqueeze(1), question_img_idx] = False
                    n_o = O_idx.numel()
                    ar_o = torch.arange(n_o, device=O_idx.device)
                    tri_o = ar_o.unsqueeze(1) >= ar_o.unsqueeze(0)
                    rows_o = O_idx.unsqueeze(1).expand(n_o, n_o)
                    cols_o = O_idx.unsqueeze(0).expand(n_o, n_o)
                    allowed[b][rows_o, cols_o] = tri_o
    if return_type == 'bool':
        return (allowed.unsqueeze(1), batch_segs)
    elif return_type == 'additive':
        return ((~allowed.unsqueeze(1)).float() * large_neg, batch_segs)
from typing import List, Tuple, Dict, Any
