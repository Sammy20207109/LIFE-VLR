import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from src.constants import IGNORE_INDEX
GENERIC_QUESTION = 'Answer the original question using the latent information.'
CONTEXTS = ('full', 'question_latent', 'image_latent')

def configure_prompt(config, processor):
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': GENERIC_QUESTION}]}]
    formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    marker = '<|vision_start|><|image_pad|><|vision_end|>'
    if formatted.count(marker) != 1:
        raise ValueError('Expected exactly one native image placeholder in the generic prompt')
    (before, after) = formatted.split(marker)
    config.reader_context_generic_question = GENERIC_QUESTION
    config.reader_context_generic_prefix_ids = processor.tokenizer.encode(before, add_special_tokens=False)
    config.reader_context_generic_suffix_ids = processor.tokenizer.encode(after, add_special_tokens=False)
    config.reader_context_generic_prompt = formatted

def visual_span(config, row):
    starts = torch.nonzero(row.eq(config.vision_start_token_id)).flatten()
    ends = torch.nonzero(row.eq(config.vision_end_token_id)).flatten()
    if len(starts) != 1 or len(ends) != 1 or int(ends[0]) <= int(starts[0]) + 1:
        raise ValueError('The readout context requires exactly one complete image span per sample')
    (start, end) = (int(starts[0]), int(ends[0]))
    if not bool(row[start + 1:end].eq(config.image_token_id).all()):
        raise ValueError('Unexpected tokens inside the visual span')
    return (start, end)

def reader_prefix(config, original, context):
    if context not in CONTEXTS or int(original[-1]) != config.lvr_start_id:
        raise ValueError('Reader prefix requires a known context and a terminal lvr_start')
    if context == 'full':
        return original.clone()
    (start, end) = visual_span(config, original)
    if context == 'question_latent':
        result = torch.cat([original[:start], original[end + 1:]])
        forbidden = (config.image_token_id, config.vision_start_token_id, config.vision_end_token_id)
        if any((bool(result.eq(token).any()) for token in forbidden)):
            raise ValueError('Visual tokens leaked into the question-only reader')
        return result
    before = getattr(config, 'reader_context_generic_prefix_ids', None)
    after = getattr(config, 'reader_context_generic_suffix_ids', None)
    if not before or not after:
        raise ValueError('Missing saved generic question tokenization')
    return torch.cat([original.new_tensor(before), original[start:end + 1], original.new_tensor(after), original.new_tensor([config.lvr_start_id])])

def collapse_teacher_blocks(config, input_ids, labels, attention_mask):
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if input_ids.ndim != 2 or labels.shape != input_ids.shape or attention_mask.shape != input_ids.shape:
        raise ValueError('Readout token IDs, attention masks, and labels must have matching two-dimensional shapes')
    (rows, targets, starts) = ([], [], [])
    for (ids, target, valid) in zip(input_ids, labels, attention_mask):
        (ids, target) = (ids[valid.bool()], target[valid.bool()])
        left = torch.nonzero(ids.eq(config.lvr_start_id)).flatten().tolist()
        right = torch.nonzero(ids.eq(config.lvr_end_id)).flatten().tolist()
        if not left or len(left) != len(right) or any((a >= b for (a, b) in zip(left, right))):
            raise ValueError('Missing/malformed original teacher latent blocks')
        if any((right[index] >= left[index + 1] for index in range(len(left) - 1))):
            raise ValueError('Overlapping teacher latent blocks')
        if bool(target[:left[0]].ne(IGNORE_INDEX).any()):
            raise ValueError('Original generator prompt must not contain teacher answer text')
        if bool(ids[right[-1] + 1:].eq(config.vision_start_token_id).any()):
            raise ValueError('The readout context supports one image-question-answer example per sample')
        if getattr(config, 'reader_context_im_start_id', None) is not None and bool(ids[right[-1] + 1:].eq(config.reader_context_im_start_id).any()):
            raise ValueError('A later chat turn would leak new context into the answer reader')
        rows.append(torch.cat([ids[:left[0] + 1], ids[right[-1]:]]))
        targets.append(torch.cat([target[:left[0] + 1], target[right[-1]:]]))
        starts.append(left[0])
    ids = pad_sequence(rows, batch_first=True, padding_value=config.pad_token_id or 0)
    target = pad_sequence(targets, batch_first=True, padding_value=IGNORE_INDEX)
    lengths = ids.new_tensor([len(row) for row in rows])
    mask = (torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]).long()
    starts = ids.new_tensor(starts)
    return (ids, target, mask, starts, starts + 1)

def reader_embeddings(self, ids, mask, latent_positions, states, visual_bank=None):
    embeddings = self.model.get_input_embeddings()(ids).clone()
    image = ids.eq(self.config.image_token_id) & mask.bool()
    if bool(image.any()):
        if visual_bank is None or int(image.sum()) != visual_bank.shape[0]:
            raise ValueError('Reader image tokens and pre-decoder visual features disagree')
        embeddings = embeddings.masked_scatter(image.unsqueeze(-1).expand_as(embeddings), visual_bank.to(embeddings.dtype))
    elif visual_bank is not None:
        raise ValueError('Question-only reader must not receive visual features')
    rows = torch.arange(len(latent_positions), device=ids.device)[:, None]
    slots = torch.stack([ids.new_tensor(value) for value in latent_positions])
    embeddings[rows, slots] = states.detach().to(embeddings.dtype)
    return embeddings

def answer_ce(self, hidden, labels):
    supervised = labels[:, 1:].ne(IGNORE_INDEX)
    target = labels[:, 1:][supervised]
    if target.numel() == 0:
        raise ValueError('The readout sequence must contain supervised answer tokens')
    hidden = hidden[:, :-1][supervised]
    total = hidden.new_zeros((), dtype=torch.float32)
    for begin in range(0, len(target), 256):
        logits = self.lm_head(hidden[begin:begin + 256]).float()
        total = total + F.cross_entropy(logits, target[begin:begin + 256], reduction='sum')
    return total / len(target)
