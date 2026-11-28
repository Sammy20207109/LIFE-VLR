import torch
from torch.nn.utils.rnn import pad_sequence

def pack(rows, embeddings, pad_id, left=False):
    if left:
        ids = pad_sequence([r.flip(0) for r in rows], batch_first=True, padding_value=pad_id).flip(1)
        emb = pad_sequence([e.flip(0) for e in embeddings], batch_first=True).flip(1)
    else:
        ids = pad_sequence(rows, batch_first=True, padding_value=pad_id)
        emb = pad_sequence(embeddings, batch_first=True)
    lengths = torch.tensor([len(r) for r in rows], device=ids.device)
    indices = torch.arange(ids.size(1), device=ids.device)[None]
    mask = indices >= ids.size(1) - lengths[:, None] if left else indices < lengths[:, None]
    return (ids, emb, mask.long(), lengths)
