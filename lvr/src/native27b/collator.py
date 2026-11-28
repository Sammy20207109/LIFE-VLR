import torch

class ManifoldDataCollator:

    def __init__(self, base_collator, lvr_start_id, lvr_id):
        self.base_collator = base_collator
        (self.lvr_start_id, self.lvr_id) = (lvr_start_id, lvr_id)

    def __call__(self, features):
        if not isinstance(features, list):
            features = [features]
        groups = []
        for feature in features:
            lengths = feature['input_lengths'].tolist()
            if len(lengths) != len(feature['image_grid_thw']):
                raise ValueError('Original packing needs one image per sample')
            regions = feature['lvr_tokens']
            cursor = 0
            for row in torch.split(feature['input_ids'], lengths):
                count = int(row.eq(self.lvr_start_id).sum())
                selected = regions[cursor:cursor + count]
                cursor += count
                if not count or len(selected) != count:
                    raise ValueError('Packed ROI sections lost their sample boundaries')
                if sum((index.numel() for index in selected)) != int(row.eq(self.lvr_id).sum()):
                    raise ValueError('ROI token counts disagree with the original latent slots')
                groups.append([index.long() for index in selected])
            if cursor != len(regions):
                raise ValueError('Unassigned packed ROI groups')
        batch = self.base_collator(features)
        batch.pop('lvr_tokens', None)
        batch['roi_token_groups'] = groups
        if len(groups) != batch['input_ids'].shape[0]:
            raise ValueError('ROI groups and padded samples lost their correspondence')
        return batch
