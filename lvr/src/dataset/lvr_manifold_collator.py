class ManifoldDataCollator:

    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, features):
        if not isinstance(features, list):
            features = [features]
        groups = []
        for feature in features:
            if feature['input_lengths'].numel() != 1 or feature['image_grid_thw'].shape[0] != 1:
                raise ValueError('Visual-subspace grounding requires max_instance_per_batch=1 and one image per example')
            regions = feature.get('lvr_tokens')
            if not isinstance(regions, list) or not regions:
                raise ValueError('Each example needs bbox visual-token index groups')
            groups.append([indices.long() for indices in regions])
        batch = self.base_collator(features)
        batch.pop('lvr_tokens', None)
        batch['roi_token_groups'] = groups
        if len(groups) != batch['input_ids'].shape[0]:
            raise ValueError('ROI groups and padded examples lost their correspondence')
        return batch
