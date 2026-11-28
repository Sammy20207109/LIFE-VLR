import torch

def _prepare_base_embeddings(self, input_ids, inputs_embeds, pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw):
    if inputs_embeds is None:
        inputs_embeds = self.model.get_input_embeddings()(input_ids)
    if pixel_values is None and pixel_values_videos is None:
        dummy_pixel = torch.zeros(784, 1176, device=self.model.visual.device)
        dummy_grid = torch.tensor([[1, 28, 28]], device=self.model.visual.device)
        dummy_image_embeds = self.model.visual(dummy_pixel.to(self.model.visual.dtype), grid_thw=dummy_grid)
        inputs_embeds = inputs_embeds + dummy_image_embeds.mean() * 0
    if pixel_values is not None:
        image_embeds = torch.cat(self.model.get_image_features(pixel_values, image_grid_thw), dim=0)
        image_mask = input_ids.eq(self.config.image_token_id)
        if image_mask.sum().item() != image_embeds.shape[0]:
            raise ValueError(f'Image features and image tokens do not match: tokens={image_mask.sum().item()}, features={image_embeds.shape[0]}')
        inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1).expand_as(inputs_embeds), image_embeds.to(inputs_embeds.device, inputs_embeds.dtype))
    if pixel_values_videos is not None:
        video_embeds = torch.cat(self.model.get_video_features(pixel_values_videos, video_grid_thw), dim=0)
        video_mask = input_ids.eq(self.config.video_token_id)
        if video_mask.sum().item() != video_embeds.shape[0]:
            raise ValueError(f'Video features and video tokens do not match: tokens={video_mask.sum().item()}, features={video_embeds.shape[0]}')
        inputs_embeds = inputs_embeds.masked_scatter(video_mask.unsqueeze(-1).expand_as(inputs_embeds), video_embeds.to(inputs_embeds.device, inputs_embeds.dtype))
    return inputs_embeds

def _full_position_ids(self, input_ids, attention_mask, image_grid_thw, video_grid_thw, second_per_grid_ts, position_ids):
    if position_ids is not None:
        return position_ids
    (position_ids, rope_deltas) = self.model.get_rope_index(input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts=second_per_grid_ts, attention_mask=attention_mask)
    self.model.rope_deltas = rope_deltas
    return position_ids
