import re
from qwen_vl_utils import process_vision_info
from src.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_VIDEO_TOKEN, LLAVA_IMAGE_TOKEN, LLAVA_VIDEO_TOKEN, VISION_START_TOKEN, VISION_END_TOKEN, LVR_START_TOKEN, LVR_END_TOKEN, LVR_TOKEN, LVR_LATENT_END_TOKEN, LVR_PLACEHOLDER

def replace_image_tokens(input_string, is_video=False):
    if is_video:
        pattern = '\\n?' + re.escape(LLAVA_VIDEO_TOKEN) + '\\n?'
        replacement = VISION_START_TOKEN + DEFAULT_VIDEO_TOKEN + VISION_END_TOKEN
    else:
        pattern = '\\n?' + re.escape(LLAVA_IMAGE_TOKEN) + '\\n?'
        replacement = VISION_START_TOKEN + DEFAULT_IMAGE_TOKEN + VISION_END_TOKEN
    return re.sub(pattern, replacement, input_string)

def replace_lvr_tokens(input_string, lvr_token_idxs_list, latent_end_token, fixed_num_of_lvr_tokens):
    pattern = '\\n?' + re.escape(LVR_PLACEHOLDER) + '\\n?'
    if re.search(pattern, input_string):
        input_segments = input_string.split(LVR_PLACEHOLDER)[1:]
        output_segments = []
        if fixed_num_of_lvr_tokens is not None:
            for seg in input_segments:
                replacement = LVR_START_TOKEN + LVR_TOKEN * fixed_num_of_lvr_tokens + LVR_END_TOKEN
                output_segments.append(replacement + seg)
        else:
            for (seg, idxs) in zip(input_segments, lvr_token_idxs_list):
                if latent_end_token is not None:
                    replacement = LVR_START_TOKEN + LVR_TOKEN * len(idxs) + LVR_LATENT_END_TOKEN + LVR_END_TOKEN
                else:
                    replacement = LVR_START_TOKEN + LVR_TOKEN * len(idxs) + LVR_END_TOKEN
                output_segments.append(replacement + seg)
        return ''.join(output_segments)
    else:
        return input_string

def llava_to_openai_lvr(conversations, is_video=False, lvr_token_idxs_list=None, latent_end_token=False, fixed_num_of_lvr_tokens=None):
    role_mapping = {'human': 'user', 'gpt': 'assistant'}
    transformed_data = []
    for conversation in conversations:
        transformed_content = replace_image_tokens(conversation['value'], is_video=is_video)
        transformed_content = replace_lvr_tokens(transformed_content, lvr_token_idxs_list, latent_end_token, fixed_num_of_lvr_tokens)
        transformed_entry = {'role': role_mapping.get(conversation['from'], conversation['from']), 'content': transformed_content}
        transformed_data.append(transformed_entry)
    return transformed_data

def pad_sequence(sequences, padding_side='right', padding_value=0):
    assert padding_side in ['right', 'left']
    max_size = sequences[0].size()
    trailing_dims = max_size[1:]
    max_len = max((len(seq) for seq in sequences))
    batch_size = len(sequences)
    output = sequences[0].new_full((batch_size, max_len) + trailing_dims, padding_value)
    for (i, seq) in enumerate(sequences):
        length = seq.size(0)
        if padding_side == 'right':
            output.data[i, :length] = seq
        else:
            output.data[i, -length:] = seq
    return output

def get_image_info(image_path, min_pixel, max_pixel, width, height):
    content = {'type': 'image', 'image': image_path, 'min_pixels': min_pixel, 'max_pixels': max_pixel}
    if width is not None and height is not None:
        content['resized_width'] = width
        content['resized_height'] = height
    messages = [{'role': 'user', 'content': [content]}]
    (image_input, _) = process_vision_info(messages)
    return image_input[0]

def get_video_info(video_path, min_pixels, max_pixels, width, height, fps):
    content = {'type': 'video', 'video': video_path, 'min_pixels': min_pixels, 'max_pixels': max_pixels, 'fps': fps}
    if width is not None and height is not None:
        content['resized_width'] = width
        content['resized_height'] = height
    messages = [{'role': 'user', 'content': [content]}]
    (_, video_input, video_kwargs) = process_vision_info(messages, return_video_kwargs=True)
    return (video_input[0], video_kwargs)
