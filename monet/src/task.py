import os

def Monet_single_input_images_preprocess_function(sample, dataset_root='', allow_no_observation=False):
    n_img_pad = 0
    n_img = 0
    conversations = sample['data']
    seen_observation = False
    for (i, step) in enumerate(conversations):
        new_step = step.copy()
        if step['role'] == 'system':
            new_step['content'][0]['text'] = 'You are a helpful assistant.'
        seen_assistant_image = False if step['role'] == 'assistant' else None
        for (j, content) in enumerate(new_step['content']):
            if content['type'] == 'image':
                img_file_name = content.pop('image')
                content['image'] = os.path.join(dataset_root, img_file_name)
                if j > 0 and new_step['content'][j - 1]['type'] == 'text' and (step['role'] == 'assistant'):
                    if '<abs_vis_token></abs_vis_token>' not in new_step['content'][j - 1]['text']:
                        return None
                if step['role'] == 'assistant':
                    n_img += 1
                    seen_assistant_image = True
            elif content['type'] == 'text':
                if step['role'] == 'assistant':
                    n_img_pad += content['text'].count('<abs_vis_token></abs_vis_token>')
                    if '<observation>' in content.get('text', '') and (not seen_assistant_image):
                        content['text'] = content['text'].replace('<observation>', '').replace('</observation>', '')
                    if '<observation>' in content.get('text', ''):
                        seen_observation = True
                elif step['role'] == 'user':
                    img_key = 'image'
                    if not sample.get('preserve_boxed_instruction', False):
                        content['text'] = content['text'].replace('\nPut your final answer within \\boxed{}.', '')
            new_step['content'][j] = content
        conversations[i] = new_step
    sample['data'] = conversations
    if n_img != n_img_pad:
        print(f'n_img ({n_img}) != num of <abs_vis_token></abs_vis_token> ({n_img_pad}), discard this sample')
        return None
    if not seen_observation and (not allow_no_observation):
        return None
    return sample
