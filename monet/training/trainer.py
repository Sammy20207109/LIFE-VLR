import gc
import torch
from pathlib import Path
from transformers import Trainer, TrainerCallback
from life_vlr.reader import build_restricted_reader, readout_context
MODEL_KEYS = ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw', 'mm_token_type_ids', 'attention_mask_4d', 'labels')
REGION_KEYS = ('life_vlr_region_pixel_values', 'life_vlr_region_grid_thw', 'life_vlr_region_counts', 'life_vlr_region_features')

def unwrap(model):
    while hasattr(model, 'module'):
        model = model.module
    return model

def model_inputs(batch, stage):
    prefix = 'student_' if stage == 'sft_stage3' else ''
    return {k: batch[prefix + k] for k in MODEL_KEYS if prefix + k in batch}

def latent_only_loss(latents, objective):

    def flatten(items):
        if isinstance(items, (list, tuple)):
            return [v for item in items for v in flatten(item)]
        return [items]
    vectors = flatten(latents)
    gradients = torch.autograd.grad(objective, vectors, retain_graph=True, create_graph=False, allow_unused=True)
    return torch.stack([(v * (g.detach() if g is not None else torch.zeros_like(v))).sum() for (v, g) in zip(vectors, gradients)]).sum()

def load_teacher(directory, metadata, kind, signature):
    result = []
    for item in metadata:
        key = f"{kind}_all_layers_{item['dataset_name']}_{item['sample_id']}.pt"
        path = Path(directory) / key
        if path.parent.resolve() != Path(directory).resolve():
            raise ValueError('Unsafe teacher sample identifier')
        value = torch.load(path, map_location='cpu', weights_only=True)
        if value.get('training_signature') != signature:
            raise ValueError(f'Teacher cache provenance mismatch: {path}')
        result.append(value['latent'].detach())
    return result

class HistogramCallback(TrainerCallback):

    def on_step_end(self, args, state, control, model=None, **kwargs):
        model = unwrap(model)
        config = model.config
        depth = int(getattr(config, 'text_config', config).num_hidden_layers)
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        device = next(model.parameters()).device if distributed and torch.distributed.get_backend() == 'nccl' else 'cpu'
        increment = torch.zeros(depth + 1, dtype=torch.long, device=device)
        for (layer, count) in model.pop_life_vlr_formation_counts().items():
            if not 1 <= int(layer) < depth or int(count) < 0:
                raise ValueError('Invalid formation-layer selection histogram')
            increment[int(layer)] += int(count)
        if distributed:
            torch.distributed.all_reduce(increment)
        counts = dict(getattr(config, 'life_vlr_formation_layer_counts', {}))
        stages = dict(getattr(config, 'life_vlr_stage_layer_counts', {}))
        current = dict(stages.get(config.stage, {}))
        for (layer, count) in enumerate(increment.cpu().tolist()):
            if not 1 <= layer < depth:
                continue
            key = str(layer)
            counts[key] = int(counts.get(key, 0)) + count
            current[key] = int(current.get(key, 0)) + count
        stages[config.stage] = current
        config.life_vlr_formation_layer_counts = counts
        config.life_vlr_stage_layer_counts = stages
        config.life_vlr_completed_updates = int(state.global_step)
        if any(counts.values()):
            config.life_vlr_formation_layer_mode = min(range(1, depth), key=lambda k: (-counts[str(k)], k))
        return control

    def on_save(self, args, state, control, model=None, **kwargs):
        self.save(args, state, model, True)
        return control

    def on_train_end(self, args, state, control, model=None, **kwargs):
        self.save(args, state, model, False)
        return control

    @staticmethod
    def save(args, state, model, checkpoint):
        if not state.is_world_process_zero:
            return
        from .cache import atomic_json
        config = unwrap(model).config
        payload = {k: getattr(config, k, None) for k in ('life_vlr_formation_layer_counts', 'life_vlr_formation_layer_mode', 'life_vlr_completed_updates', 'life_vlr_stage_layer_counts')}
        destination = Path(args.output_dir)
        atomic_json(destination / 'FORMATION_LAYER_COUNTS.json', payload)
        if checkpoint:
            atomic_json(destination / f'checkpoint-{state.global_step}' / 'FORMATION_LAYER_COUNTS.json', payload)

class MonetTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self._metrics = {}
        if self.args.variant == 'life_vlr':
            self.add_callback(HistogramCallback())

    def record(self, name, value):
        (total, count) = self._metrics.get(name, (0.0, 0))
        self._metrics[name] = (total + float(value.detach() if isinstance(value, torch.Tensor) else value), count + 1)

    def log(self, logs, *args, **kwargs):
        logs = dict(logs)
        for (name, (total, count)) in self._metrics.items():
            logs[name] = total / count
        self._metrics.clear()
        return super().log(logs, *args, **kwargs)

    def cleanup(self):
        interval = self.args.memory_cleanup_steps
        step = self.state.global_step
        if interval > 0 and step > 0 and (step % interval == 0) and (getattr(self, '_cleanup_step', None) != step):
            self._cleanup_step = step
            gc.collect()
            torch.cuda.empty_cache()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        a = self.args
        stage = a.stage
        combo = a.variant == 'life_vlr'
        full = model_inputs(inputs, stage)
        if stage == 'sft_stage1':
            result = model(**full, latent_mode=False, use_cache=False, loss_type=['ce'], ce_emphasize_poss=inputs['observation_poss'], ce_emphasize_factor=a.ce_emphasize_factor, compute_emphasize_acc=True)
            loss = result.loss
            self.record('student_ce_loss', loss)
        else:
            latent = {k: v for (k, v) in full.items() if k != 'labels'}
            if combo:
                latent.update({k: inputs[k] for k in REGION_KEYS if k in inputs})
            model.gradient_checkpointing_disable()
            output = model(**latent, latent_mode=True, loss_type=[], return_dict=True, output_hidden_states=False)
            if a.gradient_checkpointing:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            full.update(latent_mode=False, use_cache=False, ce_patch_pos=output.ce_patch_pos, ce_patch_vec=output.ce_patch_vec, ce_emphasize_poss=inputs['observation_poss'], ce_emphasize_factor=a.ce_emphasize_factor, compute_emphasize_acc=True, loss_type=['ce'])
            if stage == 'sft_stage2':
                if a.alignment_weight != 0:
                    full.update(alignment_poss=inputs['observation_poss'], teacher_hidden_states_for_alignment=load_teacher(a.teacher_reps_dir, inputs['metadata'], 'rep', a.teacher_cache_signature))
                    full['loss_type'].append('alignment')
                result = model(**full)
                ce = result.loss
                alignment = result.loss_dict.get('alignment', ce.new_zeros(()))
                if a.emphasize_latent_weight != 0 and alignment.item() != 0:
                    loss = ce + a.emphasize_latent_weight * latent_only_loss(output.ce_patch_vec, a.alignment_weight * alignment)
                else:
                    loss = ce + a.alignment_weight * alignment
            else:
                full.update(alignment_poss=inputs['student_alignment_poss'], teacher_hidden_states_for_alignment=load_teacher(a.teacher_latent_dir, inputs['metadata'], 'latent', a.teacher_cache_signature))
                context = readout_context(self.state.global_step, self.args.max_steps) if combo else 'full'
                if context == 'full':
                    full['loss_type'] = ['ce', 'alignment']
                    result = model(**full)
                    ce = result.loss
                    alignment = result.loss_dict['alignment']
                else:
                    full.update(loss_type=['alignment'], compute_emphasize_acc=False)
                    full.pop('labels', None)
                    alignment = model(**full).loss_dict['alignment']
                    config = unwrap(model).config
                    reader = build_restricted_reader(inputs, output, context, config.pad_token_id or 0, config.latent_token_id)
                    if config.model_type in ('qwen3_vl', 'qwen3_5'):
                        reader['mm_token_type_ids'] = reader['input_ids'].eq(config.image_token_id).long()
                    reader.update(loss_type=['ce'], compute_emphasize_acc=True, ce_emphasize_factor=a.ce_emphasize_factor)
                    result = model(**reader)
                    ce = result.loss
                loss = ce + a.alignment_weight * alignment
            if combo:
                ground = getattr(output, 'life_vlr_ground_loss', None)
                if not isinstance(ground, torch.Tensor) or ground.numel() != 1:
                    raise RuntimeError('The LIFE-VLR model must return a scalar grounding loss')
                loss = loss + a.life_vlr_ground_weight * ground
                self.record('life_vlr_ground_loss', ground)
            self.record('alignment_loss', alignment)
            self.record('student_ce_loss', ce)
        accuracy = getattr(result, 'mean_emphasize_acc', None)
        if accuracy is not None:
            self.record('observation_token_acc', accuracy)
        self.cleanup()
        return (loss, result) if return_outputs else loss
