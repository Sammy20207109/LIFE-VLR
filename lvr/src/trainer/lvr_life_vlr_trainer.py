import json
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import TrainerCallback
from src.trainer.lvr_trainer import QwenLVRSFTTrainer
from src.train.forward_lvr_life_vlr import context_for_step

def save_layer_statistics(config, directory):
    (histogram, candidates) = (config.life_vlr_layer_histogram, config.life_vlr_candidate_layers)
    total = sum(histogram)
    report = dict(completed_updates=getattr(config, 'life_vlr_completed_updates', 0), indexing=config.life_vlr_indexing, train_selection=config.life_vlr_train_selection, count_unit='latent formation events; one selected layer contributes batch_rows * latent_steps per microbatch', candidate_layers=candidates, global_histogram=histogram, total_formation_events=total, inference_layer=config.life_vlr_inference_layer, stage_histograms=getattr(config, 'life_vlr_stage_histograms', {}))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'FORMATION_LAYER_COUNTS.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['layer,count,fraction'] + [f'{layer},{count},{(count / total if total else 0):.8f}' for (layer, count) in zip(candidates, histogram)]
    (directory / 'FORMATION_LAYER_COUNTS.csv').write_text('\n'.join(lines) + '\n')

class ComboStepState(TrainerCallback):

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        raw = self.trainer.accelerator.unwrap_model(self.trainer.model)
        delta = self.trainer.pending_layer_counts
        if delta is None:
            raise RuntimeError('Optimizer update has no formation-layer counts')
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(delta, op=dist.ReduceOp.SUM)
        increment = delta.cpu().tolist()
        cfg = raw.config
        cfg.life_vlr_layer_histogram = [old + new for (old, new) in zip(cfg.life_vlr_layer_histogram, increment)]
        context = context_for_step(int(state.global_step) - 1)
        stages = getattr(cfg, 'life_vlr_stage_histograms', {})
        previous = stages.get(context, [0] * len(increment))
        stages[context] = [old + new for (old, new) in zip(previous, increment)]
        cfg.life_vlr_stage_histograms = stages
        histogram = cfg.life_vlr_layer_histogram
        cfg.life_vlr_inference_layer = cfg.life_vlr_candidate_layers[max(range(len(histogram)), key=histogram.__getitem__)]
        cfg.life_vlr_completed_updates = int(state.global_step)
        delta.zero_()
        return control

    def on_save(self, args, state, control, **kwargs):
        if self.trainer.is_world_process_zero():
            raw = self.trainer.accelerator.unwrap_model(self.trainer.model)
            save_layer_statistics(raw.config, Path(args.output_dir) / f'checkpoint-{state.global_step}')
        return control

class QwenLifeVLRTrainer(QwenLVRSFTTrainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.pending_layer_counts = None
        self.add_callback(ComboStepState(self))

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        context = context_for_step(int(self.state.global_step))
        output = model(**inputs, combo_readout_context=context)
        raw = self.accelerator.unwrap_model(model)
        (cfg, diagnostics) = (raw.config, raw._last_life_vlr_diagnostics)
        if self.pending_layer_counts is None:
            self.pending_layer_counts = torch.zeros(len(cfg.life_vlr_candidate_layers), dtype=torch.long, device=output.loss.device)
        layer = raw._last_life_vlr_layer
        self.pending_layer_counts[cfg.life_vlr_candidate_layers.index(layer)] += diagnostics['batch_rows'] * cfg.life_vlr_latent_steps
        names = ('loss_ce', 'loss_lvr', 'loss', 'attention_offspace', 'latent_norm', 'adjacent_cosine', 'image_attention_mass', 'bbox_rank', 'attention_rank')
        values = torch.stack([getattr(output, name).detach().float() for name in names] + [raw._last_life_vlr_csim.float()]).cpu().tolist()
        metrics = dict(zip(names + ('formation_selected_csim',), values))
        metrics['loss_total'] = metrics.pop('loss')
        metrics.update(formation_selected_layer=layer, formation_modal_layer=cfg.life_vlr_inference_layer or 0, curriculum_stage={'full': 1, 'question_latent': 2, 'image_latent': 3}[context])
        metrics.update({'life_vlr_' + key: value for (key, value) in diagnostics.items() if key != 'context'})
        metrics.update({f'ground_energy_z{step + 1}': value for (step, value) in enumerate(raw._last_life_vlr_step_energy.float().cpu().tolist())})
        self.log(metrics)
        raw._last_life_vlr_step_energy = None
        return (output.loss, output) if return_outputs else output.loss
