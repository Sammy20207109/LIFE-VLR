import torch
import torch.nn as nn
from transformers import Trainer, TrainerCallback
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer import get_parameter_names, is_sagemaker_mp_enabled, logger
from .loader import get_train_dataloader

class Qwen35LifeVLRTrainer(Trainer):
    get_train_dataloader = get_train_dataloader

    def create_optimizer(self):
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        opt_model = self.model
        if self.optimizer is not None:
            return self.optimizer
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if 'bias' not in name]
        visual_parameters = []
        merger_parameters = []
        if self.args.vision_lr is not None:
            visual_parameters = [name for (name, _) in opt_model.named_parameters() if 'visual' in name and 'merger' not in name]
        if self.args.merger_lr is not None:
            merger_parameters = [name for (name, _) in opt_model.named_parameters() if 'merger' in name]
        special_parameters = visual_parameters + merger_parameters
        groups = [{'params': [parameter for (name, parameter) in opt_model.named_parameters() if name in decay_parameters and name not in special_parameters and parameter.requires_grad], 'weight_decay': self.args.weight_decay}, {'params': [parameter for (name, parameter) in opt_model.named_parameters() if name not in decay_parameters and name not in special_parameters and parameter.requires_grad], 'weight_decay': 0.0}]
        for (names, learning_rate) in ((visual_parameters, self.args.vision_lr), (merger_parameters, self.args.merger_lr)):
            if not names:
                continue
            groups.extend([{'params': [parameter for (name, parameter) in opt_model.named_parameters() if name in decay_parameters and name in names and parameter.requires_grad], 'weight_decay': self.args.weight_decay, 'lr': learning_rate}, {'params': [parameter for (name, parameter) in opt_model.named_parameters() if name not in decay_parameters and name in names and parameter.requires_grad], 'weight_decay': 0.0, 'lr': learning_rate}])
        (optimizer_cls, optimizer_kwargs) = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        if optimizer_cls.__name__ == 'Adam8bit':
            import bitsandbytes
            manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
            for module in opt_model.modules():
                if isinstance(module, nn.Embedding):
                    manager.register_module_override(module, 'weight', {'optim_bits': 32})
                    logger.debug('Keeping embedding weights in fp32 for Adam8bit')
        return self.optimizer

    def __init__(self, *args, **kwargs):
        from types import MethodType
        model = kwargs.get('model', args[0] if args else None)
        if model is None or model.config.model_type != 'qwen3_5':
            raise ValueError('Qwen3.5 model required')
        self._qwen35_forward = type(model).forward
        kwargs['args'].gradient_checkpointing_kwargs = {'use_reentrant': True}
        super().__init__(*args, **kwargs)
        model.forward = MethodType(self._qwen35_forward, model)
        self.model_accepts_loss_kwargs = False
        if self.args.process_index == 0:
            print(f'Qwen3.5-only trainer: original optimizer/Liger CE/reentrant checkpointing; batch={self.args.per_device_train_batch_size}, accumulation={self.args.gradient_accumulation_steps}, steps={self.args.max_steps}, schedule={model.config.life_vlr_schedule}', flush=True)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from types import MethodType
        base = self.accelerator.unwrap_model(model)
        if getattr(base.forward, '__func__', None) is not self._qwen35_forward:
            base.forward = MethodType(self._qwen35_forward, base)
        inputs = dict(inputs)
        inputs['life_vlr_step'] = self.state.global_step
        base._life_vlr_pending_sample_rows += int(inputs['input_ids'].shape[0])
        output = model(**inputs)
        return (output.loss, output) if return_outputs else output.loss
