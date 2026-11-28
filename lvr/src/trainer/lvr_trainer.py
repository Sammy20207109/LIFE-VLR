import torch.nn as nn
from transformers import Trainer
from transformers.trainer import is_sagemaker_mp_enabled, get_parameter_names, TRAINER_STATE_NAME, PREFIX_CHECKPOINT_DIR, logger, ExportableState, SaveStrategy
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

class QwenLVRSFTTrainer(Trainer):

    def create_optimizer(self):
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        opt_model = self.model
        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if 'bias' not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []
            lvr_head_parameters = []
            if self.args.vision_lr is not None:
                lr_mapper['visual'] = self.args.vision_lr
                visual_parameters = [name for (name, _) in opt_model.named_parameters() if 'visual' in name and 'merger' not in name]
            if self.args.merger_lr is not None:
                lr_mapper['merger'] = self.args.merger_lr
                merger_parameters = [name for (name, _) in opt_model.named_parameters() if 'merger' in name]
            if self.args.lvr_head_lr is not None:
                lr_mapper['lvr_head'] = self.args.lvr_head_lr
                lvr_head_parameters = [name for (name, _) in opt_model.named_parameters() if 'lvr_head' in name]
            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters + lvr_head_parameters
                optimizer_grouped_parameters = [{'params': [p for (n, p) in opt_model.named_parameters() if n in decay_parameters and n not in special_lr_parameters and p.requires_grad], 'weight_decay': self.args.weight_decay}, {'params': [p for (n, p) in opt_model.named_parameters() if n not in decay_parameters and n not in special_lr_parameters and p.requires_grad], 'weight_decay': 0.0}]
                if visual_parameters:
                    optimizer_grouped_parameters.extend([{'params': [p for (n, p) in opt_model.named_parameters() if n in decay_parameters and n in visual_parameters and p.requires_grad], 'weight_decay': self.args.weight_decay, 'lr': self.args.vision_lr}, {'params': [p for (n, p) in opt_model.named_parameters() if n not in decay_parameters and n in visual_parameters and p.requires_grad], 'weight_decay': 0.0, 'lr': self.args.vision_lr}])
                if merger_parameters:
                    optimizer_grouped_parameters.extend([{'params': [p for (n, p) in opt_model.named_parameters() if n in decay_parameters and n in merger_parameters and p.requires_grad], 'weight_decay': self.args.weight_decay, 'lr': self.args.merger_lr}, {'params': [p for (n, p) in opt_model.named_parameters() if n not in decay_parameters and n in merger_parameters and p.requires_grad], 'weight_decay': 0.0, 'lr': self.args.merger_lr}])
                if lvr_head_parameters:
                    optimizer_grouped_parameters.extend([{'params': [p for (n, p) in opt_model.named_parameters() if n in decay_parameters and n in lvr_head_parameters and p.requires_grad], 'weight_decay': self.args.weight_decay, 'lr': self.args.lvr_head_lr}, {'params': [p for (n, p) in opt_model.named_parameters() if n not in decay_parameters and n in lvr_head_parameters and p.requires_grad], 'weight_decay': 0.0, 'lr': self.args.lvr_head_lr}])
            else:
                optimizer_grouped_parameters = [{'params': [p for (n, p) in opt_model.named_parameters() if n in decay_parameters and p.requires_grad], 'weight_decay': self.args.weight_decay}, {'params': [p for (n, p) in opt_model.named_parameters() if n not in decay_parameters and p.requires_grad], 'weight_decay': 0.0}]
            (optimizer_cls, optimizer_kwargs) = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == 'Adam8bit':
                import bitsandbytes
                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f'skipped {module}: {skipped / 2 ** 20}M params')
                        manager.register_module_override(module, 'weight', {'optim_bits': 32})
                        logger.debug(f'bitsandbytes: will optimize {module} in fp32')
                logger.info(f'skipped: {skipped / 2 ** 20}M params')
        return self.optimizer

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        if self.args.enable_data_packing:
            batch_size = inputs['input_ids'].size(0)
            total_tokens = inputs['input_ids'].size(0) * inputs['input_ids'].size(1)
            self.log({'batch_size': batch_size, 'tokens_per_device': total_tokens})
        outputs = model(**inputs)
        loss_ce = outputs.loss_ce
        loss_lvr = outputs.loss_lvr
        loss_mode_switch = outputs.loss_mode_switch
        if self.args.mode_switch_loss:
            loss = loss_ce + self.args.loss_lvr_lambda * loss_lvr + self.args.loss_mode_switch_lambda * loss_mode_switch
        else:
            loss = loss_ce + self.args.loss_lvr_lambda * loss_lvr if self.args.loss_lvr_lambda > 0 else loss_ce
        self.log({'loss_total': loss.detach().item(), 'loss_ce': loss_ce.detach().item(), 'loss_lvr': loss_lvr.detach().item() if loss_lvr is not None else 0.0, 'loss_mode_switch': loss_mode_switch.detach().item() if loss_mode_switch is not None else 0.0})
        return (loss, outputs) if return_outputs else loss
