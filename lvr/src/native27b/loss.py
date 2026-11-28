def answer_ce(model, hidden_states, labels, ignore_latent=False):
    from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
    shift_labels = labels[..., 1:].contiguous()
    if ignore_latent:
        shift_labels = shift_labels.masked_fill(shift_labels == model.config.lvr_id, -100)
    result = LigerForCausalLMLoss(hidden_states=hidden_states[..., :-1, :].contiguous(), lm_head_weight=model.lm_head.weight, labels=None, shift_labels=shift_labels, hidden_size=model.config.text_config.hidden_size, ignore_index=-100)
    (loss_ce, _, _, _) = unpack_cross_entropy_result(result)
    return loss_ce
