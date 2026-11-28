from contextlib import contextmanager
import torch

def rope_components(attention, position_embeddings):
    sections = attention.rope_scaling['mrope_section'] * 2
    return tuple((torch.cat([part[i % 3] for (i, part) in enumerate(component.split(sections, dim=-1))], dim=-1) for component in position_embeddings))

@contextmanager
def cached_no_grad_context(language_model):
    flags = [(module, module.gradient_checkpointing) for module in language_model.modules() if hasattr(module, 'gradient_checkpointing')]
    try:
        for (module, _) in flags:
            module.gradient_checkpointing = False
        with torch.no_grad():
            yield
    finally:
        for (module, value) in flags:
            module.gradient_checkpointing = value
