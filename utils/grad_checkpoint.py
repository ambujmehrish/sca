"""Gradient checkpointing that also works inside a frozen encoder.

Every encoder used to call torch.utils.checkpoint.checkpoint(...) without use_reentrant. On
torch 2.1 that selects the reentrant implementation, which returns an output WITHOUT a graph
whenever none of the block's inputs requires grad ("None of the inputs have requires_grad=True.
Gradients will be None"). With LoRA the patch/word embeddings in front of the first block are
frozen, so its input carries no grad, so the whole checkpointed tower is cut off: every adapter
inside it gets no gradient and stays at its zero initialisation. All LoRA runs launched with
--checkpointing true (every training launcher) trained no vision or audio adapter that way.

use_reentrant=False records the block's parameters properly: gradients reach parameters inside
the block whether or not its inputs require grad, at the same memory saving.
"""
import torch.utils.checkpoint as _tuc


def checkpoint(function, *args, **kwargs):
    kwargs.setdefault('use_reentrant', False)
    return _tuc.checkpoint(function, *args, **kwargs)
