"""Value head that reads the live actor backbone without value gradients into it."""

from types import SimpleNamespace
from contextlib import nullcontext

import torch
from torch import nn
from torch.distributed import all_reduce, get_world_size, is_initialized

from verl.workers.critic.dp_critic import DataParallelPPOCritic


class SharedActorValueModel(nn.Module):
    def __init__(self, actor_module: nn.Module, hidden_size: int, train_backbone: bool = False):
        super().__init__()
        # Do not register the actor as a child: its FSDP parameters belong solely
        # to the policy optimizer and actor checkpoint manager.
        object.__setattr__(self, "_actor_module", actor_module)
        self.train_backbone = train_backbone
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
        with nullcontext() if self.train_backbone else torch.no_grad():
            output = self._actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
                **kwargs,
            )
            features = output.hidden_states[-1]
            if not self.train_backbone:
                features = features.detach()
        logits = self.score(features.to(self.score.weight.dtype))
        return SimpleNamespace(logits=logits)


class SharedActorPPOCritic(DataParallelPPOCritic):
    def _optimizer_step(self):
        # The head is replicated, unlike the FSDP actor. Keep every replica in
        # sync while leaving actor parameters outside this optimizer entirely.
        if is_initialized() and get_world_size() > 1:
            for parameter in self.critic_module.parameters():
                if parameter.grad is not None:
                    all_reduce(parameter.grad)
                    parameter.grad.div_(get_world_size())
        return super()._optimizer_step()


class SharedActorBackpropPPOCritic(SharedActorPPOCritic):
    """Apply each value minibatch to both the value head and the actor backbone."""

    def __init__(self, *args, actor_module, actor_optimizer, actor_grad_clip, **kwargs):
        super().__init__(*args, **kwargs)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.actor_grad_clip = actor_grad_clip

    def update_critic(self, data):
        self.actor_optimizer.zero_grad()
        metrics = super().update_critic(data)
        self.actor_optimizer.zero_grad()
        return metrics

    def _optimizer_step(self):
        if is_initialized() and get_world_size() > 1:
            for parameter in self.critic_module.parameters():
                if parameter.grad is not None:
                    all_reduce(parameter.grad)
                    parameter.grad.div_(get_world_size())
        head_norm = nn.utils.clip_grad_norm_(self.critic_module.parameters(), self.config.grad_clip)
        backbone_norm = self.actor_module.clip_grad_norm_(max_norm=self.actor_grad_clip)
        if torch.isfinite(head_norm) and torch.isfinite(backbone_norm):
            self.critic_optimizer.step()
            self.actor_optimizer.step()
        self.actor_optimizer.zero_grad()
        return head_norm
