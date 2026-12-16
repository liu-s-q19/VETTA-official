from types import SimpleNamespace

import torch
from torch import nn
from omegaconf import OmegaConf

from verl.workers.critic.shared_actor_value import SharedActorBackpropPPOCritic, SharedActorValueModel


class TinyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(hidden_states=[self.embedding(input_ids)])

    def clip_grad_norm_(self, max_norm):
        return nn.utils.clip_grad_norm_(self.parameters(), max_norm)


def test_value_head_can_update_shared_actor_backbone():
    actor = TinyActor()
    value = SharedActorValueModel(actor, hidden_size=4, train_backbone=True)
    value(torch.tensor([[1, 2, 3]])).logits[:, 1].sum().backward()
    assert actor.embedding.weight.grad is not None
    assert actor.embedding.weight.grad[2].abs().sum() > 0
    assert value.score.weight.grad is not None


def test_existing_shared_value_head_keeps_actor_detached():
    actor = TinyActor()
    value = SharedActorValueModel(actor, hidden_size=4)
    value(torch.tensor([[1, 2, 3]])).logits[:, 1].sum().backward()
    assert actor.embedding.weight.grad is None
    assert value.score.weight.grad is not None


def test_value_optimizer_step_updates_head_and_backbone():
    actor = TinyActor()
    value = SharedActorValueModel(actor, hidden_size=4, train_backbone=True)
    critic = SharedActorBackpropPPOCritic(
        config=OmegaConf.create({"model": {"num_value_heads": 1}, "grad_clip": 1.0}),
        critic_module=value,
        critic_optimizer=torch.optim.SGD(value.parameters(), lr=0.1),
        actor_module=actor,
        actor_optimizer=torch.optim.SGD(actor.parameters(), lr=0.1),
        actor_grad_clip=1.0,
    )
    old_actor = actor.embedding.weight.detach().clone()
    old_head = value.score.weight.detach().clone()
    value(torch.tensor([[1, 2, 3]])).logits[:, 1].sum().backward()
    critic._optimizer_step()
    assert not torch.equal(actor.embedding.weight, old_actor)
    assert not torch.equal(value.score.weight, old_head)
