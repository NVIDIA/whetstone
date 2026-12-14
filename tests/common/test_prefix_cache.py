# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from whetstone.modules.objectives.differentiable.str_match import HFTransformerImpl


def test_prefix_cache_matches_full_forward_across_batches():
    # A small local model keeps this independent of network access and model weights.
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = LlamaForCausalLM(config).eval()
    wrapper = HFTransformerImpl(SimpleNamespace(model=model, device=torch.device("cpu")))
    embed = model.get_input_embeddings()
    prefix = embed(torch.tensor([[1, 2, 3]])).detach()
    wrapper.set_prefix(prefix, max_batch_size=2, max_tokens=7)

    # Reusing a mutated cache leaks earlier inputs. The last input also exceeds
    # the initial cache capacity when combined with the prefix.
    for ids in ([[4, 5]], [[6, 7]], [[8], [9]], [list(range(10, 18))]):
        suffix = embed(torch.tensor(ids)).detach().requires_grad_()
        full = torch.cat([prefix.expand(len(ids), -1, -1), suffix], dim=1)
        expected = model(inputs_embeds=full, use_cache=False).logits[:, prefix.size(1):]
        actual = wrapper.forward(suffix)
        torch.testing.assert_close(actual, expected)
        (gradient,) = torch.autograd.grad(actual.sum(), suffix)
        (reference,) = torch.autograd.grad(expected.sum(), suffix)
        torch.testing.assert_close(gradient, reference)
