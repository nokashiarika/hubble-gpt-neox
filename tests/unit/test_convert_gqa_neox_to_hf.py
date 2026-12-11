# Copyright (c) 2024, EleutherAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for NeoX fused QKV -> HuggingFace Q/K/V conversion.

NeoX stores query_key_value in two layouts (see megatron/model/transformer.py):

* MHA (`num_kv_heads` unset or equal to `num_attention_heads`): interleaved
  per head as [q_h0, k_h0, v_h0, q_h1, k_h1, v_h1, ...].
* GQA: blocked as [Q | K | V].

`reshard_and_split_qkv` must invert the matching layout.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


QKV_PARAM_MAPPING = {
    "attention.query_key_value.weight": [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    ]
}

_CONVERTER_PATH = (
    Path(__file__).resolve().parents[2] / "tools" / "ckpts" / "convert_gqa_neox_to_hf.py"
)


def _load_converter():
    """Load the converter without requiring transformers / megatron / tqdm."""
    created = []

    def stub(name, **attrs):
        if name in sys.modules:
            return
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
        created.append(name)

    stub(
        "transformers",
        MistralConfig=object,
        LlamaConfig=object,
        GPTNeoXConfig=object,
        AutoModelForCausalLM=object,
        AutoConfig=object,
        AutoModelForSequenceClassification=object,
    )
    if "megatron" not in sys.modules:
        stub("megatron")
        stub("megatron.tokenizer", build_tokenizer=lambda args: None)
        sys.modules["megatron"].tokenizer = sys.modules["megatron.tokenizer"]
    stub("tqdm", tqdm=lambda x, **kwargs: x)
    stub("yaml")

    spec = importlib.util.spec_from_file_location(
        "convert_gqa_neox_to_hf", _CONVERTER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for name in reversed(created):
        del sys.modules[name]
    return module


def _hf_config(hidden_size, num_q_heads, num_kv_heads):
    return SimpleNamespace(
        hidden_size=hidden_size,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
    )


def _interleaved_mha_qkv(q, k, v, num_heads, head_dim):
    """Pack Q/K/V into NeoX MHA fused layout: [q_h, k_h, v_h] per head."""
    stacked = torch.stack(
        [
            q.view(num_heads, head_dim, -1),
            k.view(num_heads, head_dim, -1),
            v.view(num_heads, head_dim, -1),
        ],
        dim=1,
    )
    return stacked.reshape(num_heads * 3 * head_dim, q.shape[-1])


def _blocked_gqa_qkv(q, k, v):
    """Pack Q/K/V into NeoX GQA fused layout: [Q | K | V]."""
    return torch.cat([q, k, v], dim=0)


def _shard_rows(tensor, tp):
    rows_per_rank = tensor.shape[0] // tp
    return [
        tensor[rank * rows_per_rank : (rank + 1) * rows_per_rank]
        for rank in range(tp)
    ]


def _loaded_tp_ranks(shards):
    return [{"attention.query_key_value.weight": shard} for shard in shards]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,tp",
    [
        (4, 4, 1),  # MHA, the layout the converter previously scrambled
        (4, 2, 1),  # GQA blocked [Q | K | V]
        (8, 8, 2),  # MHA with TP concat along dim 0, still interleaved per head
    ],
)
def test_reshard_and_split_qkv_matches_neox_layout(num_q_heads, num_kv_heads, tp):
    converter = _load_converter()
    torch.manual_seed(0)

    hidden_size = 64
    head_dim = hidden_size // num_q_heads
    q = torch.randn(num_q_heads * head_dim, hidden_size)
    k = torch.randn(num_kv_heads * head_dim, hidden_size)
    v = torch.randn(num_kv_heads * head_dim, hidden_size)

    if num_kv_heads == num_q_heads:
        fused = _interleaved_mha_qkv(q, k, v, num_q_heads, head_dim)
    else:
        fused = _blocked_gqa_qkv(q, k, v)

    loaded_tp_ranks = _loaded_tp_ranks(_shard_rows(fused, tp))
    state = converter.reshard_and_split_qkv(
        param_mapping=QKV_PARAM_MAPPING,
        hf_config=_hf_config(hidden_size, num_q_heads, num_kv_heads),
        loaded_tp_ranks=loaded_tp_ranks,
        layer_idx=2,
        sequential=False,
    )

    q_key, k_key, v_key = QKV_PARAM_MAPPING["attention.query_key_value.weight"]
    assert torch.equal(state[q_key], q)
    assert torch.equal(state[k_key], k)
    assert torch.equal(state[v_key], v)
