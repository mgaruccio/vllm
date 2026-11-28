# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator for the Inkling2 draft: stores the raw target features
(each draft layer mixes them itself) and runs its recurrent Markov head."""

import os

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)


class Inkling2DSparkSpeculator(DSparkSpeculator):
    _speculator_name = "Inkling2 DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        config = self.draft_model_config.hf_config
        assert not self.sample_from_anchor
        assert self._draft_topk is None and not self.enable_adaptive_verification
        self.hidden_states = torch.zeros(
            self.max_num_tokens,
            len(config.target_layer_ids) * config.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # combine_hidden_states is the identity: store features eagerly.
        self._aux_staging = None
        # Read by prepare_context_anchor inside the FULL draft graph.
        self._num_rejected = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.f_rnn = torch.zeros(
            self.max_num_reqs, config.hidden_size, dtype=self.dtype, device=device
        )
        self._early_stop_enabled = os.environ.get("INK2_DSPARK_EARLY_STOP", "0") == "1"
        self._dynamic_sd_lookup: list[int] | None = None
        self._early_stop_graph_k: dict[int, int] | None = None
        spec_cfg = vllm_config.speculative_config
        if (
            self._early_stop_enabled
            and spec_cfg is not None
            and spec_cfg.num_speculative_tokens_per_batch_size
        ):
            self._dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                spec_cfg.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.max_num_reqs,
                vllm_num_speculative_tokens=self.num_speculative_steps,
            )

    def _active_k_for_reqs(self, num_reqs: int) -> int:
        n_spec = self.num_speculative_steps
        if (
            not self._early_stop_enabled
            or self._dynamic_sd_lookup is None
            or self.query_cudagraph_manager is None
        ):
            return n_spec
        if self._early_stop_graph_k is None:
            graph_k: dict[int, int] = {}
            for descs in self.query_cudagraph_manager._decode_descs.values():
                for r in range(1, min(len(descs), self.max_num_reqs + 1)):
                    desc = descs[r]
                    if desc is not None and desc.num_reqs is not None:
                        k_r = self._dynamic_sd_lookup[r]
                        if k_r > graph_k.get(desc.num_reqs, 0):
                            graph_k[desc.num_reqs] = k_r
            self._early_stop_graph_k = graph_k
            logger.info(
                "Inkling2 DSpark early-stop active_k by graph num_reqs: %s",
                dict(sorted(graph_k.items())),
            )
        r_idx = min(max(num_reqs, 1), self.max_num_reqs)
        k = max(
            self._dynamic_sd_lookup[r_idx],
            self._early_stop_graph_k.get(num_reqs, 0),
        )
        return min(max(k, 0), n_spec)

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Draft base logits come from a bf16 GEMM, unlike the target's fp32 head.
        return self.dtype, 0.0

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        model.attach_target(target_model.get_language_model())
        return model

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        assert num_rejected is not None
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        rows = self.hidden_states[(ends - 1).clamp_min(0).long()]
        self.f_rnn[:num_reqs] = self.model.compute_f_rnn(rows)

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        n_spec = self.num_speculative_steps
        active_k = self._active_k_for_reqs(num_reqs)
        if active_k == 0:
            return
        num_sample = num_reqs * n_spec
        if active_k < n_spec:
            sample_idx = (
                self.sample_indices[:num_sample]
                .view(num_reqs, n_spec)[:, :active_k]
                .reshape(-1)
            )
            hidden = head_hidden[sample_idx]
            idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)[
                :, :active_k
            ]
            sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)[
                :, :active_k
            ]
        else:
            hidden = head_hidden[self.sample_indices[:num_sample]]
            idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
            sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        base_logits = self.model.compute_base_logits(hidden).view(
            num_reqs, active_k, -1
        )
        context = self.model.model.markov_head.context(hidden, self.f_rnn[:num_reqs])
        state = hidden.new_zeros(num_reqs, self.model.config.markov_rank)
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        for i in range(active_k):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev
