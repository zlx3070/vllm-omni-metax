# SPDX-License-Identifier: Apache-2.0
"""Opt-in VoxCPM2 sound accuracy monkey patch for MetaX (vllm-omni 0.28.0).

Only the named VoxCPM2 modules are patched, after their normal import.
Upstream source files and the runner are never rewritten.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import logging
import os
import sys
import threading
from functools import wraps
from importlib.metadata import distribution
from pathlib import Path
from types import MethodType

logger = logging.getLogger(__name__)

ENV = "VLLM_OMNI_METAX_VOXCPM_SOUND_ACCURACY_PATCH"
PREFIX = "vllm_omni.model_executor.models.voxcpm2."
_LOCK = threading.RLock()
_INSTALLED = False

# Set during lazy import, not at platform-plugin discovery time.
torch = None
_T = None
_M = None

_VOX_PLAN = (0, (), ())
_VOX_REF_CACHE = {}


# ============================================================
# Request-aligned MiniCPM4 GEMM and FP32 prefix attention
# ============================================================

def _vox_model_call(fn, requests, pos, /, *args, **kwargs):
    global _VOX_PLAN
    previous = _VOX_PLAN
    m = pos.numel()
    spans = []
    prefill_spans = []
    offset = 0
    has_prefill = any(is_prefill for is_prefill, _ in requests)

    positions = None
    if has_prefill and not torch.cuda.is_current_stream_capturing():
        positions = pos.reshape(-1).detach().cpu().tolist()

    for is_prefill, n in requests:
        n = int(n)
        if n <= 0 or offset + n > m:
            raise RuntimeError("Invalid VoxCPM2 request span")
        end = offset + n
        if is_prefill:
            spans.append((offset, end))
            # Full causal attention is valid only for a prefix at position zero.
            if positions is not None and positions[offset:end] == list(range(n)):
                prefill_spans.append((offset, end))
        else:
            spans.extend((i, i + 1) for i in range(offset, end))
        offset = end

    _VOX_PLAN = (m, tuple(spans), tuple(prefill_spans))
    try:
        return fn(*args, **kwargs)
    finally:
        _VOX_PLAN = previous


def _vox_gemm(x, weight, bias=None):
    linear = torch.nn.functional.linear
    m, spans, _ = _VOX_PLAN
    if x.ndim != 2 or x.shape[0] != m or not spans:
        return linear(x, weight, bias)

    parts = [
        linear(x[start:end].clone(memory_format=torch.contiguous_format),
               weight, bias)
        for start, end in spans
    ]
    if spans[-1][1] == m:
        return torch.cat(parts, dim=0)

    # Preserve runner padding outside actual requests.
    out = linear(x, weight, bias)
    for (start, end), part in zip(spans, parts):
        out[start:end] = part
    return out


def _vox_linear_forward(self, x):
    return _vox_gemm(x, self.weight, self.bias)


def _vox_wrap_linear(module):
    module.forward = MethodType(_vox_linear_forward, module)


def _vox_dense(module, q, k, v, native):
    m, _, spans = _VOX_PLAN
    if not spans or q.shape[0] != m:
        return native

    output = native.clone()
    h = module.num_heads
    kh = module.num_kv_heads
    d = module.head_dim
    for start, end in spans:
        n = end - start
        qq = q[start:end].clone().reshape(n, h, d).transpose(0, 1).contiguous().float()
        kk = k[start:end].clone().reshape(n, kh, d).transpose(0, 1).contiguous().float()
        vv = v[start:end].clone().reshape(n, kh, d).transpose(0, 1).contiguous().float()
        kk = kk.repeat_interleave(h // kh, dim=0)
        vv = vv.repeat_interleave(h // kh, dim=0)

        mask = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
        scores = torch.matmul(qq, kk.transpose(-1, -2)) * (d ** -0.5)
        prob = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        result = torch.matmul(prob, vv)
        output[start:end] = (
            result.transpose(0, 1).contiguous().reshape(n, h * d).to(native.dtype)
        )
    return output


def _paged_attention_forward(self, positions, hidden_states, rope_emb=None):
    if self._fused_qkv_weight is None:
        self._fused_qkv_weight = torch.cat(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
            dim=0,
        ).detach()

    qkv = _vox_gemm(hidden_states, self._fused_qkv_weight)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    if rope_emb is not None:
        cos, sin = rope_emb(positions)
        bsz = q.shape[0]
        q_r = q.view(bsz, self.num_heads, self.head_dim)
        k_r = k.view(bsz, self.num_kv_heads, self.head_dim)
        q_r = q_r.unsqueeze(0).transpose(1, 2)
        k_r = k_r.unsqueeze(0).transpose(1, 2)
        q_r, k_r = _M._apply_rotary_pos_emb(q_r, k_r, cos, sin)
        q = q_r.transpose(1, 2).squeeze(0).reshape(bsz, -1)
        k = k_r.transpose(1, 2).squeeze(0).reshape(bsz, -1)

    # Always execute native attention to populate the paged KV cache.
    attn_output = self.attn(q, k, v)
    attn_output = _vox_dense(self, q, k, v, attn_output)
    return self.o_proj(attn_output)


def _install_minicpm(module):
    global torch, _M
    torch = module.torch
    _M = module

    attention = module._PagedMiniCPM4Attention
    decoder = module._PagedMiniCPM4DecoderLayer
    original_attention_init = attention.__init__
    original_decoder_init = decoder.__init__

    @wraps(original_attention_init)
    def attention_init(self, *args, **kwargs):
        original_attention_init(self, *args, **kwargs)
        _vox_wrap_linear(self.o_proj)

    @wraps(original_decoder_init)
    def decoder_init(self, *args, **kwargs):
        original_decoder_init(self, *args, **kwargs)
        for name in ("gate_proj", "up_proj", "down_proj"):
            _vox_wrap_linear(getattr(self.mlp, name))

    _check_signature(attention.forward, _paged_attention_forward)
    attention.__init__ = attention_init
    attention.forward = _paged_attention_forward
    decoder.__init__ = decoder_init


# ============================================================
# Reference features, request RNG and per-request side layers
# ============================================================

def _vox_rows(fn, *inputs):
    outputs = []
    for i in range(inputs[0].shape[0]):
        args = [
            x[i:i + 1].clone(memory_format=torch.contiguous_format)
            for x in inputs
        ]
        outputs.append(fn(*args).clone())
    return torch.cat(outputs, dim=0)


def _vox_feedback(tts, pred_feat):
    feat_enc = _vox_rows(tts.feat_encoder, pred_feat.unsqueeze(1)).squeeze(1)
    return _vox_rows(tts.enc_to_lm_proj, feat_enc)


def _vox_cfm_rows(decoder, mu, patch_size, cond, noise, *args, **kwargs):
    outputs = []
    for i in range(mu.shape[0]):
        result = _T._optimized_solve_euler_with_noise(
            decoder,
            mu[i:i + 1].clone(memory_format=torch.contiguous_format),
            patch_size,
            cond[i:i + 1].clone(memory_format=torch.contiguous_format),
            noise[i:i + 1].clone(memory_format=torch.contiguous_format),
            *args, **kwargs,
        )
        outputs.append(result.clone())
    return torch.cat(outputs, dim=0)


def _vox_seed_from_info(info):
    if not isinstance(info, dict):
        return None
    if "_omni_seed" in info:
        value = info["_omni_seed"]
        if isinstance(value, (tuple, list)):
            value = value[0] if value else None
        return None if value is None else int(value)
    for key in ("info_dict", "additional_information", "kwargs"):
        nested = info.get(key)
        if isinstance(nested, dict):
            value = _vox_seed_from_info(nested)
            if value is not None:
                return value
    return None


def _make_encode_raw_audio(original):
    @wraps(original)
    def encode_raw_audio(tts, samples, sr, padding_mode="right"):
        pcm = torch.as_tensor(samples).detach().cpu().contiguous()
        key = (
            id(tts), sr, padding_mode, tuple(pcm.shape), str(pcm.dtype),
            hashlib.sha256(pcm.view(torch.uint8).numpy().tobytes()).hexdigest(),
        )
        # Preserve the tested first-value behavior, including recomputation.
        result = original(tts, samples, sr, padding_mode)
        if key not in _VOX_REF_CACHE:
            _VOX_REF_CACHE[key] = result.detach().clone()
        return _VOX_REF_CACHE[key].clone()
    return encode_raw_audio


def _make_preprocess(original):
    signature = inspect.signature(original)

    @wraps(original)
    def preprocess(self, *args, **kwargs):
        seed = _vox_seed_from_info(kwargs)
        if seed is None:
            bound = signature.bind_partial(self, *args, **kwargs)
            seed = _vox_seed_from_info(dict(bound.arguments))
        offset = len(self._pending_requests)
        result = original(self, *args, **kwargs)
        if seed is not None:
            for request_id, is_prefill, _, _ in self._pending_requests[offset:]:
                if not is_prefill:
                    continue
                state = self._active_states[request_id]
                if state.cfm_generator is None:
                    state.cfm_generator = torch.Generator(device=self._device)
                    state.cfm_generator.manual_seed(seed)
        return result
    return preprocess


def _make_fill_noise(original):
    @wraps(original)
    def fill_noise(self, state, out):
        if state.cfm_generator is not None:
            out.normal_(generator=state.cfm_generator)
            return
        return original(self, state, out)
    return fill_noise


def _run_cfm_cuda_graph_to_state_buffer(self, state, mu, cond):
    graph = self._get_cfm_cuda_graph(mu, cond)
    with _T._NvtxRange("voxcpm2.cfm.graph_copy_mu"):
        graph.mu.copy_(mu)
    with _T._NvtxRange("voxcpm2.cfm.graph_copy_cond"):
        graph.cond.copy_(cond)
    with _T._NvtxRange("voxcpm2.cfm.graph_noise"):
        if state.cfm_generator is not None or self._deterministic_cfm_noise:
            self._fill_deterministic_cfm_noise(state, graph.noise)
        else:
            graph.noise.normal_()
    with _T._NvtxRange("voxcpm2.cfm.graph_replay"):
        graph.graph.replay()

    output_shape = graph.output.shape
    if (
        state.cfm_output_gpu is None
        or state.cfm_output_gpu.shape != output_shape
        or state.cfm_output_gpu.device != graph.output.device
        or state.cfm_output_gpu.dtype != graph.output.dtype
    ):
        state.cfm_output_gpu = torch.empty(
            output_shape, device=graph.output.device, dtype=graph.output.dtype,
        )
    with _T._NvtxRange("voxcpm2.cfm.graph_output_copy"):
        state.cfm_output_gpu.copy_(graph.output)
    return state.cfm_output_gpu.transpose(1, 2)


def _run_cfm_for_state(self, state, dit_h, cond):
    with _T._NvtxRange("voxcpm2.cfm"):
        if self._cfm_buffers is not None:
            seeded = state.cfm_generator is not None or self._deterministic_cfm_noise
            if self._enable_cfm_cuda_graph and dit_h.device.type == _T.current_omni_platform.device_type:
                if seeded and not self._enable_cfm_prealloc_output:
                    graph = self._get_cfm_cuda_graph(dit_h, cond)
                    with _T._NvtxRange("voxcpm2.cfm.graph_copy_mu"):
                        graph.mu.copy_(dit_h)
                    with _T._NvtxRange("voxcpm2.cfm.graph_copy_cond"):
                        graph.cond.copy_(cond)
                    with _T._NvtxRange("voxcpm2.cfm.graph_noise"):
                        self._fill_deterministic_cfm_noise(state, graph.noise)
                    with _T._NvtxRange("voxcpm2.cfm.graph_replay"):
                        graph.graph.replay()
                    with _T._NvtxRange("voxcpm2.cfm.graph_output_clone"):
                        return graph.output.clone().transpose(1, 2)
                if not self._enable_cfm_prealloc_output:
                    return self._run_cfm_cuda_graph(dit_h, cond).transpose(1, 2)
                return self._run_cfm_cuda_graph_to_state_buffer(state, dit_h, cond)

            if seeded:
                noise = self._cfm_buffers.noise[:dit_h.shape[0]]
                self._fill_deterministic_cfm_noise(state, noise)
                return _T._optimized_solve_euler_with_noise(
                    self.tts.feat_decoder, dit_h, self._patch_size, cond, noise,
                    self._inference_timesteps, self._cfg_value, self._cfm_buffers,
                    cfg_cutoff_ratio=self._cfg_cutoff_ratio, perf=self._perf,
                ).transpose(1, 2)
            return _T._optimized_solve_euler(
                self.tts.feat_decoder, dit_h, self._patch_size, cond,
                self._inference_timesteps, self._cfg_value, self._cfm_buffers,
                cfg_cutoff_ratio=self._cfg_cutoff_ratio, perf=self._perf,
            ).transpose(1, 2)

        return self.tts.feat_decoder(
            mu=dit_h, patch_size=self._patch_size, cond=cond,
            n_timesteps=self._inference_timesteps, cfg_value=self._cfg_value,
        ).transpose(1, 2)


# ============================================================
# Talker: compilation and CUDA graph paths
# ============================================================

def _setup_torch_compile(self):
    if not self._enable_torch_compile:
        return
    tts = self.tts
    estimator = tts.feat_decoder.estimator
    if hasattr(estimator, "_compiled"):
        return

    targets = []
    cfg = self._runtime_config
    if cfg.enable_loc_dit_fused_qkv:
        patched = _T._install_locdit_fused_qkv(
            estimator,
            enable_fast_rope=cfg.enable_loc_dit_fast_rope,
            skip_qkv_contig=cfg.enable_loc_dit_skip_qkv_contig,
        )
        if patched:
            targets.append(f"LocDiT fused-qkv attention ({patched} layers)")
    if cfg.enable_loc_dit_fused_mlp:
        patched = _T._install_locdit_fused_mlp(estimator)
        if patched:
            targets.append(f"LocDiT fused gate-up MLP ({patched} layers)")
    if cfg.enable_loc_dit_zero_dt_cache and not getattr(tts.feat_decoder, "mean_mode", False):
        if _T._install_locdit_zero_dt_cache(estimator):
            targets.append("LocDiT zero-dt embedding cache")

    external_cfm_capture = self._enable_cfm_cuda_graph or self._enable_unified_decode_graph
    if cfg.enable_loc_dit_layer_nvtx:
        patched = _T._install_locdit_layer_nvtx(estimator)
        if patched:
            targets.append(f"LocDiT layer NVTX ({patched} layers, compile skipped)")
        estimator._compiled = True
    elif self._enable_unified_decode_graph:
        try:
            # Share this estimator between eager CFM and unified graph capture.
            compiled_ro = self._voxcpm2_compile_without_inductor_cudagraphs(
                estimator, mode=None, fullgraph=False,
            )
            compiled_ro._compiled = True
            tts.feat_decoder.estimator = compiled_ro
            targets.append("LocDiT (shared no-inductor-cudagraph estimator)")
        except Exception as e:
            self._raise_if_cuda_runtime_error(e)
            _T.logger.warning("torch.compile LocDiT dual-mode failed: %s", e)
            try:
                tts.feat_decoder.estimator = self._voxcpm2_compile_without_inductor_cudagraphs(
                    estimator, mode="reduce-overhead", fullgraph=False,
                )
                tts.feat_decoder.estimator._compiled = True
                self._estimator_for_unified_capture = tts.feat_decoder.estimator
                targets.append("LocDiT (no-cg only, unified capture)")
            except Exception as inner_e:
                self._raise_if_cuda_runtime_error(inner_e)
                _T.logger.warning("torch.compile LocDiT failed completely: %s", inner_e)
    elif external_cfm_capture:
        try:
            if cfg.enable_loc_dit_reduce_overhead_no_cg:
                tts.feat_decoder.estimator = self._voxcpm2_compile_without_inductor_cudagraphs(
                    estimator, mode="reduce-overhead", fullgraph=False,
                )
                targets.append("LocDiT (reduce-overhead no-inductor-cudagraph + external CUDA Graph)")
            else:
                tts.feat_decoder.estimator = torch.compile(
                    estimator, fullgraph=cfg.enable_loc_dit_fullgraph_no_cg,
                    options={"triton.cudagraphs": False, "triton.cudagraph_trees": False},
                )
                targets.append("LocDiT (no-inductor-cudagraph + external CUDA Graph)")
            tts.feat_decoder.estimator._compiled = True
        except Exception as e:
            self._raise_if_cuda_runtime_error(e)
            _T.logger.warning("torch.compile LocDiT for external CUDA Graph failed: %s", e)
    else:
        try:
            tts.feat_decoder.estimator = torch.compile(
                estimator, mode="reduce-overhead", fullgraph=False,
            )
            tts.feat_decoder.estimator._compiled = True
            targets.append("LocDiT")
        except Exception as e:
            self._raise_if_cuda_runtime_error(e)
            _T.logger.warning("torch.compile LocDiT failed: %s", e)

    try:
        if not hasattr(tts.feat_encoder, "_compiled"):
            if self._enable_unified_decode_graph:
                feat_encoder = tts.feat_encoder
                compiled_ro = torch.compile(feat_encoder, mode="reduce-overhead", fullgraph=False)
                compiled_ro._compiled = True
                tts.feat_encoder = compiled_ro
                targets.append("feat_encoder (reduce-overhead serving + lazy no-cg unified capture)")
            elif external_cfm_capture:
                tts.feat_encoder = torch.compile(
                    tts.feat_encoder, fullgraph=False,
                    options={"triton.cudagraphs": False, "triton.cudagraph_trees": False},
                )
                tts.feat_encoder._compiled = True
                targets.append("feat_encoder (no-inductor-cudagraph)")
            else:
                tts.feat_encoder = torch.compile(
                    tts.feat_encoder, mode="reduce-overhead", fullgraph=False,
                )
                tts.feat_encoder._compiled = True
                targets.append("feat_encoder")
    except Exception as e:
        self._raise_if_cuda_runtime_error(e)
        _T.logger.warning("torch.compile feat_encoder failed: %s", e)

    if self._compile_vae and not self._enable_vae_cuda_graph:
        try:
            if not hasattr(tts.audio_vae, "_compiled"):
                tts.audio_vae.decode = torch.compile(
                    tts.audio_vae.decode, mode="reduce-overhead", fullgraph=False,
                )
                tts.audio_vae._compiled = True
                targets.append("AudioVAE")
        except Exception as e:
            self._raise_if_cuda_runtime_error(e)
            _T.logger.warning("torch.compile AudioVAE failed: %s", e)

    if not self._enable_cuda_graph:
        if not getattr(self.model, "_selective_compiled", False):
            try:
                targets.extend(f"scaffold.{t}" for t in self.model.compile_selective())
                self.model._selective_compiled = True
            except Exception as e:
                self._raise_if_cuda_runtime_error(e)
                _T.logger.warning("scaffold compile failed: %s", e)
        if not getattr(self.residual_model, "_selective_compiled", False):
            try:
                targets.extend(f"residual.{t}" for t in self.residual_model.compile_selective())
                self.residual_model._selective_compiled = True
            except Exception as e:
                self._raise_if_cuda_runtime_error(e)
                _T.logger.warning("residual compile failed: %s", e)
    else:
        self.model.precompute_fused_qkv()
        self.residual_model.precompute_fused_qkv()
        targets.append("scaffold+residual (CUDA Graph, skipping compile)")

    if not getattr(self, "_projections_compiled", False):
        try:
            self._compiled_dit_proj = torch.compile(self._dit_proj_fn, mode="default", fullgraph=True)
            self._compiled_stop_fn = torch.compile(self._stop_fn, mode="default", fullgraph=True)
            self._projections_compiled = True
            targets.append("projections")
        except Exception as e:
            self._raise_if_cuda_runtime_error(e)
            self._compiled_dit_proj = self._compiled_stop_fn = None
            _T.logger.warning("projections compile failed: %s", e)

    if targets:
        _T.logger.info("VoxCPM2: torch.compile applied to: %s", ", ".join(targets))


def _capture_graph(self, model, batch_size, label, is_residual=False):
    hidden_size = self.config.hidden_size
    dtype = self._side_dtype
    dev = torch.device(self._device)
    model.precompute_fused_qkv()

    g = _T._CapturedGraph(
        graph=torch.cuda.CUDAGraph(),
        input_embeds=torch.zeros(batch_size, hidden_size, device=dev, dtype=dtype),
        positions=torch.zeros(batch_size, device=dev, dtype=torch.long),
        output=torch.zeros(batch_size, hidden_size, device=dev, dtype=dtype),
    )
    if is_residual:
        call_kwargs = dict(positions=g.positions, inputs_embeds=g.input_embeds)
    else:
        call_kwargs = dict(input_ids=None, positions=g.positions, inputs_embeds=g.input_embeds)

    ctx = _T.get_forward_context()
    patched_ctx = self._nullify_volatile_metadata(ctx)
    with _T.override_forward_context(patched_ctx):
        for _ in range(3):
            _ = _vox_model_call(model, [(False, 1)] * batch_size, g.positions, **call_kwargs)
        with torch.cuda.graph(g.graph, pool=_T.current_platform.get_global_graph_pool()):
            g.output = _vox_model_call(model, [(False, 1)] * batch_size, g.positions, **call_kwargs)

    _T.logger.info("CUDA Graph captured for %s (batch_size=%d)", label, batch_size)
    return g


def _capture_unified_decode_graph(self, batch_size):
    H = self.config.hidden_size
    D = self._feat_dim
    P = self._patch_size
    dev = torch.device(self._device)
    dtype = self._side_dtype

    self._setup_cfm_buffers()
    if self._enable_torch_compile:
        self._setup_torch_compile()
    self.model.precompute_fused_qkv()
    self.residual_model.precompute_fused_qkv()

    tts = self.tts
    dit_hidden = tts.lm_to_dit_proj.out_features + tts.res_to_dit_proj.out_features
    cfm_buffers = _T._CFMBufferManager(
        device=dev, dtype=dtype, feat_dim=D, patch_size=P,
        dit_hidden_size=dit_hidden, max_batch_size=batch_size,
    )

    g = _T._CapturedUnifiedDecodeGraph(
        graph=torch.cuda.CUDAGraph(),
        batch_size=batch_size,
        input_embeds=torch.zeros(batch_size, H, device=dev, dtype=dtype),
        positions=torch.zeros(batch_size, device=dev, dtype=torch.long),
        prev_feat_embed=torch.zeros(batch_size, H, device=dev, dtype=dtype),
        prefix_feat_cond=torch.zeros(batch_size, P, D, device=dev, dtype=dtype),
        next_feat_embed=torch.zeros(batch_size, H, device=dev, dtype=dtype),
        cfm_output=torch.zeros(batch_size, D, P, device=dev, dtype=dtype),
        lm_hidden=torch.zeros(batch_size, H, device=dev, dtype=dtype),
        cfm_buffers=cfm_buffers,
        cfm_noise=torch.zeros(batch_size, D, P, device=dev, dtype=dtype),
    )
    dit_proj = self._dit_proj_fn

    def unified_fwd():
        scaffold_h = _vox_model_call(
            self.model, [(False, 1)] * batch_size, g.positions,
            input_ids=None, positions=g.positions, inputs_embeds=g.input_embeds,
        )
        if isinstance(scaffold_h, tuple):
            scaffold_h = scaffold_h[0]
        lm_h = _vox_rows(tts.fsq_layer, scaffold_h)
        res_input = _vox_rows(
            tts.fusion_concat_proj, torch.cat([lm_h, g.prev_feat_embed], dim=-1),
        )
        res_h = _vox_model_call(
            self.residual_model, [(False, 1)] * batch_size, g.positions,
            positions=g.positions, inputs_embeds=res_input,
        )
        dit_h = _vox_rows(dit_proj, lm_h, res_h)
        cond = g.prefix_feat_cond.transpose(1, 2).contiguous()
        cfm_out = _vox_cfm_rows(
            tts.feat_decoder, dit_h, P, cond, g.cfm_noise,
            self._inference_timesteps, self._cfg_value, cfm_buffers,
            cfg_cutoff_ratio=self._cfg_cutoff_ratio,
        )
        next_embed = _vox_feedback(tts, cfm_out.transpose(1, 2))
        return next_embed, cfm_out, lm_h

    ctx = _T.get_forward_context()
    capture_context = _T.override_forward_context(self._nullify_volatile_metadata(ctx))

    # Same estimator as eager; keep native separate feature-encoder compilation.
    original_estimator = tts.feat_decoder.estimator
    capture_estimator = original_estimator
    tts.feat_decoder.estimator = capture_estimator
    original_feat_encoder = tts.feat_encoder
    capture_feat_encoder = self._voxcpm2_compile_unified_capture_feat_encoder(original_feat_encoder)
    tts.feat_encoder = capture_feat_encoder

    try:
        with capture_context:
            with torch.no_grad():
                for _ in range(3):
                    g.cfm_noise.normal_()
                    unified_fwd()
                g.cfm_noise.normal_()
                with torch.cuda.graph(g.graph, pool=_T.current_platform.get_global_graph_pool()):
                    g.next_feat_embed, g.cfm_output, g.lm_hidden = unified_fwd()
    finally:
        tts.feat_decoder.estimator = original_estimator
        tts.feat_encoder = original_feat_encoder

    self._unified_graph_stats.captures += 1
    _T.logger.info(
        "CUDA Graph captured for unified decode (batch_size=%d, captures=%d)",
        batch_size, self._unified_graph_stats.captures,
    )
    return g


def _forward_unified_decode(self, inputs_embeds, positions, num_reqs):
    graph_size = self._select_unified_graph_bucket_size(num_reqs)
    if graph_size is None:
        raise RuntimeError(f"No unified decode graph bucket for batch size {num_reqs}")
    g = self._unified_graphs.get(graph_size)
    if g is None:
        g = self._capture_unified_decode_graph(graph_size)
        self._unified_graphs[graph_size] = g

    self._unified_graph_stats.replays += 1
    if self._enable_profiling:
        self._unified_graph_stats.record_replay_batch(
            real_batch_size=num_reqs, graph_bucket_size=graph_size,
        )
    self._maybe_log_unified_graph_stats()
    states = []
    commit_mask = []
    for req_id, _is_prefill, _embeds, _n in self._pending_requests:
        state = self._active_states[req_id]
        states.append(state)
        already_stopping = state.is_stopping
        commit_mask.append(not already_stopping)
        if not already_stopping:
            state.decode_step_count += 1
            if state.decode_step_count >= self._max_decode_steps:
                state.is_stopping = True

    self._perf.start("unified.copy_inputs")
    for i, state in enumerate(states):
        pfe = state.prev_feat_embed
        g.prev_feat_embed[i].copy_(pfe.squeeze(0) if pfe.ndim > 1 else pfe)
        pfc = state.curr_prefix_feat_cond
        if pfc.ndim == 2:
            g.prefix_feat_cond[i].copy_(pfc)
        else:
            g.prefix_feat_cond[i].copy_(pfc.squeeze(0))

    g.input_embeds[:num_reqs].copy_(inputs_embeds[:num_reqs])
    g.positions[:num_reqs].copy_(positions[:num_reqs])
    if graph_size > num_reqs:
        last = num_reqs - 1
        g.input_embeds[num_reqs:graph_size].copy_(
            g.input_embeds[last:last + 1].expand(graph_size - num_reqs, -1),
        )
        g.positions[num_reqs:graph_size].copy_(
            g.positions[last:last + 1].expand(graph_size - num_reqs),
        )
        g.prev_feat_embed[num_reqs:graph_size].copy_(
            g.prev_feat_embed[last:last + 1].expand(graph_size - num_reqs, -1),
        )
        g.prefix_feat_cond[num_reqs:graph_size].copy_(
            g.prefix_feat_cond[last:last + 1].expand(graph_size - num_reqs, -1, -1),
        )

    g.cfm_noise.normal_()
    for i, state in enumerate(states):
        if commit_mask[i] and (state.cfm_generator is not None or self._deterministic_cfm_noise):
            self._fill_deterministic_cfm_noise(state, g.cfm_noise[i:i + 1])
    self._perf.stop("unified.copy_inputs")

    self._perf.start("unified.replay")
    g.graph.replay()
    self._perf.stop("unified.replay")

    self._perf.start("unified.commit")
    with torch.no_grad():
        all_stop_logits = _vox_rows(self._stop_fn, g.lm_hidden[:num_reqs])
    for i, state in enumerate(states):
        stop_logits_i = all_stop_logits[i:i + 1]
        if not commit_mask[i]:
            state.precomputed_stop_logits = stop_logits_i
            continue
        next_embed_i = g.next_feat_embed[i:i + 1].clone()
        cfm_out_i = g.cfm_output[i:i + 1].transpose(1, 2)
        self._commit_decode_state(state, stop_logits_i, next_embed_i, cfm_out_i)
    self._perf.stop("unified.commit")

    self._perf.start("unified.audio")
    self._precompute_stop_flags_for_audio_collect(states)
    ready_audio = self._drain_ready_audio_copies_for_states(states)
    audio_by_req = self._collect_audio_batch(states, initial_delayed_chunks_by_req=ready_audio)
    for state in states:
        self._results_queue.append((state.request_id, state.precomputed_stop_logits))
        self._audio_queue.append((state.request_id, audio_by_req.get(state.request_id)))
    self._pending_requests.clear()
    self._flush_deferred_cleanup()
    self._perf.stop("unified.audio")
    return g.next_feat_embed[:num_reqs]


# ============================================================
# Talker: scheduled prefill/decode request boundaries
# ============================================================

def _talker_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
    self._perf.start("forward_total")
    dev = input_ids.device
    self._last_audio_output_req_ids = [req_id for req_id, _, _, _ in self._pending_requests]
    num_reqs = len(self._pending_requests)
    num_decode = sum(1 for _, is_p, _, n in self._pending_requests if not is_p and n == 1)
    is_all_decode = num_decode == num_reqs and num_reqs > 0

    tts_compiled = getattr(self.tts.feat_decoder.estimator, "_compiled", False) if self._tts is not None else False
    graph_ready = tts_compiled and self._cuda_graph_warmup_steps >= self._cuda_graph_warmup_threshold
    if num_decode > 0:
        self._cuda_graph_warmup_steps += 1

    can_use_graph = (
        self._enable_cuda_graph and graph_ready and intermediate_tensors is None and inputs_embeds is not None
    )
    unified_skip_reason = self._unified_decode_graph_skip_reason(
        can_use_graph=can_use_graph, is_all_decode=is_all_decode, num_reqs=num_reqs,
    )
    if unified_skip_reason is None:
        self._perf.start("unified_decode")
        result = self._forward_unified_decode(inputs_embeds, positions, num_reqs)
        self._perf.stop("unified_decode")
        self._perf.stop("forward_total")
        return result
    if self._enable_unified_decode_graph and num_reqs > 0 and unified_skip_reason is not None:
        self._unified_graph_stats.record_skip(unified_skip_reason)
        self._maybe_log_unified_graph_stats()

    use_segmented_decode_graph = (
        can_use_graph and is_all_decode and num_reqs <= self._max_cached_graphs
        and (not self._enable_unified_decode_graph or unified_skip_reason is not None)
        and self._should_use_decode_graph(num_reqs)
    )

    if use_segmented_decode_graph:
        self._perf.start("scaffold_fwd")
        if num_reqs not in self._scaffold_graphs:
            self._scaffold_graphs[num_reqs] = self._capture_graph(self.model, num_reqs, "scaffold")
        scaffold_hidden = self._replay_graph(self._scaffold_graphs[num_reqs], inputs_embeds, positions, num_reqs)
        self._perf.stop("scaffold_fwd")
    else:
        self._perf.start("scaffold_fwd")
        model_output = _vox_model_call(
            self.model,
            [(is_p, n) for _, is_p, _, n in self._pending_requests],
            positions, input_ids, positions, intermediate_tensors, inputs_embeds,
        )
        self._perf.stop("scaffold_fwd")
        if isinstance(model_output, _T.IntermediateTensors):
            return model_output
        scaffold_hidden = model_output
        if isinstance(scaffold_hidden, tuple):
            scaffold_hidden = scaffold_hidden[0]

    token_offset = 0
    residual_inputs = []
    residual_positions = []
    req_metas = []
    pending_decode_fsq = []

    def flush_decode_fsq_batch():
        if not pending_decode_fsq:
            return
        if len(pending_decode_fsq) == 1:
            state, req_hidden, req_pos = pending_decode_fsq[0]
            res_input, meta = self._prepare_residual_decode(state, req_hidden, dev)
            residual_inputs.append(res_input)
            residual_positions.append(req_pos)
            req_metas.append((state, False, meta))
        else:
            states = [state for state, _, _ in pending_decode_fsq]
            hidden_list = [req_hidden for _, req_hidden, _ in pending_decode_fsq]
            batched = self._prepare_residual_decode_batch(states, hidden_list, dev)
            for (state, _, req_pos), (res_input, meta) in zip(pending_decode_fsq, batched):
                residual_inputs.append(res_input)
                residual_positions.append(req_pos)
                req_metas.append((state, False, meta))
        pending_decode_fsq.clear()

    for req_id, is_prefill, _req_embeds, n in self._pending_requests:
        state = self._switch_to_request(req_id)
        req_hidden = scaffold_hidden[token_offset:token_offset + n]
        req_pos = positions[token_offset:token_offset + n]

        if is_prefill:
            flush_decode_fsq_batch()
            res_input, meta = self._prepare_residual_prefill(state, req_hidden, dev, req_pos)
        elif state.prefill_completed:
            if (
                self._enable_batched_fsq_fusion and n == 1
                and state.prev_feat_embed is not None
                and req_hidden.ndim == 2 and req_hidden.shape[0] == 1
            ):
                pending_decode_fsq.append((state, req_hidden, req_pos))
                token_offset += n
                if len(pending_decode_fsq) >= self._batched_fsq_fusion_max_batch:
                    flush_decode_fsq_batch()
                continue
            flush_decode_fsq_batch()
            res_input, meta = self._prepare_residual_decode(state, req_hidden, dev)
        else:
            flush_decode_fsq_batch()
            token_offset += n
            self._results_queue.append((req_id, None))
            self._audio_queue.append((req_id, None))
            continue

        residual_inputs.append(res_input)
        residual_positions.append(req_pos)
        req_metas.append((state, is_prefill, meta))
        token_offset += n
    flush_decode_fsq_batch()

    if residual_inputs:
        batch_in = torch.cat(residual_inputs, dim=0)
        batch_pos = torch.cat(residual_positions, dim=0)
        residual_batch_size = batch_in.shape[0]
        use_residual_graph = (
            self._enable_cuda_graph and use_segmented_decode_graph
            and is_all_decode and graph_ready
            and residual_batch_size == num_reqs
            and self._should_use_decode_graph(residual_batch_size)
        )
        self._perf.start("residual_fwd")
        with _T._NvtxRange("voxcpm2.residual_fwd"):
            if use_residual_graph:
                if residual_batch_size not in self._residual_graphs:
                    self._residual_graphs[residual_batch_size] = self._capture_graph(
                        self.residual_model, residual_batch_size, "residual", is_residual=True,
                    )
                batch_out = self._replay_graph(
                    self._residual_graphs[residual_batch_size],
                    batch_in, batch_pos, residual_batch_size,
                )
            else:
                batch_out = _vox_model_call(
                    self.residual_model,
                    [(is_p, x.shape[0]) for (_, is_p, _), x in zip(req_metas, residual_inputs)],
                    batch_pos, batch_pos, batch_in,
                )
        self._perf.stop("residual_fwd")

        can_finish_decode_batch = (
            bool(req_metas)
            and all(not is_prefill for _, is_prefill, _ in req_metas)
            and all(x.shape[0] == 1 for x in residual_inputs)
        )
        if can_finish_decode_batch:
            self._finish_decode_batch(req_metas, batch_out)
            self._precompute_stop_flags_for_audio_collect([state for state, _, _ in req_metas])
            ready_audio_by_req = self._drain_ready_audio_copies_for_states([state for state, _, _ in req_metas])
            audio_by_req = self._collect_audio_batch(
                [state for state, _, _ in req_metas],
                initial_delayed_chunks_by_req=ready_audio_by_req,
            )
            for state, _, _ in req_metas:
                self._results_queue.append((state.request_id, state.precomputed_stop_logits))
                self._audio_queue.append((state.request_id, audio_by_req.get(state.request_id)))
        else:
            offset = 0
            decoded_states = []
            prefill_batch = []
            for idx, (state, is_prefill, meta) in enumerate(req_metas):
                n = residual_inputs[idx].shape[0]
                res_out = batch_out[offset:offset + n]
                offset += n
                if is_prefill:
                    if state.is_last_prefill_chunk:
                        prefill_batch.append((state, meta, res_out))
                else:
                    self._finish_decode(state, meta, res_out)
                    decoded_states.append(state)

            if prefill_batch and self._runtime_config.enable_batched_prefill_tail:
                self._finish_prefill_batch(prefill_batch)
            else:
                for state, meta, res_out in prefill_batch:
                    self._finish_prefill(state, meta, res_out, dev)

            collect_states = [
                state for state, is_prefill, _ in req_metas
                if not is_prefill or state.is_last_prefill_chunk
            ]
            audio_by_req = {}
            if collect_states:
                self._precompute_stop_flags_for_audio_collect(collect_states)
                ready_audio_by_req = self._drain_ready_audio_copies_for_states(collect_states)
                audio_by_req = self._collect_audio_batch(
                    collect_states,
                    initial_delayed_chunks_by_req={
                        state.request_id: ready_audio_by_req.get(state.request_id)
                        for state, is_prefill, _ in req_metas if not is_prefill
                    },
                )
            for state, is_prefill, _ in req_metas:
                if is_prefill and not state.is_last_prefill_chunk:
                    self._results_queue.append((state.request_id, None))
                    self._audio_queue.append((state.request_id, None))
                else:
                    self._results_queue.append((state.request_id, state.precomputed_stop_logits))
                    self._audio_queue.append((state.request_id, audio_by_req.get(state.request_id)))

    self._pending_requests.clear()
    self._flush_deferred_cleanup()
    self._perf.stop("forward_total")
    return scaffold_hidden


def _prepare_residual_decode_batch(self, states, base_lm_outs, dev):
    tts = self.tts
    for state in states:
        state.decode_step_count += 1
        if state.decode_step_count >= self._max_decode_steps:
            _T.logger.warning(
                "MAX_DECODE_STEPS for %s (%d), forcing stop",
                state.request_id, state.decode_step_count,
            )
            state.is_stopping = True

    with _T._NvtxRange("voxcpm2.fsq_fusion_batch"):
        hidden_batch = torch.cat(
            [h.reshape(1, -1) if h.ndim == 1 else h for h in base_lm_outs], dim=0,
        )
        lm_h_batch = _vox_rows(tts.fsq_layer, hidden_batch)
        if lm_h_batch.ndim == 1:
            lm_h_batch = lm_h_batch.unsqueeze(0)
        prev_batch = torch.cat(
            [state.prev_feat_embed.to(dev, dtype=self._side_dtype).reshape(1, -1) for state in states],
            dim=0,
        )
        res_batch = _vox_rows(tts.fusion_concat_proj, torch.cat([lm_h_batch, prev_batch], dim=-1))

    return [
        (res_batch[i:i + 1], _T._DecodeResidualMeta(new_lm_hidden=lm_h_batch[i:i + 1]))
        for i in range(len(states))
    ]


def _finish_prefill_batch(self, batch):
    if len(batch) == 1:
        state, meta, res_out = batch[0]
        self._finish_prefill(state, meta, res_out, None)
        return

    self._perf.start("prefill_tail_batch")
    tts = self.tts
    self._setup_cfm_buffers()
    if self._enable_torch_compile:
        self._setup_torch_compile()

    dit_hs = []
    conds = []
    stop_logits_list = []

    for state, meta, res_out in batch:
        lm_hidden = meta.lm_hidden
        prefix_feat_cond = meta.prefix_feat_cond
        residual_hidden = res_out[-1:, :]
        stop_logits = tts.stop_head(tts.stop_actn(tts.stop_proj(lm_hidden))).detach()
        dit_h = torch.cat([tts.lm_to_dit_proj(lm_hidden), tts.res_to_dit_proj(residual_hidden)], dim=-1)
        cond = prefix_feat_cond.transpose(1, 2).contiguous()
        dit_hs.append(dit_h)
        conds.append(cond)
        stop_logits_list.append(stop_logits)

    batched_dit_h = torch.cat(dit_hs, dim=0)
    batched_cond = torch.cat(conds, dim=0)
    b = batched_dit_h.shape[0]

    if (
        self._deterministic_cfm_noise or any(row[0].cfm_generator is not None for row in batch)
    ) and self._cfm_buffers is not None:
        noise = self._cfm_buffers.noise[:b]
        for i, (state, _, _) in enumerate(batch):
            if state.cfm_generator is not None or self._deterministic_cfm_noise:
                self._fill_deterministic_cfm_noise(state, noise[i:i + 1])
            else:
                noise[i:i + 1].normal_()
    else:
        noise = torch.randn(
            b, self._feat_dim, self._patch_size,
            device=batched_dit_h.device, dtype=batched_dit_h.dtype,
        )

    pred_feats = _vox_cfm_rows(
        tts.feat_decoder, batched_dit_h, self._patch_size, batched_cond,
        noise, self._inference_timesteps, self._cfg_value, self._cfm_buffers,
        cfg_cutoff_ratio=self._cfg_cutoff_ratio,
    ).transpose(1, 2)

    with torch.no_grad():
        curr_embeds = _vox_feedback(tts, pred_feats)
    for i, (state, meta, res_out) in enumerate(batch):
        pred_feat_i = pred_feats[i:i + 1]
        curr_embed_i = curr_embeds[i:i + 1]
        self._commit_decode_state(state, stop_logits_list[i], curr_embed_i, pred_feat_i)
        state.decode_step_count = 0
        state.request_start_time = _T.time.perf_counter()
        state.prefill_completed = True
        state.prefill_masks = None
        state.prefill_embeds = None
        state.prompt_cache = None
    self._perf.stop("prefill_tail_batch")
    if self._enable_profiling:
        _T.logger.info("PREFILL_BATCH[%d requests] tail breakdown:\n%s", len(batch), self._perf.breakdown())
        self._perf.reset()


def _finish_prefill(self, state, meta, res_out, dev):
    self._perf.start("prefill_tail")
    tts = self.tts
    lm_hidden = meta.lm_hidden
    prefix_feat_cond = meta.prefix_feat_cond
    residual_hidden = res_out[-1:, :]

    self._perf.start("prefill.stop_fn")
    stop_logits = tts.stop_head(tts.stop_actn(tts.stop_proj(lm_hidden))).detach()
    self._perf.stop("prefill.stop_fn")
    self._perf.start("prefill.dit_proj")
    dit_h = torch.cat([tts.lm_to_dit_proj(lm_hidden), tts.res_to_dit_proj(residual_hidden)], dim=-1)
    self._perf.stop("prefill.dit_proj")

    self._setup_cfm_buffers()
    if self._enable_torch_compile:
        self._setup_torch_compile()

    pred_feat = self._run_cfm_for_state(state, dit_h, prefix_feat_cond.transpose(1, 2).contiguous())

    self._perf.start("prefill.feat_encoder")
    with torch.no_grad():
        curr_embed = _vox_feedback(tts, pred_feat)
    self._perf.stop("prefill.feat_encoder")

    self._commit_decode_state(state, stop_logits, curr_embed, pred_feat)
    state.decode_step_count = 0
    state.request_start_time = _T.time.perf_counter()
    state.prefill_completed = True
    state.prefill_embeds = None
    state.prefill_masks = None
    state.prompt_cache = None
    self._perf.stop("prefill_tail")

    if _T.logger.isEnabledFor(logging.DEBUG):
        _T.logger.debug("PREFILL[%s]: patch norm=%.4f", state.request_id, pred_feat.norm().item())
    if self._enable_profiling:
        _T.logger.info("PREFILL[%s] tail breakdown:\n%s", state.request_id, self._perf.breakdown())
    self._perf.reset()


def _finish_decode(self, state, meta, res_out):
    self._perf.start("decode_step")
    tts = self.tts
    lm_h = meta.new_lm_hidden
    res_h = res_out.unsqueeze(0) if res_out.ndim == 1 else res_out
    dit_proj = getattr(self, "_compiled_dit_proj", None) or self._dit_proj_fn
    stop_fn = getattr(self, "_compiled_stop_fn", None) or self._stop_fn
    pfc = state.curr_prefix_feat_cond.to(self._side_dtype)
    if pfc.ndim == 2:
        pfc = pfc.unsqueeze(0)
    cond = pfc.transpose(1, 2).contiguous()

    dit_h = dit_proj(lm_h, res_h)
    pred_feat = self._run_cfm_for_state(state, dit_h, cond)
    next_embed = _vox_feedback(tts, pred_feat)
    stop_logits = stop_fn(lm_h).detach()
    self._commit_decode_state(state, stop_logits, next_embed, pred_feat)

    self._perf.stop("decode_step")
    if self._enable_profiling and state.decode_step_count % 20 == 0:
        _T.logger.info("Step %d[%s]:\n%s", state.decode_step_count, state.request_id, self._perf.breakdown())


def _finish_decode_batch(self, req_metas, batch_out):
    for i, (state, _, meta) in enumerate(req_metas):
        self._finish_decode(state, meta, batch_out[i:i + 1])


# ============================================================
# Install methods, without rewriting any upstream source
# ============================================================

def _check_signature(original, replacement):
    # Fail rather than silently attaching methods to an incompatible API.
    old = inspect.signature(original).parameters
    new = inspect.signature(replacement).parameters
    old_shape = [(p.name, p.kind, p.default) for p in old.values()]
    new_shape = [(p.name, p.kind, p.default) for p in new.values()]
    if old_shape != new_shape:
        raise RuntimeError(
            f"VoxCPM2 method signature mismatch: {original.__qualname__}: "
            f"{inspect.signature(original)} vs {inspect.signature(replacement)}"
        )


def _install_talker(module):
    global torch, _T
    torch = module.torch
    _T = module
    cls = module.VoxCPM2TalkerForConditionalGeneration
    state_cls = module._RequestState
    methods = {
        "_run_cfm_cuda_graph_to_state_buffer": _run_cfm_cuda_graph_to_state_buffer,
        "_run_cfm_for_state": _run_cfm_for_state,
        "_setup_torch_compile": _setup_torch_compile,
        "_capture_graph": _capture_graph,
        "_capture_unified_decode_graph": _capture_unified_decode_graph,
        "_forward_unified_decode": _forward_unified_decode,
        "forward": _talker_forward,
        "_prepare_residual_decode_batch": _prepare_residual_decode_batch,
        "_finish_prefill_batch": _finish_prefill_batch,
        "_finish_prefill": _finish_prefill,
        "_finish_decode": _finish_decode,
        "_finish_decode_batch": _finish_decode_batch,
    }

    for name, replacement in methods.items():
        _check_signature(getattr(cls, name), replacement)
    if not hasattr(state_cls, "cfm_noise_step"):
        raise RuntimeError("Incompatible VoxCPM2 request state")

    # The original state is not slotted. Initialize an instance attribute
    # instead of regenerating the upstream dataclass or replacing its type.
    original_state_init = state_cls.__init__

    @wraps(original_state_init)
    def state_init(self, *args, **kwargs):
        original_state_init(self, *args, **kwargs)
        self.cfm_generator = None

    preprocess = _make_preprocess(cls.preprocess)
    fill_noise = _make_fill_noise(cls._fill_deterministic_cfm_noise)
    encode_raw_audio = _make_encode_raw_audio(module._encode_raw_audio)

    state_cls.__init__ = state_init
    cls.preprocess = preprocess
    cls._fill_deterministic_cfm_noise = fill_noise
    module._encode_raw_audio = encode_raw_audio

    # Set the actual replacement functions, not wrappers around the old code;
    # do not expose __wrapped__ to compiler introspection for these methods.
    for name, replacement in methods.items():
        setattr(cls, name, replacement)


_INSTALLERS = {
    PREFIX + "minicpm4_paged": _install_minicpm,
    PREFIX + "voxcpm2_talker": _install_talker,
}


def _prepare_paths():
    dist = distribution("vllm-omni")
    if dist.version != "0.28.0":
        raise RuntimeError(f"Unsupported vllm-omni version: {dist.version}")

    files = {str(f): f for f in dist.files or []}
    paths = {}
    for name in _INSTALLERS:
        relative = name.replace(".", "/") + ".py"
        path = Path(dist.locate_file(relative)).resolve()
        original = path.read_bytes()
        record = files.get(relative)

        # Same pristine-source guard as the previously tested patch.
        if record is not None and record.hash is not None:
            digest = hashlib.new(record.hash.mode, original).digest()
            actual = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if actual != record.hash.value:
                raise RuntimeError(f"Upstream source already modified: {path}")
        else:
            logger.warning("VoxCPM2: no RECORD hash available for %s", path)
        paths[name] = path

    runner = Path(dist.locate_file("vllm_omni/worker/gpu_model_runner.py"))
    if "_omni_seed" not in runner.read_text(encoding="utf-8"):
        raise RuntimeError("Original runner does not propagate _omni_seed")
    return paths


class _AccuracyLoader(importlib.abc.Loader):
    """Execute the original module normally, then install its monkey patches."""

    def __init__(self, loader, installer):
        self.original = loader
        self.installer = installer

    def create_module(self, spec):
        return self.original.create_module(spec)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def exec_module(self, module):
        self.original.exec_module(module)
        self.installer(module)
        module._metax_voxcpm_sound_accuracy = True
        logger.info("VoxCPM2 sound accuracy monkey patch applied: %s", module.__name__)


class _AccuracyFinder(importlib.abc.MetaPathFinder):
    """Defer imports until vLLM-Omni loads the VoxCPM2 model itself."""

    def __init__(self, paths):
        self.paths = paths

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.paths:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        expected = self.paths[fullname]
        if (
            spec is None or spec.loader is None or spec.origin is None
            or Path(spec.origin).resolve() != expected
        ):
            raise ImportError(f"Unexpected VoxCPM2 source location: {fullname}")
        if target is not None:
            raise ImportError(f"Reloading patched VoxCPM2 module is unsupported: {fullname}")
        spec.loader = _AccuracyLoader(spec.loader, _INSTALLERS[fullname])
        return spec


def apply_voxcpm_sound_accuracy_patch():
    global _INSTALLED
    if os.getenv(ENV, "0") != "1":
        return

    with _LOCK:
        if _INSTALLED:
            return
        for name in _INSTALLERS:
            if name in sys.modules:
                raise RuntimeError(f"VoxCPM2 imported before accuracy patch: {name}")

        paths = _prepare_paths()
        sys.meta_path.insert(0, _AccuracyFinder(paths))
        _INSTALLED = True
        logger.info("VoxCPM2 sound accuracy monkey patch enabled")