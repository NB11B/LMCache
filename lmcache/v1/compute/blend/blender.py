# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import time
import json
import math
from pathlib import Path
from typing import Optional, Union

# Third Party
import torch
from transformers import AutoTokenizer

# First Party
from lmcache import torch_device_type
from lmcache.logging import init_logger
from lmcache.v1.compute.attention.metadata import LMCAttnMetadata
from lmcache.v1.compute.blend.metadata import LMCBlendCommonMetadata, LMCBlendMetadata
from lmcache.v1.compute.models.utils import infer_model_from_vllm
from lmcache.v1.config import LMCacheEngineConfig

logger = init_logger(__name__)


class LMCBlender:
    """
    Cache-blender backend for LMCache.
    This backend uses the Blender implementation for efficient blending computation.
    """

    def __init__(
        self,
        cache_engine,
        gpu_connector,
        vllm_model,
        config: LMCacheEngineConfig,
    ):
        self.cache_engine = cache_engine
        self.gpu_connector = gpu_connector

        enable_sparse = False
        if config.extra_config is not None:
            enable_sparse = config.extra_config.get("enable_sparse", False)

        self.layerwise_model = infer_model_from_vllm(vllm_model, self, enable_sparse)

        # TODO: remove this hardcode
        self.num_layers = len(vllm_model.model.layers)

        # TODO(Jiayi): support threshold-based blending
        # TODO(Jiayi): support different ratios for different layers
        # TODO(Jiayi): support "skipping blending if hit too short"
        self.common_metadata = LMCBlendCommonMetadata(
            check_layers=config.blend_check_layers,
            recomp_ratios=config.blend_recompute_ratios,
            thresholds=config.blend_thresholds,
        )

        # This will be set during the blending process
        self.metadata = LMCBlendMetadata(
            imp_indices=None,
            attn_mask=None,
            positions=None,
        )

        # GraphLB Shadow Mode state
        self.projector = None
        self.prev_P = None
        self.prev_h = None
        self.prev_z_avg = None
        self.prev_avg_pressure = None
        self.prev_avg_entropy = None
        self.current_tokens = None
        self.separator_token_ids = None
        self.tokenizer = None

    def process_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata: LMCAttnMetadata,
    ):
        logger.debug(f"Blender is processing KV for layer {layer_id}")
        old_k, old_v = self.gpu_connector.get_kv(layer_id)

        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )

        # perform positional encoding
        if self.metadata.positions is None:
            self.metadata.positions = torch.arange(
                q.shape[0], device=q.device, dtype=torch.int64
            )
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)

        if layer_id in self.common_metadata.check_layers:
            diff_k = torch.sum(
                (k.to(torch.float32) - old_k.to(torch.float32)) ** 2, dim=[1]
            )
            total_len = diff_k.shape[0]

            assert self.common_metadata.recomp_ratios is not None

            # TODO(Jiayi): remove `[0]` hardcode
            topk_num = int(total_len * self.common_metadata.recomp_ratios[0])
            topk_num = max(topk_num, 1)

            top_indices = torch.topk(diff_k, k=topk_num).indices
            top_indices, _ = torch.sort(top_indices)

            # Call GraphLB Shadow Mode computation
            self._run_graphlb_shadow(q, k, v, old_k, old_v, residual, layer_id, top_indices)

            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]

            logger.debug(f"Number of indices picked: {len(top_indices)}")

            self.metadata.imp_indices = top_indices
            self.metadata.positions = self.metadata.positions[top_indices]
            attn_output = attn_output[:topk_num]

            attn_metadata.update_from_top_indices(top_indices)

        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata
        else:
            return q, k, v, residual, attn_output, attn_metadata

    def _run_graphlb_shadow(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        old_k: torch.Tensor,
        old_v: torch.Tensor,
        residual_tensor: torch.Tensor,
        layer_id: int,
        original_top_indices: torch.Tensor,
    ):
        try:
            # Check for cross-process reset trigger file
            trigger_file = Path("/tmp/graphlb_reset_trigger")
            if trigger_file.exists():
                self.reset_history()
                try:
                    trigger_file.unlink()
                except Exception:
                    pass

            total_len = k.shape[0]
            if total_len == 0:
                return

            # 1. Lazily load tokenizer and separator token IDs
            if not hasattr(self, "tokenizer") or self.tokenizer is None:
                model_name = self.cache_engine.metadata.model_name
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.separator_token_ids = None

            if self.separator_token_ids is None and self.cache_engine.config.blend_special_str is not None:
                self.separator_token_ids = self.tokenizer.encode(
                    self.cache_engine.config.blend_special_str,
                    add_special_tokens=False
                )

            # 2. Lazily initialize random projection matrix Pi
            num_kv_heads = k.shape[1] if len(k.shape) > 2 else 1
            head_size = k.shape[2] if len(k.shape) > 2 else k.shape[1]
            N = 2 * num_kv_heads * head_size

            if not hasattr(self, "projector") or self.projector is None:
                generator = torch.Generator(device=k.device).manual_seed(42)
                self.projector = torch.randn((32, N), device=k.device, dtype=torch.float32, generator=generator)
                self.projector = self.projector / torch.norm(self.projector, dim=1, keepdim=True)
                self.prev_P = None
                self.prev_h = None
                self.prev_z_avg = None

            # 3. Compute projection z_i
            k_flat_kv = k.view(total_len, -1)
            old_k_flat_kv = old_k[:total_len].reshape(total_len, -1)
            delta_k = (k_flat_kv - old_k_flat_kv).to(torch.float32)

            v_flat_kv = v.view(total_len, -1)
            old_v_flat_kv = old_v[:total_len].reshape(total_len, -1)
            delta_v = (v_flat_kv - old_v_flat_kv).to(torch.float32)

            delta_x = torch.cat([delta_k, delta_v], dim=-1) # [total_len, N]
            
            z = torch.matmul(delta_x, self.projector.t()) # [total_len, 32]

            # 4. Form nodes (8-token blocks)
            B = (total_len + 7) // 8
            pad_len = (8 - (total_len % 8)) % 8
            if pad_len > 0:
                z_padded = torch.cat([z, torch.zeros((pad_len, 32), device=z.device, dtype=z.dtype)], dim=0)
            else:
                z_padded = z

            z_blocks = z_padded.view(B, 8, 32) # [B, 8, 32]

            # 5. Compute local covariance and eigenvalues
            C = torch.bmm(z_blocks.transpose(1, 2), z_blocks) # [B, 32, 32]
            eigenvalues, eigenvectors = torch.linalg.eigh(C)
            
            # Reverse eigenvalues and eigenvectors to descending order
            eigenvalues = torch.flip(eigenvalues, dims=[-1])
            eigenvectors = torch.flip(eigenvectors, dims=[-1]) # [B, 32, 32]

            # Clamp eigenvalues to be non-negative to avoid log of negative numbers
            eigenvalues = torch.clamp(eigenvalues, min=0.0)

            # 6. Compute coherence
            sum_k = torch.sum(eigenvalues[:, :4], dim=-1)
            sum_all = torch.sum(eigenvalues, dim=-1)
            coherence = torch.nan_to_num(sum_k / (sum_all + 1e-9), nan=0.0) # [B]

            # 7. Compute residual
            E = eigenvectors[:, :, :4] # [B, 32, 4]
            P = torch.bmm(E, E.transpose(1, 2)) # [B, 32, 32]
            proj_z = torch.bmm(P, z_blocks.transpose(1, 2)).transpose(1, 2) # [B, 8, 32]
            residuals = z_blocks - proj_z
            residual_norms = torch.sum(residuals ** 2, dim=-1) # [B, 8]
            block_residuals = torch.nan_to_num(torch.mean(residual_norms, dim=-1), nan=0.0) # [B]

            # 8. Compute curvature
            if self.prev_P is not None and self.prev_P.shape[0] == P.shape[0]:
                diff_P = P - self.prev_P
                curvature = torch.linalg.norm(diff_P, ord='fro', dim=(-2, -1)) # [B]
            elif self.prev_P is not None:
                min_B = min(P.shape[0], self.prev_P.shape[0])
                curvature = torch.zeros(B, device=P.device, dtype=P.dtype)
                diff_P = P[:min_B] - self.prev_P[:min_B]
                curvature[:min_B] = torch.linalg.norm(diff_P, ord='fro', dim=(-2, -1))
            else:
                curvature = torch.zeros(B, device=P.device, dtype=P.dtype)
            curvature = torch.nan_to_num(curvature, nan=0.0)

            # 9. Compute spectral entropy
            denom = torch.sum(eigenvalues, dim=-1, keepdim=True) + 1e-9
            p = eigenvalues / denom
            p = torch.clamp(p, min=0.0)
            entropy = -torch.sum(p * torch.log(p + 1e-9), dim=-1) # [B]
            entropy = torch.nan_to_num(entropy, nan=0.0)

            # 10. Directed Graph construction
            A = torch.zeros((B, B), device=k.device)
            # Causal edges
            for i in range(1, B):
                A[i - 1, i] = 0.1

            # Cross-chunk edges
            chunk_boundaries = []
            if self.current_tokens is not None and self.separator_token_ids is not None:
                tokens_list = self.current_tokens.tolist() if isinstance(self.current_tokens, torch.Tensor) else self.current_tokens
                sep_len = len(self.separator_token_ids)
                for i in range(len(tokens_list) - sep_len + 1):
                    if tokens_list[i : i + sep_len] == self.separator_token_ids:
                        chunk_boundaries.append(i)
            else:
                tokens_list = []
            
            for cb in chunk_boundaries:
                tail_block = max(0, (cb - 1) // 8)
                head_block = min(B - 1, (cb + sep_len) // 8)
                if tail_block < B and head_block < B:
                    A[tail_block, head_block] = 1.0

            # 11. Historical similarity edges
            z_avg = torch.mean(z_blocks, dim=1) # [B, 32]
            S = torch.zeros((B, B), device=k.device)
            transport = torch.zeros(B, device=k.device)
            
            if hasattr(self, "prev_z_avg") and self.prev_z_avg is not None:
                prev_z_avg_device = self.prev_z_avg.to(k.device)
                prev_norm = torch.norm(prev_z_avg_device, dim=-1, keepdim=True) + 1e-9
                curr_norm = torch.norm(z_avg, dim=-1, keepdim=True) + 1e-9
                prev_z_normed = prev_z_avg_device / prev_norm
                curr_z_normed = z_avg / curr_norm
                sim_matrix = torch.matmul(prev_z_normed, curr_z_normed.t())
                
                S = torch.where(sim_matrix > 0.8, sim_matrix, torch.zeros_like(sim_matrix))
                
                max_vals, max_indices = torch.max(sim_matrix, dim=0)
                for i in range(B):
                    if max_vals[i] > 0.8 and max_indices[i] != i:
                        transport[i] = 1.0

            in_degree = torch.sum(A, dim=0)
            out_degree = torch.sum(A, dim=1)
            edge_imbalance = in_degree - out_degree

            # 12. Query relevance
            q_3d = q.view(total_len, -1, head_size)
            k_3d = k.view(total_len, -1, head_size)
            q_flat = q_3d.mean(dim=1)
            k_flat = k_3d.mean(dim=1)
            q_norm = torch.norm(q_flat, dim=-1, keepdim=True) + 1e-9
            k_norm = torch.norm(k_flat, dim=-1, keepdim=True) + 1e-9
            q_normed = q_flat / q_norm
            k_normed = k_flat / k_norm
            token_q_rel = torch.sum(q_normed * k_normed, dim=-1)
            
            if pad_len > 0:
                token_q_rel_padded = torch.cat([token_q_rel, torch.zeros(pad_len, device=k.device, dtype=k.dtype)], dim=0)
            else:
                token_q_rel_padded = token_q_rel
            query_relevance = token_q_rel_padded.view(B, 8).mean(dim=-1).to(torch.float32)

            # 13. Recursive Pressure update
            h = torch.zeros(B, device=k.device)
            local_input = 0.5 * torch.tanh(block_residuals) + 0.3 * torch.tanh(curvature) + 0.2 * torch.tanh(entropy)
            
            h_prev = torch.zeros(B, device=k.device)
            if self.prev_h is not None:
                min_B_h = min(B, self.prev_h.shape[0])
                h_prev[:min_B_h] = self.prev_h[:min_B_h].to(k.device)

            h_sim = torch.zeros(B, device=k.device)
            if self.prev_h is not None and self.prev_z_avg is not None:
                h_sim = torch.matmul(S.t(), self.prev_h.to(k.device))

            curr_h_val = 0.0
            for i in range(B):
                causal_prop = 0.1 * curr_h_val if i > 0 else 0.0
                curr_h_val = 0.80 * h_prev[i] + 0.20 * (local_input[i] + causal_prop + h_sim[i])
                h[i] = curr_h_val
            h = torch.nan_to_num(h, nan=0.0)

            # 14. Pressure Score S
            pressure_score = (
                0.2 * torch.tanh(block_residuals) +
                0.1 * torch.tanh(curvature) +
                0.1 * torch.tanh(entropy) +
                0.1 * transport +
                0.1 * torch.tanh(edge_imbalance) +
                0.2 * query_relevance +
                0.2 * torch.tanh(h)
            )
            pressure_score = torch.nan_to_num(pressure_score, nan=0.0)

            # 15. Regimes and Proposed recomputation ratio classified by dynamics
            avg_score = torch.mean(pressure_score).item() # P_raw
            avg_h = torch.mean(h).item()
            # normalized_pressure is direct average of h (which is bounded in [0, 1])
            normalized_pressure = max(0.0, min(1.0, avg_h))

            # Raw pressure evolution dP
            if hasattr(self, "prev_avg_pressure") and self.prev_avg_pressure is not None:
                delta_p = avg_score - self.prev_avg_pressure
            else:
                delta_p = 0.0
            self.prev_avg_pressure = avg_score

            # Graph energy E
            graph_energy = torch.sum(pressure_score ** 2).item()

            # Entropy evolution dH
            avg_entropy = torch.mean(entropy).item()
            if hasattr(self, "prev_avg_entropy") and self.prev_avg_entropy is not None:
                delta_h = avg_entropy - self.prev_avg_entropy
            else:
                delta_h = 0.0
            self.prev_avg_entropy = avg_entropy

            # Graph Laplacian energy E_L
            D_diag = torch.sum(A, dim=1) # out-degree row sums
            D_P = D_diag * pressure_score
            A_P = torch.matmul(A, pressure_score)
            L_P = D_P - A_P
            laplacian_energy = torch.dot(pressure_score, L_P).item()
            laplacian_energy = max(0.0, laplacian_energy) # clamp to non-negative

            # Classify regime based on dynamical state space
            avg_curvature = torch.mean(curvature).item()
            avg_residual = torch.mean(block_residuals).item()

            if avg_score < 0.12 and abs(delta_p) < 0.02 and graph_energy < 1.5:
                regime = "Static Equilibrium"
                proposed_ratio = 0.00
            elif graph_energy > 2.0 and avg_score < 0.25 and abs(delta_p) < 0.05:
                regime = "Localized Disturbance"
                proposed_ratio = 0.15
            elif delta_p > 0.02 and avg_score > 0.12:
                regime = "Growing Instability"
                proposed_ratio = 0.40
            elif abs(delta_h) > 0.1 or avg_curvature > 0.1 or avg_residual > 0.5:
                regime = "Structural Transition"
                proposed_ratio = 0.60
            else:
                regime = "Collapse"
                proposed_ratio = 1.00

            # 16. Logging request-level and node-level metrics
            topk_proposed_num = max(1, int(total_len * proposed_ratio))
            proposed_top_indices = torch.topk(block_residuals.repeat_interleave(8)[:total_len], k=topk_proposed_num).indices
            proposed_set = set(proposed_top_indices.tolist())
            original_set = set(original_top_indices.tolist())
            overlap = len(proposed_set.intersection(original_set)) / len(original_set) if original_set else 1.0

            # Store states in history
            self.prev_P = P.detach()
            self.prev_h = h.detach()
            self.prev_z_avg = z_avg.detach()

            selected_mask_hash = hash(tuple(original_top_indices.tolist()))

            logger.info(
                f"[GraphLB Shadow] Request: prompt_tokens={total_len}, "
                f"regime={regime}, raw_pressure={avg_score:.4f}, "
                f"normalized_pressure={normalized_pressure:.4f}, proposed_ratio={proposed_ratio:.4f}, "
                f"delta_p={delta_p:.4f}, graph_energy={graph_energy:.4f}, delta_h={delta_h:.4f}, "
                f"laplacian_energy={laplacian_energy:.4f}, overlap={overlap:.4f}, hash={selected_mask_hash}"
            )

            out_dir = Path("outputs/graphlb_cacheblend/shadow_logs")
            out_dir.mkdir(parents=True, exist_ok=True)
            
            request_log_path = out_dir / "shadow_request_log.jsonl"
            req_record = {
                "timestamp": time.time(),
                "layer_id": layer_id,
                "prompt_tokens": total_len,
                "regime": regime,
                "raw_pressure_score": avg_score,
                "normalized_pressure_score": normalized_pressure,
                "proposed_recompute_ratio": proposed_ratio,
                "raw_pressure_evolution": delta_p,
                "graph_energy": graph_energy,
                "entropy_evolution": delta_h,
                "laplacian_energy": laplacian_energy,
                "overlap_fraction": overlap,
                "selected_mask_hash": selected_mask_hash,
            }
            with request_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(req_record) + "\n")

            node_log_path = out_dir / "shadow_node_log.jsonl"
            node_records = []
            for b in range(B):
                b_start = b * 8
                b_end = min(total_len, (b + 1) * 8)
                tokens_in_block = tokens_list[b_start:b_end]
                node_rec = {
                    "timestamp": time.time(),
                    "layer_id": layer_id,
                    "block_index": b,
                    "residual": block_residuals[b].item(),
                    "curvature": curvature[b].item(),
                    "coherence": coherence[b].item(),
                    "entropy": entropy[b].item(),
                    "recursive_pressure": h[b].item(),
                    "pressure_score": pressure_score[b].item(),
                    "tokens": tokens_in_block,
                }
                node_records.append(node_rec)

            with node_log_path.open("a", encoding="utf-8") as f:
                for rec in node_records:
                    f.write(json.dumps(rec) + "\n")

        except Exception as e:
            logger.exception("Error in GraphLB Shadow Mode computation")

    def reset_history(self):
        self.prev_P = None
        self.prev_h = None
        self.prev_z_avg = None
        self.prev_avg_pressure = None
        self.prev_avg_entropy = None
        logger.info("GraphLB history reset successfully.")

    # NOTE(Jiayi): Exposing this `blend_layer` interface as we might
    # want to ochestrate the blending process elsewhere
    def blend_layer(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform layerwiese retrieve + blending.
        """

        # TODO(Jiayi): store is currently not included in this function
        self.current_tokens = tokens

        layerwise_model_executor = self.layerwise_model.compute_layer(tokens)
        layerwise_retriever = self.cache_engine.retrieve_layer(tokens, mask, **kwargs)

        next(layerwise_retriever)
        yield

        for i in range(self.num_layers):
            next(layerwise_retriever)
            next(layerwise_model_executor)
            yield

        next(layerwise_retriever)

        self.metadata.clean()
        yield

    def blend(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform blending for the given tokens.
        """

        if isinstance(tokens, list):
            tokens = torch.tensor(tokens).to(torch_device_type)

        layerwise_blender = self.blend_layer(tokens, mask, **kwargs)

        for i in range(self.num_layers + 2):
            next(layerwise_blender)
