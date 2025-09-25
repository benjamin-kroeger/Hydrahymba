import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange, repeat
from flash_attn import flash_attn_func, flash_attn_varlen_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
)
from transformers.pytorch_utils import is_torch_greater_or_equal_than_1_13
from transformers.utils.import_utils import is_torch_fx_available

try:
    from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
except ImportError:
    RMSNormGated = None

from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from ops import hydra_split_conv1d_scan_combined

_flash_supports_window_size = "window_size" in list(inspect.signature(flash_attn_func).parameters)

if is_torch_fx_available():
    if not is_torch_greater_or_equal_than_1_13:
        import torch.fx

    _prepare_4d_causal_attention_mask = torch.fx.wrap(_prepare_4d_causal_attention_mask)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    if q is not None:
        q_embed = (q * cos) + (rotate_half(q) * sin)

    else:
        q_embed = None

    if k is not None:
        k_embed = (k * cos) + (rotate_half(k) * sin)
    else:
        k_embed = None
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.dim = dim
        self.base = base

        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids=None):
        if position_ids is None:
            # position_ids: [bsz, seq_len]
            position_ids = torch.arange(x.shape[2], device=x.device, dtype=torch.int64).unsqueeze(0).expand(x.shape[0], -1)

        # x: [bs, num_attention_heads, seq_len, head_size]
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 since bfloat16 loses precision on long contexts
        # See https://github.com/huggingface/transformers/pull/29285
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class HymbaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        HymbaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class HydraNoInProj(nn.Module):

    def __init__(
            self,
            d_model,
            d_state=64,
            d_conv=7,
            conv_init=None,
            expand=2,
            headdim=64,
            ngroups=1,
            dt_min=0.001,
            dt_max=0.1,
            dt_init_floor=1e-4,
            dt_limit=(0.0, float("inf")),
            learnable_init_states=False,
            activation="swish",
            bias=False,
            conv_bias=True,
            # Fused kernel and sharding options
            chunk_size=256,
            use_mem_eff_path=False,
            layer_idx=None,  # Absorb kwarg for general module
            device=None,
            dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.d_inner = self.expand * self.d_model
        self.headdim = headdim
        self.ngroups = ngroups
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim
        self.dt_limit = dt_limit
        self.learnable_init_states = learnable_init_states
        self.activation = activation
        self.chunk_size = chunk_size
        self.use_mem_eff_path = use_mem_eff_path
        self.layer_idx = layer_idx

        conv_dim = self.d_inner + 2 * (2 * self.ngroups * self.d_state)
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv // 2,
            **factory_kwargs,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)
        # self.conv1d.weight._no_weight_decay = True

        if self.learnable_init_states:
            self.init_states = nn.Parameter(torch.zeros(self.nheads, self.headdim, self.d_state, **factory_kwargs))
            self.init_states._no_weight_decay = True

        self.act = nn.SiLU()

        # Initialize log dt bias
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

        # A parameter
        A = torch.ones(self.nheads, dtype=torch.float32, device=device)
        A_log = torch.log(A).to(dtype=dtype)
        self.A_log = nn.Parameter(A_log)
        # self.register_buffer("A_log", torch.zeros(self.nheads, dtype=torch.float32, device=device), persistent=True)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True
        self.fc_D = nn.Linear(self.d_inner, self.nheads, bias=False, **factory_kwargs)

        # Extra normalization layer right before output projection
        assert RMSNormGated is not None
        self.norm = RMSNormGated(self.d_inner, eps=1e-5, norm_before_gate=True, **factory_kwargs)


    def forward(self, zxbcdt, seq_idx=None):
        """
        u: (B, L, D)
        Returns: same shape as u
        """
        batch, seqlen, d_in = zxbcdt.shape


        A = -torch.exp(self.A_log.float())  # (nheads) or (d_inner, d_state)
        initial_states = repeat(self.init_states, "... -> b ...", b=2 * batch) if self.learnable_init_states else None
        dt_limit_kwargs = {} if self.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.dt_limit)

        if self.use_mem_eff_path:
            return hydra_split_conv1d_scan_combined(
                zxbcdt,
                self.conv1d.weight,
                self.conv1d.bias,
                self.dt_limit,
                self.dt_bias,
                A,
                self.fc_D.weight,
                self.D,
                self.norm.weight,
                self.norm.eps,
                self.out_proj.weight,
                self.out_proj.bias,
                self.chunk_size,
                initial_states,
                seq_idx,
                self.d_inner,
                self.d_state,
                self.headdim,
                self.ngroups,
            )

        z, xBC, dt = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner + 2 * (2 * self.ngroups * self.d_state), 2 * self.nheads],
            dim=-1
        )

        dt = torch.cat((dt[:, :, :self.nheads], torch.flip(dt[:, :, self.nheads:], (1,))), dim=0)
        dt = F.softplus(dt + self.dt_bias)  # (2 * B, L, nheads)
        assert self.activation in ["silu", "swish"]

        # 1D Convolution
        xBC = self.act(
            self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)
        )  # (B, L, self.d_inner + 2 * (2 * ngroups * d_state))

        # Split into 3 main branches: X, B, C
        # These correspond to V, K, Q respectively in the SSM/attention duality
        x, BC = torch.split(xBC, [self.d_inner, 2 * (2 * self.ngroups * self.d_state)], dim=-1)
        x_og = x
        x = torch.cat((x, torch.flip(x, (1,))), dim=0)
        BC = torch.cat(
            (BC[:, :, :2 * self.ngroups * self.d_state],
             torch.flip(BC[:, :, 2 * self.ngroups * self.d_state:], (1,))),
            dim=0
        )
        B, C = torch.split(BC, [self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)

        y = mamba_chunk_scan_combined(
            rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
            dt,
            A,
            rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
            rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
            chunk_size=self.chunk_size,
            D=None,
            z=None,
            seq_idx=seq_idx,
            initial_states=initial_states,
            **dt_limit_kwargs,
        )
        y = rearrange(y, "b l h p -> b l (h p)")
        y = torch.roll(y, shifts=1, dims=1)
        y[:, 0, :] = 0.0
        y_fw, y_bw = y[:batch], torch.flip(y[batch:], (1,))
        y = y_fw + y_bw + x_og * repeat(
            F.linear(x_og, self.fc_D.weight, bias=self.D), "b l h -> b l (h p)", p=self.headdim
        )

        # Multiply "gate" branch and apply extra normalization layer
        y = self.norm(y, z)

        return y


class AttentionBranch(nn.Module):

    def __init__(self, num_attention_heads, num_key_value_heads, attention_head_size, attention_window_size=None, modify_attention_mask=False,
                 num_meta_tokens=None, seq_length=None, use_positional_embedding=False, rope_base=None):
        super().__init__()

        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.attention_head_size = attention_head_size
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads

        self.attention_window_size = attention_window_size
        self.modify_attention_mask = modify_attention_mask
        self.num_meta_tokens = num_meta_tokens
        self.seq_length = seq_length

        self.use_positional_embedding = use_positional_embedding
        self.rope_base = rope_base

        if self.modify_attention_mask:
            assert num_meta_tokens is not None
            assert self.attention_window_size is not None

            # when using sliding window attention with meta token, we modify the attention mask to 
            # for example, when window_size = 3, num_meta_tokens = 2, the attention mask becomes 
            # 1
            # 1 1
            # 1 1 1
            # 1 1 1 1
            # 1 1 1 1 1
            # 1 1 0 1 1 1
            # 1 1 0 0 1 1 1
            # 1 1 0 0 0 1 1 1

            # in order to support the modified attention mask, we have to use flexattention (PyTorch>=2.5.0) instead of flash_attention

            try:
                from torch.nn.attention.flex_attention import flex_attention, create_block_mask, and_masks, or_masks

            except ImportError:
                print("Please install PyTorch>=2.5.0 to use flex_attention if you want to use modify_attention_mask=True")

            # precompile the attention mask for efficiency purposes
            self.create_block_mask = create_block_mask

            # TODO Switch this for bidirectional sliding window
            # def bidir_sliding_window(b, h, q_idx, kv_idx):
            #    return abs(q_idx - kv_idx) <= self.attention_window_size

            def sliding_window(b, h, q_idx, kv_idx):
                return q_idx - kv_idx <= self.attention_window_size

            # TODO remove this to get a full attn matrix
            # def full_mask(b, h, q_idx, kv_idx):
            #  return True

            # create a causal sliding window attention mask
            def causal_mask(b, h, q_idx, kv_idx):
                return q_idx >= kv_idx

            attn_mask = and_masks(causal_mask, sliding_window)

            # create a mask that only selects the first n tokens to be always attendable
            def prefix_mask(b, h, q_idx, kv_idx):
                return kv_idx < self.num_meta_tokens

            register_mask = and_masks(causal_mask, prefix_mask)

            # combine the causal mask with the meta token mask
            self.attn_mask = or_masks(attn_mask, register_mask)  # real mask we use

            qk_length = self.seq_length + self.num_meta_tokens

            self.block_mask = self.create_block_mask(
                self.attn_mask,
                B=None, H=None, Q_LEN=qk_length, KV_LEN=qk_length)

            self.flex_attention = torch.compile(flex_attention)

        if self.use_positional_embedding:
            self.rotary_emb = RotaryEmbedding(
                dim=self.attention_head_size,
                base=self.rope_base)

    def forward(self, query_states, key_states, value_states):
        bsz, q_len, _ = query_states.size()

        query_states = query_states.view(bsz, q_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2).contiguous()

        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.attention_head_size).transpose(1, 2).contiguous()

        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.attention_head_size).transpose(1, 2).contiguous()

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if self.use_positional_embedding:
            cos, sin = self.rotary_emb(query_states)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if not self.modify_attention_mask:
            # Reashape to the expected shape for Flash Attention
            query_states = query_states.transpose(1, 2)  # (batch, slen, num_heads, head_dim)
            key_states = key_states.transpose(1, 2)  # (batch, slen, num_heads, head_dim)
            value_states = value_states.transpose(1, 2)  # (batch, slen, num_heads, head_dim)

            if self.attention_window_size is not None:
                attn_outputs = flash_attn_func(
                    query_states,
                    key_states,
                    value_states,
                    causal=False,
                    window_size=(self.attention_window_size, self.attention_window_size),
                )
            else:
                attn_outputs = flash_attn_func(
                    query_states,
                    key_states,
                    value_states,
                    causal=False,
                )

            attn_outputs = attn_outputs.reshape(bsz, q_len, int(self.num_attention_heads * self.attention_head_size)).contiguous()

        else:
            # print("Using flex_attention")
            if key_states.shape[-2] <= self.block_mask.shape[-2] - 128 or key_states.shape[-2] > self.block_mask.shape[-2]:
                # reuse the mask if possible 
                # 128 is the minimum block size for flex_attention
                block_mask = self.create_block_mask(self.attn_mask, B=None, H=None, Q_LEN=key_states.shape[-2], KV_LEN=key_states.shape[-2])

            else:
                block_mask = self.block_mask

            attn_outputs = self.flex_attention(query_states, key_states, value_states, block_mask=block_mask)

            attn_outputs = attn_outputs.transpose(1, 2).contiguous()
            attn_outputs = attn_outputs.reshape(bsz, q_len, int(self.num_attention_heads * self.attention_head_size)).contiguous()

        return attn_outputs


class HymbaBlock(nn.Module):
    def __init__(
            self,
            dim_expansion_factor=2,
            # Attn args
            hidden_size=768,
            num_attention_heads=12,
            num_key_value_heads=4,
            attention_window_size=None,
            modify_attention_mask=False,
            # Hydra args
            ssm_state_size=64,
            conv_kernel_size=7,
            hydra_headdim=64,
            ngroups=1,
            dt_min=0.001,
            dt_max=0.1,

            # Hymba args
            num_meta_tokens=None,
            seq_length=None,
            use_positional_embedding=False,
            rope_base=None,
            # Torch args
            device=None,
            dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.hidden_size = hidden_size
        self.dim_expansion_factor = dim_expansion_factor
        self.hydra_headdim = hydra_headdim
        self.ngroups = ngroups
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.ssm_state_size = ssm_state_size
        self.conv_kernel_size = conv_kernel_size

        # this is the dimension used inside the hymba block
        self.dimension_inner = int(self.dim_expansion_factor * self.hidden_size)


        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.attention_head_size = int(self.dimension_inner / self.num_attention_heads)

        # The inputs to SSM and attention
        self.attn_latent_dim = self.dimension_inner  # query input into attention
        self.attn_latent_dim += self.attention_head_size * self.num_key_value_heads * 2  # attention - key, value input

        self.n_hydra_heads = self.dimension_inner // self.hydra_headdim

        self.hydra_latent_dim = 2 * self.dimension_inner + 2 * (2 * self.ngroups * self.ssm_state_size) + 2 * self.n_hydra_heads # these are [z, x, B, C, dt] for hydra

        # config merging 
        self.pre_avg_layernorm1 = HymbaRMSNorm(self.dimension_inner)
        self.pre_avg_layernorm2 = HymbaRMSNorm(self.dimension_inner)

        # in and out proj for (mamba x attn) heads
        self.in_proj = nn.Linear(self.hidden_size, self.attn_latent_dim + self.hydra_latent_dim, bias=True, **factory_kwargs)
        self.out_proj = nn.Linear(self.dimension_inner, self.hidden_size, bias=True, **factory_kwargs)

        self.self_attn = AttentionBranch(self.num_attention_heads, self.num_key_value_heads, self.attention_head_size, attention_window_size,
                                         modify_attention_mask, num_meta_tokens, seq_length, use_positional_embedding, rope_base)
        self.hydra = HydraNoInProj(
            d_model =self.hidden_size,
            d_state=self.ssm_state_size,
            d_conv=self.conv_kernel_size,
            expand= self.dim_expansion_factor,
            headdim=self.hydra_headdim,
            ngroups=self.ngroups,
            dt_min=self.dt_min,
            dt_max=self.dt_max,
        )

    def forward(self, hidden_states):
        batch_size, seq_len, hidden_size = hidden_states.shape

        # the projected states should be in B L D
        projected_states = self.in_proj(hidden_states)

        # mamba branch's gate
        attn_states, hydra_states = projected_states.tensor_split((self.attn_latent_dim,), dim=2)

        # attn branch's query, key, value and mamba branch's x
        query_states, key_states, value_states,residual_state = attn_states.tensor_split(
            (self.dimension_inner, self.dimension_inner + self.attention_head_size * self.num_key_value_heads,
             self.dimension_inner + self.attention_head_size * self.num_key_value_heads * 2), dim=2)
        assert residual_state.size() == (batch_size, seq_len, 0)


        attn_outputs = self.self_attn(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states
        )

        hydra_outputs = self.hydra(
            zxbcdt=hydra_states,
        )

        assert attn_outputs.shape == hydra_outputs.shape
        hidden_states = (self.pre_avg_layernorm1(attn_outputs) + self.pre_avg_layernorm2(hydra_outputs)) / 2
        contextualized_states = self.out_proj(hidden_states)

        return contextualized_states


if __name__ == "__main__":
    # test the model
    layer = HymbaBlock().to(torch.bfloat16).to("cuda")
    input = torch.randn(256, 10, 768).to(torch.bfloat16).to("cuda")
    output = layer(input)
    print(output.shape)
