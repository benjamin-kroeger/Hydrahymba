class HymbaConfig:
    num_layers = 16
    global_layer_list = [3,9,12]
    hidden_size = 1536
    vocab_size = 6
    num_meta_tokens = 256
    mamba_expand = 2
    num_attention_heads = 12
    num_key_value_heads = 2
    conv_kernel_size = 3
    time_step_rank = 8
    ssm_state_size = 16
    attention_window_size = 2048
    mlp_hidden_act = "silu"
    intermediate_size = 4608
    modify_attention_mask = True # set this to False if you want to use flashattention for simplicity
    seq_length = 8192
    use_positional_embedding = True
    rope_base = 10000


# configuration_hymba.py
from transformers import PretrainedConfig

class HymbaConfigPreTrain(PretrainedConfig):
    model_type = "hymba"

    def __init__(
        self,
        num_layers=16,
        global_layer_list=(3, 9, 12),
        hidden_size=1536,
        vocab_size=10,                 # ⚠️ set to len(tokenizer)
        num_meta_tokens=256,
        mamba_expand=2,
        num_attention_heads=12,
        num_key_value_heads=2,
        conv_kernel_size=3,
        time_step_rank=8,
        ssm_state_size=16,
        attention_window_size=2048,
        mlp_hidden_act="silu",
        intermediate_size=4608,
        modify_attention_mask=True,    # set False if you rely on FlashAttention
        seq_length=8192,
        use_positional_embedding=True,
        rope_base=10000,
        # common PretrainedConfig fields
        pad_token_id=0,                # ⚠️ set to your tokenizer’s pad id
        bos_token_id=None,
        eos_token_id=None,
        tie_word_embeddings=True,
        **kwargs,
    ):
        # registers pad/bos/eos/etc. with base class
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        # your fields
        self.num_layers = int(num_layers)
        self.global_layer_list = list(global_layer_list)
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.num_meta_tokens = int(num_meta_tokens)
        self.mamba_expand = int(mamba_expand)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.conv_kernel_size = int(conv_kernel_size)
        self.time_step_rank = int(time_step_rank)
        self.ssm_state_size = int(ssm_state_size)
        self.attention_window_size = int(attention_window_size)
        self.mlp_hidden_act = str(mlp_hidden_act)
        self.intermediate_size = int(intermediate_size)
        self.modify_attention_mask = bool(modify_attention_mask)
        self.seq_length = int(seq_length)
        self.use_positional_embedding = bool(use_positional_embedding)
        self.rope_base = int(rope_base)
