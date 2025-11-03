from tokenizers import (
    models,
    pre_tokenizers,
    Tokenizer
)
from transformers import PreTrainedTokenizerFast

# Core DNA tokens
vocab = {
    "A": 0,
    "T": 1,
    "C": 2,
    "G": 3,
    "N": 4,
}

# Special tokens for MLM
special_tokens = {
    "[PAD]": 5,
    "[MASK]": 6,
    "[UNK]": 7,   # unknown fallback
}

# Optional: still register BOS/EOS in case you later compare with autoregressive Hymba
special_tokens_extra = {
    "[BOS]": 8,
    "[EOS]": 9,
}

# Full vocab
all_tokens = vocab | special_tokens | special_tokens_extra

# Build the tokenizer
tokenizer = Tokenizer(
    model=models.WordLevel(vocab=all_tokens, unk_token="[UNK]")
)

# Pre-tokenize each character (A,T,C,G,N) separately
tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")

# Wrap as a HuggingFace-compatible tokenizer
fast_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    unk_token="[UNK]",
    pad_token="[PAD]",
    mask_token="[MASK]",

)

# Save
fast_tokenizer.save_pretrained("DNA_Tokenizer")

# Quick test
seq = "ATCGN"
enc = fast_tokenizer(seq, return_special_tokens_mask=True)
print(enc)
print("Decoded back:", fast_tokenizer.decode(enc["input_ids"]))
