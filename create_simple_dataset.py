#!/usr/bin/env python3
from Bio import SeqIO
import random
import argparse
import os

def sample_non_overlapping_sequences(
    fasta_file,
    out_train="train.txt",
    out_val="val.txt",
    num_train=10000,
    num_val=1000,
    seq_len=512,
    seed=42
):
    random.seed(seed)

    # Collect all (chrom, start, seq) samples
    samples = []
    for record in SeqIO.parse(fasta_file, "fasta"):
        seq_str = str(record.seq).upper()
        chrom_len = len(seq_str)

        # number of windows possible
        max_start = chrom_len - seq_len
        if max_start <= 0:
            continue

        starts = list(range(0, max_start, seq_len))
        random.shuffle(starts)

        for s in starts:
            subseq = seq_str[s:s+seq_len]
            if "N" in subseq:  # skip hard-masked stretches
                continue
            samples.append(subseq)

    # Shuffle & ensure uniqueness
    random.shuffle(samples)
    samples = list(dict.fromkeys(samples))  # remove duplicates, preserve order

    # Split train/val
    if len(samples) < (num_train + num_val):
        raise ValueError(f"Not enough unique samples ({len(samples)}) for requested split.")

    train_samples = samples[:num_train]
    val_samples = samples[num_train:num_train + num_val]

    # Write out line-by-line
    with open(out_train, "w") as f:
        f.write("\n".join(train_samples))
    with open(out_val, "w") as f:
        f.write("\n".join(val_samples))

    print(f"Wrote {len(train_samples)} train sequences to {out_train}")
    print(f"Wrote {len(val_samples)} val sequences to {out_val}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample non-overlapping unique DNA sequences from FASTA")
    parser.add_argument("--fasta", required=True, help="Path to Homo sapiens top-level assembly FASTA")
    parser.add_argument("--train_out", default="train.txt")
    parser.add_argument("--val_out", default="val.txt")
    parser.add_argument("--num_train", type=int, default=10000)
    parser.add_argument("--num_val", type=int, default=1000)
    parser.add_argument("--seq_len", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sample_non_overlapping_sequences(
        args.fasta, args.train_out, args.val_out,
        num_train=args.num_train, num_val=args.num_val,
        seq_len=args.seq_len, seed=args.seed
    )
