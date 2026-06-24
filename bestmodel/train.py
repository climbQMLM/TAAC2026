"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Log directory
"""

import os
import json
import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from utils import set_seed, EarlyStopping, create_logger
from dataset import FeatureSchema, get_pcvr_data, NUM_TIME_BUCKETS
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer

PAIR_USER_FIDS = (62, 63, 64, 65, 66)


def _schema_feature_vocab(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
    fid_index: int,
) -> Tuple[int, int, int]:
    """Return ``(fid, vocab_size, length)`` for a schema entry index."""
    fid, offset, length = schema.entries[fid_index]
    vocab_size = max(per_position_vocab_sizes[offset:offset + length])
    return fid, int(vocab_size), int(length)


def collect_skipped_embedding_features(
    user_int_schema: FeatureSchema,
    user_int_vocab_sizes: List[int],
    user_ns_groups: List[List[int]],
    item_int_schema: FeatureSchema,
    item_int_vocab_sizes: List[int],
    item_ns_groups: List[List[int]],
    seq_sideinfo_fids: Dict[str, List[int]],
    seq_domain_vocab_sizes: Dict[str, List[int]],
    user_pair_feature_specs: List[Tuple[int, int, int, int, int]],
    emb_skip_threshold: int,
) -> List[Dict[str, Any]]:
    """Collect fids that will be skipped because vocab exceeds threshold.

    This is schema-only diagnostics. It does not scan training rows and is
    therefore cheap enough to run even when heavyweight EDA is disabled.
    """
    if emb_skip_threshold <= 0:
        return []

    skipped: List[Dict[str, Any]] = []

    def add_entry(
        source: str,
        domain: str,
        fid: int,
        vocab_size: int,
        length: int,
        index: int,
    ) -> None:
        if int(vocab_size) > emb_skip_threshold:
            skipped.append({
                "source": source,
                "domain": domain,
                "fid": int(fid),
                "vocab_size": int(vocab_size),
                "length": int(length),
                "index": int(index),
            })

    for group in user_ns_groups:
        for fid_index in group:
            fid, vocab_size, length = _schema_feature_vocab(
                user_int_schema, user_int_vocab_sizes, fid_index)
            add_entry("user_ns", "", fid, vocab_size, length, fid_index)

    for group in item_ns_groups:
        for fid_index in group:
            fid, vocab_size, length = _schema_feature_vocab(
                item_int_schema, item_int_vocab_sizes, fid_index)
            add_entry("item_ns", "", fid, vocab_size, length, fid_index)

    for pair_index, (fid, _, _, length, vocab_size) in enumerate(user_pair_feature_specs):
        add_entry("user_pair", "", fid, vocab_size, length, pair_index)

    for domain in sorted(seq_domain_vocab_sizes.keys()):
        fids = seq_sideinfo_fids.get(domain, [])
        vocab_sizes = seq_domain_vocab_sizes[domain]
        for index, (fid, vocab_size) in enumerate(zip(fids, vocab_sizes)):
            add_entry("seq", domain, fid, vocab_size, 1, index)

    return skipped


def log_skipped_embedding_features(
    user_int_schema: FeatureSchema,
    user_int_vocab_sizes: List[int],
    user_ns_groups: List[List[int]],
    item_int_schema: FeatureSchema,
    item_int_vocab_sizes: List[int],
    item_ns_groups: List[List[int]],
    seq_sideinfo_fids: Dict[str, List[int]],
    seq_domain_vocab_sizes: Dict[str, List[int]],
    user_pair_feature_specs: List[Tuple[int, int, int, int, int]],
    emb_skip_threshold: int,
) -> None:
    """Log exact skipped fids caused by ``emb_skip_threshold``."""
    if emb_skip_threshold <= 0:
        logging.info("Skipped embedding EDA disabled | emb_skip_threshold=0")
        return

    skipped = collect_skipped_embedding_features(
        user_int_schema=user_int_schema,
        user_int_vocab_sizes=user_int_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_int_schema=item_int_schema,
        item_int_vocab_sizes=item_int_vocab_sizes,
        item_ns_groups=item_ns_groups,
        seq_sideinfo_fids=seq_sideinfo_fids,
        seq_domain_vocab_sizes=seq_domain_vocab_sizes,
        user_pair_feature_specs=user_pair_feature_specs,
        emb_skip_threshold=emb_skip_threshold,
    )
    if not skipped:
        logging.info(
            f"Skipped embedding EDA summary | threshold={emb_skip_threshold} total=0"
        )
        return

    counts = Counter(item["source"] for item in skipped)
    parts = " ".join(f"{source}={counts[source]}" for source in sorted(counts))
    logging.info(
        f"Skipped embedding EDA summary | threshold={emb_skip_threshold} "
        f"total={len(skipped)} {parts}"
    )
    for item in skipped:
        domain = item["domain"] or "-"
        logging.info(
            "Skipped embedding EDA feature | "
            f"source={item['source']} domain={domain} fid={item['fid']} "
            f"vocab={item['vocab_size']} length={item['length']} index={item['index']}"
        )


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def build_user_pair_feature_specs(
    user_int_schema: FeatureSchema,
    user_dense_schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
    pair_fids: Tuple[int, ...] = PAIR_USER_FIDS,
) -> List[Tuple[int, int, int, int, int]]:
    """Build aligned user int/dense pair specs for the pair NS token."""
    specs: List[Tuple[int, int, int, int, int]] = []
    int_fids = set(user_int_schema.feature_ids)
    dense_fids = set(user_dense_schema.feature_ids)
    for fid in pair_fids:
        if fid not in int_fids or fid not in dense_fids:
            continue
        int_offset, int_len = user_int_schema.get_offset_length(fid)
        dense_offset, dense_len = user_dense_schema.get_offset_length(fid)
        if int_len != dense_len:
            raise ValueError(
                f"user_int_feats_{fid} length {int_len} does not match "
                f"user_dense_feats_{fid} length {dense_len}"
            )
        vs = max(per_position_vocab_sizes[int_offset:int_offset + int_len])
        specs.append((fid, int_offset, dense_offset, int_len, vs))
    return specs


def build_user_dense_keep_indices(
    user_dense_schema: FeatureSchema,
    pair_fids: Tuple[int, ...] = PAIR_USER_FIDS,
) -> List[int]:
    """Return flattened dense indices excluding pair fids handled by pair token."""
    pair_set = set(pair_fids)
    keep_indices: List[int] = []
    for fid, offset, length in user_dense_schema.entries:
        if fid in pair_set:
            continue
        keep_indices.extend(range(offset, offset + length))
    return keep_indices


def build_safe_ns_groups(
    schema: FeatureSchema,
    group_cfg: dict,
    exclude_fids: Optional[set] = None,
) -> List[List[int]]:
    """Map fid-based groups to schema indices, appending uncovered fids safely."""
    exclude_fids = exclude_fids or set()
    fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(schema.entries)}
    seen = set()
    groups: List[List[int]] = []

    for name, fids in group_cfg.items():
        indices = []
        missing = []
        for fid in fids:
            if fid in exclude_fids:
                continue
            if fid not in fid_to_idx:
                missing.append(fid)
                continue
            if fid in seen:
                logging.warning(f"NS group {name} skips duplicate fid: {fid}")
                continue
            indices.append(fid_to_idx[fid])
            seen.add(fid)
        if missing:
            logging.warning(f"NS group {name} skips unknown fid(s): {missing}")
        if indices:
            groups.append(indices)

    rest_fids = [
        fid for fid, _, _ in schema.entries
        if fid not in seen and fid not in exclude_fids
    ]
    if rest_fids:
        groups.append([fid_to_idx[fid] for fid in rest_fids])
        logging.info(
            f"NS groups appended __rest__ with {len(rest_fids)} uncovered fid(s): "
            f"{rest_fids}"
        )
    return groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')
    parser.add_argument('--amp', type=str, default=None, choices=['bf16', 'fp16'],
                        help='Enable Automatic Mixed Precision: bf16 (no GradScaler, A100+) '
                             'or fp16 (with GradScaler, V100). Default None = disabled.')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of training Row Groups to use (takes the first N%)')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Fraction of all Row Groups used for validation (takes the tail)')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--eval_diagnostics', action='store_true', default=False,
                        help='Enable expensive validation hour/pair/sequence/time-bias '
                             'diagnostic logging. Disabled by default for fast validation.')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')
    parser.add_argument('--disable_eda', action='store_true', default=False,
                        help='Disable lightweight train-start EDA logging')
    parser.add_argument('--eda_max_rows', type=int, default=200000,
                        help='Maximum sampled rows per split for lightweight EDA')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--use_time_cross_bias', action='store_true', default=False,
                        help='Enable gated hour/dow/lag additive bias in HyFormer cross-attention')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'focal'],
                        help='Loss type: bce = BCEWithLogits, focal = Focal Loss')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting)')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end (0 = never reset any Embedding)')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')
    parser.add_argument('--num_spectral_bins', type=int, default=8,
                        help='Number of FFT frequency bins extracted from each sequence domain '
                             'and injected as an extra NS token (0 = disabled)')
    parser.add_argument('--ema_decay', type=float, default=0.0,
                        help='EMA decay for model weights used during validation and checkpointing '
                             '(0 = disabled, typical value 0.999)')

    args = parser.parse_args()

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')

    return args


def main() -> None:
    args = parse_args()

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed)
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f"Args: {vars(args)}")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    # Parse per-domain sequence-length overrides.
    seq_max_lens = {}
    if args.seq_max_lens:
        for pair in args.seq_max_lens.split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    try:
        from data_eda import run_training_eda
        run_training_eda(
            data_dir=args.data_dir,
            log_dir=args.log_dir,
            valid_ratio=args.valid_ratio,
            train_ratio=args.train_ratio,
            max_rows=args.eda_max_rows,
            enabled=not args.disable_eda,
        )
    except Exception as exc:
        logging.warning(f"EDA skipped due to error: {exc}", exc_info=True)

    logging.info("Using Parquet data format (IterableDataset)")
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
    )

    # ---- NS groups ----
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_ns_groups = build_safe_ns_groups(
            pcvr_dataset.user_int_schema,
            ns_groups_cfg['user_ns_groups'],
            exclude_fids=set(PAIR_USER_FIDS),
        )
        item_ns_groups = build_safe_ns_groups(
            pcvr_dataset.item_int_schema,
            ns_groups_cfg['item_ns_groups'],
        )
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [
            [i]
            for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)
            if fid not in PAIR_USER_FIDS
        ]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)
    user_pair_feature_specs = build_user_pair_feature_specs(
        pcvr_dataset.user_int_schema,
        pcvr_dataset.user_dense_schema,
        pcvr_dataset.user_int_vocab_sizes,
    )
    user_dense_keep_indices = build_user_dense_keep_indices(pcvr_dataset.user_dense_schema)
    logging.info(f"User pair NS feature specs: {user_pair_feature_specs}")
    logging.info(
        f"User dense keep dims after excluding pair fids: "
        f"{len(user_dense_keep_indices)}/{pcvr_dataset.user_dense_schema.total_dim}"
    )
    log_skipped_embedding_features(
        user_int_schema=pcvr_dataset.user_int_schema,
        user_int_vocab_sizes=pcvr_dataset.user_int_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_int_schema=pcvr_dataset.item_int_schema,
        item_int_vocab_sizes=pcvr_dataset.item_int_vocab_sizes,
        item_ns_groups=item_ns_groups,
        seq_sideinfo_fids=pcvr_dataset.sideinfo_fids,
        seq_domain_vocab_sizes=pcvr_dataset.seq_domain_vocab_sizes,
        user_pair_feature_specs=user_pair_feature_specs,
        emb_skip_threshold=args.emb_skip_threshold,
    )

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "seq_feature_ids": pcvr_dataset.seq_feature_ids,
        "user_pair_feature_specs": user_pair_feature_specs,
        "user_dense_keep_indices": user_dense_keep_indices,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": NUM_TIME_BUCKETS if args.use_time_buckets else 0,
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "emb_skip_threshold": args.emb_skip_threshold,
        "seq_id_threshold": args.seq_id_threshold,
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
        "num_spectral_bins": args.num_spectral_bins,
        "use_time_cross_bias": args.use_time_cross_bias,
    }

    model = PCVRHyFormer(**model_args).to(args.device)

    # Log model sizing info.
    num_sequences = len(pcvr_dataset.seq_domains)
    num_ns = model.num_ns
    T = args.num_queries * num_sequences + num_ns
    logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    train_config = dict(vars(args))
    train_config["pair_user_fids"] = list(PAIR_USER_FIDS)

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        sparse_lr=args.sparse_lr,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        eval_every_n_steps=args.eval_every_n_steps,
        train_config=train_config,
        amp=args.amp,
        ema_decay=args.ema_decay,
        eval_diagnostics=args.eval_diagnostics,
    )

    trainer.train()
    writer.close()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
