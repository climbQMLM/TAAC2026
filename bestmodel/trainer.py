"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

Despite the historical "Ranking" suffix in the class name, the training loop
uses pointwise BCE / Focal loss and evaluates Binary AUC + binary logloss.
"""

import os
import glob
import shutil
import logging
import contextlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping
from model import ModelInput


def _mean_or_zero(values: np.ndarray) -> float:
    return float(values.mean()) if values.size > 0 else 0.0


def compute_hour_slice_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    timestamps: np.ndarray,
    logits: Optional[np.ndarray] = None,
    extra_values: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[int, Dict[str, float]]:
    """Compute UTC+8 validation diagnostics for each hour bucket."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    timestamps = np.asarray(timestamps, dtype=np.int64)
    logits_arr = None if logits is None else np.asarray(logits, dtype=np.float64)
    hours = ((timestamps + 8 * 3600) // 3600) % 24

    extra_values = extra_values or {}
    extra_arrays = {
        key: np.asarray(value, dtype=np.float64)
        for key, value in extra_values.items()
    }

    metrics: Dict[int, Dict[str, float]] = {}
    for hour in range(24):
        mask = hours == hour
        h_probs = probs[mask]
        h_labels = labels[mask]
        row_count = int(mask.sum())
        hour_metrics: Dict[str, float] = {
            "rows": row_count,
            "auc": 0.0,
            "positive_rate": _mean_or_zero(h_labels.astype(np.float64)),
            "pred_mean": _mean_or_zero(h_probs),
            "pos_pred_mean": 0.0,
            "neg_pred_mean": 0.0,
            "pred_gap": 0.0,
            "pos_logit_mean": 0.0,
            "neg_logit_mean": 0.0,
            "logit_gap": 0.0,
            "pred_p10": 0.0,
            "pred_p50": 0.0,
            "pred_p90": 0.0,
        }

        if row_count > 0:
            if len(np.unique(h_labels)) >= 2:
                hour_metrics["auc"] = float(roc_auc_score(h_labels, h_probs))
            hour_metrics["pred_p10"] = float(np.percentile(h_probs, 10))
            hour_metrics["pred_p50"] = float(np.percentile(h_probs, 50))
            hour_metrics["pred_p90"] = float(np.percentile(h_probs, 90))

            pos_mask = h_labels == 1
            neg_mask = h_labels == 0
            hour_metrics["pos_pred_mean"] = _mean_or_zero(h_probs[pos_mask])
            hour_metrics["neg_pred_mean"] = _mean_or_zero(h_probs[neg_mask])
            hour_metrics["pred_gap"] = (
                hour_metrics["pos_pred_mean"] - hour_metrics["neg_pred_mean"]
            )
            if logits_arr is not None:
                h_logits = logits_arr[mask]
                hour_metrics["pos_logit_mean"] = _mean_or_zero(h_logits[pos_mask])
                hour_metrics["neg_logit_mean"] = _mean_or_zero(h_logits[neg_mask])
                hour_metrics["logit_gap"] = (
                    hour_metrics["pos_logit_mean"] - hour_metrics["neg_logit_mean"]
                )

        for key, values in extra_arrays.items():
            h_values = values[mask]
            base = key[:-5] if key.endswith("_mean") else key
            hour_metrics[key] = _mean_or_zero(h_values)
            if row_count > 0:
                pos_mask = h_labels == 1
                neg_mask = h_labels == 0
                pos_mean = _mean_or_zero(h_values[pos_mask])
                neg_mean = _mean_or_zero(h_values[neg_mask])
            else:
                pos_mean = 0.0
                neg_mean = 0.0
            hour_metrics[f"{base}_pos_mean"] = pos_mean
            hour_metrics[f"{base}_neg_mean"] = neg_mean
            hour_metrics[f"{base}_gap"] = pos_mean - neg_mean

        metrics[hour] = hour_metrics

    return metrics


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss or Focal Loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        sparse_lr: float = 0.05,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_cardinality_threshold: int = 0,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        train_config: Optional[Dict[str, Any]] = None,
        amp: Optional[str] = None,
        ema_decay: float = 0.0,
        eval_diagnostics: bool = False,
    ) -> None:
        self.model: nn.Module = model
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.writer = writer
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        if hasattr(model, 'get_sparse_params'):
            sparse_params = model.get_sparse_params()
            dense_params = model.get_dense_params()
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            logging.info(f"Sparse params: {len(sparse_params)} tensors, {sparse_param_count:,} parameters (Adagrad lr={sparse_lr})")
            logging.info(f"Dense params: {len(dense_params)} tensors, {dense_param_count:,} parameters (AdamW lr={lr})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
            self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                dense_params, lr=lr, betas=(0.9, 0.98)
            )
        else:
            self.sparse_optimizer = None
            self.dense_optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(0.9, 0.98)
            )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_lr: float = sparse_lr
        self.sparse_weight_decay: float = sparse_weight_decay
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.train_config: Optional[Dict[str, Any]] = train_config
        self.eval_diagnostics: bool = eval_diagnostics

        self.amp: Optional[str] = amp
        self.amp_dtype = torch.bfloat16 if amp == 'bf16' else torch.float16
        self.scaler = torch.cuda.amp.GradScaler() if amp == 'fp16' else None
        if amp:
            logging.info(f"AMP enabled: dtype={self.amp_dtype}, GradScaler={'yes' if self.scaler else 'no'}")

        self.ema_decay: float = ema_decay
        self.ema_state: Optional[Dict[str, torch.Tensor]] = None
        if ema_decay > 0:
            self.ema_state = {
                name: param.data.clone()
                for name, param in model.named_parameters()
            }
            logging.info(f"EMA enabled: decay={ema_decay}")

        logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                     f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                     f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}, "
                     f"eval_diagnostics={eval_diagnostics}")

    def _update_ema(self) -> None:
        """Update EMA shadow weights after each training step."""
        if self.ema_state is None:
            return
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                self.ema_state[name].mul_(self.ema_decay).add_(
                    param.data, alpha=1.0 - self.ema_decay
                )

    @contextlib.contextmanager
    def _ema_context(self):
        """Temporarily swap model parameters with EMA weights.

        On entry: copies EMA state into model params (backing up originals).
        On exit:  restores original training weights unconditionally.
        When EMA is disabled (ema_state is None) this is a no-op.
        """
        if self.ema_state is None:
            yield
            return
        backup = {n: p.data.clone() for n, p in self.model.named_parameters()}
        for n, p in self.model.named_parameters():
            p.data.copy_(self.ema_state[n])
        try:
            yield
        finally:
            for n, p in self.model.named_parameters():
                p.data.copy_(backup[n])

    def _build_step_dir_name(self, global_step: int, is_best: bool = False) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64[.best_model]``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        name = ".".join(parts)
        if is_best:
            name += ".best_model"
        return name

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          is copied into ``ckpt_dir``, the ``ns_groups_json`` field is
          rewritten to the bare filename so that ``infer.py`` resolves it
          against ``ckpt_dir`` rather than the original absolute path on
          the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if ns_groups_copied:
                # Override the stored path to a filename relative to ckpt_dir;
                # infer.py already falls back to `<ckpt_dir>/<basename>` when
                # the recorded path is not absolute, which keeps the ckpt
                # portable across hosts.
                cfg_to_dump = dict(self.train_config)
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
        is_best: bool = False,
        skip_model_file: bool = False,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.
            is_best: whether this is a new-best checkpoint.
            skip_model_file: if True, skip writing ``model.pt`` (because the
                caller, e.g. EarlyStopping, has already persisted it to the
                same path). Sidecar files are still (re)written.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step, is_best=is_best)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        if not skip_model_file:
            torch.save(self.model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        self._write_sidecar_files(ckpt_dir)
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _remove_old_best_dirs(self) -> None:
        """Delete stale ``*.best_model`` directories so that only the latest
        best checkpoint is kept on disk.
        """
        pattern = os.path.join(self.save_dir, "global_step*.best_model")
        for old_dir in glob.glob(pattern):
            shutil.rmtree(old_dir)
            logging.info(f"Removed old best_model dir: {old_dir}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            else:
                device_batch[k] = v
        return device_batch

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
    ) -> None:
        """Persist a new-best checkpoint atomically.

        Flow (ordered to avoid leaving empty sidecar-only directories on disk):

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our pre-cleanup and EarlyStopping's internal save decision
           stay in sync.
        2. If unlikely, short-circuit: do nothing on disk. We must NOT
           touch ``self.early_stopping.checkpoint_path`` or call
           ``_write_sidecar_files`` because the target directory may not
           exist yet (sidecar-only dirs would otherwise be created here,
           producing checkpoints with missing ``model.pt``).
        3. If likely, point ``EarlyStopping`` at the canonical
           ``global_stepN.best_model/model.pt`` path, remove any stale
           ``*.best_model`` dirs, then run ``EarlyStopping`` (which writes
           ``model.pt`` when it actually confirms a new best).
        4. Only after ``EarlyStopping`` has confirmed a new best
           (``best_score != old_best``) do we write the sidecar files into
           the freshly-created directory; this is guarded so that a
           razor-close score that tripped ``is_likely_new_best`` but not
           ``EarlyStopping``'s own gate does not create a stray dir.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        if not is_likely_new_best:
            # No new best anticipated: leave disk untouched. The previous
            # best_model dir (with its model.pt + sidecars) remains valid.
            self.early_stopping(val_auc, self.model, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })
            return

        # Point EarlyStopping at the canonical best-model location for this
        # step. Only done on the likely-new-best branch so that a skipped
        # save never leaks the unused path into EarlyStopping state.
        best_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step, is_best=True),
        )
        self.early_stopping.checkpoint_path = os.path.join(best_dir, "model.pt")

        # Remove stale best dirs first so EarlyStopping's write is the only
        # I/O needed when a new best is confirmed.
        self._remove_old_best_dirs()

        self.early_stopping(val_auc, self.model, {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        })

        # Write sidecar files only when EarlyStopping actually confirmed a
        # new best and wrote model.pt. If the score tripped our heuristic
        # but EarlyStopping internally declined to save, skip to avoid
        # creating an empty (sidecar-only) checkpoint directory.
        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._save_step_checkpoint(
                total_step, is_best=True, skip_model_file=True)

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        print("Start training (PCVRHyFormer)")
        self.model.train()
        total_step = 0

        for epoch in range(1, self.num_epochs + 1):
            train_pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                              dynamic_ncols=True)
            loss_sum = 0.0

            for step, batch in train_pbar:
                loss = self._train_step(batch)
                self._update_ema()
                total_step += 1
                loss_sum += loss

                if self.writer:
                    self.writer.add_scalar('Loss/train', loss, total_step)

                train_pbar.set_postfix({"loss": f"{loss:.4f}"})

                # Step-level validation (only when eval_every_n_steps > 0).
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    with self._ema_context():
                        val_auc, val_logloss = self.evaluate(epoch=epoch)
                        self.model.train()
                        torch.cuda.empty_cache()
                        logging.info(f"Step {total_step} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")
                        if self.writer:
                            self.writer.add_scalar('AUC/valid', val_auc, total_step)
                            self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)
                        self._handle_validation_result(total_step, val_auc, val_logloss)

                    if self.early_stopping.early_stop:
                        logging.info(f"Early stopping at step {total_step}")
                        return

            logging.info(f"Epoch {epoch}, Average Loss: {loss_sum / len(self.train_loader)}")

            with self._ema_context():
                val_auc, val_logloss = self.evaluate(epoch=epoch)
                self.model.train()
                torch.cuda.empty_cache()
                logging.info(f"Epoch {epoch} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")
                if self.writer:
                    self.writer.add_scalar('AUC/valid', val_auc, total_step)
                    self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)
                self._handle_validation_result(total_step, val_auc, val_logloss)

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

            # After the configured epoch, reinitialize high-cardinality sparse
            # params (Embeddings) as a form of cold restart to reduce overfit.
            # Reference: KuaiShou Tech., "MultiEpoch: Reusing Training Data
            # for Click-Through Rate Prediction",
            # https://arxiv.org/pdf/2305.19531
            if epoch >= self.reinit_sparse_after_epoch and self.sparse_optimizer is not None:
                # Snapshot Adagrad state per parameter via data_ptr, so state
                # of low-cardinality embeddings can be preserved across rebuild.
                old_state: Dict[int, Any] = {}
                for group in self.sparse_optimizer.param_groups:
                    for p in group['params']:
                        if p.data_ptr() in self.sparse_optimizer.state:
                            old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

                reinit_ptrs = self.model.reinit_high_cardinality_params(self.reinit_cardinality_threshold)
                sparse_params = self.model.get_sparse_params()
                self.sparse_optimizer = torch.optim.Adagrad(
                    sparse_params, lr=self.sparse_lr, weight_decay=self.sparse_weight_decay
                )
                # Restore optimizer state for low-cardinality embeddings only.
                restored = 0
                for p in sparse_params:
                    if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                        self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                        restored += 1
                logging.info(f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                             f"restored optimizer state for {restored} low-cardinality params")

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
        seq_domains = device_batch['_seq_domains']
        seq_data: Dict[str, torch.Tensor] = {}
        seq_lens: Dict[str, torch.Tensor] = {}
        seq_time_buckets: Dict[str, torch.Tensor] = {}
        seq_hour_buckets: Dict[str, torch.Tensor] = {}
        seq_dows: Dict[str, torch.Tensor] = {}
        for domain in seq_domains:
            seq_data[domain] = device_batch[domain]
            seq_lens[domain] = device_batch[f'{domain}_len']
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
            seq_hour_buckets[domain] = device_batch.get(
                f'{domain}_hour_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
            seq_dows[domain] = device_batch.get(
                f'{domain}_dow',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
        return ModelInput(
            user_int_feats=device_batch['user_int_feats'],
            item_int_feats=device_batch['item_int_feats'],
            user_dense_feats=device_batch['user_dense_feats'],
            item_dense_feats=device_batch['item_dense_feats'],
            seq_data=seq_data,
            seq_lens=seq_lens,
            seq_time_buckets=seq_time_buckets,
            request_hour=device_batch.get('request_hour'),
            request_dow=device_batch.get('request_dow'),
            request_hour_bucket=device_batch.get('request_hour_bucket'),
            seq_hour_buckets=seq_hour_buckets,
            seq_dows=seq_dows,
        )

    def _train_step(self, batch: Dict[str, Any]) -> float:
        """Run a single training step and return the scalar loss value."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label'].float()

        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

        model_input = self._make_model_input(device_batch)

        amp_ctx = (
            torch.autocast(device_type=self.device.split(':')[0], dtype=self.amp_dtype)
            if self.amp else contextlib.nullcontext()
        )
        with amp_ctx:
            logits = self.model(model_input).squeeze(-1)
            if self.loss_type == 'focal':
                loss = sigmoid_focal_loss(logits, label, alpha=self.focal_alpha, gamma=self.focal_gamma)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, label)

        if self.scaler is not None:  # fp16
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.unscale_(self.sparse_optimizer)
            # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug observed
            # with certain tensor shapes in this project.
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0, foreach=False)
            self.scaler.step(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.step(self.sparse_optimizer)
            self.scaler.update()
        else:  # bf16 or no AMP
            loss.backward()
            # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug observed
            # with certain tensor shapes in this project.
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0, foreach=False)
            self.dense_optimizer.step()
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.step()

        return loss.item()

    def _extract_validation_diagnostics(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Extract per-row diagnostics that help explain hour-slice AUC."""
        diagnostics: Dict[str, torch.Tensor] = {}
        for domain in batch.get('_seq_domains', []):
            key = f'{domain}_len'
            if key in batch:
                diagnostics[f'seq_{domain}_len_mean'] = batch[key].float().cpu()

        pair_module = getattr(self.model, 'user_pair_tokenizer', None)
        if pair_module is None:
            pair_module = getattr(self.model, 'user_pair_projector', None)
        pair_specs = getattr(pair_module, 'pair_feature_specs', None)
        if not pair_specs or 'user_int_feats' not in batch or 'user_dense_feats' not in batch:
            return diagnostics

        user_int = batch['user_int_feats'].long()
        user_dense = batch['user_dense_feats'].float()
        weight_chunks = []
        valid_chunks = []
        for _, int_offset, dense_offset, length, _ in pair_specs:
            ids = user_int[:, int_offset:int_offset + length]
            raw_weights = user_dense[:, dense_offset:dense_offset + length]
            weights = torch.log1p(torch.clamp(torch.nan_to_num(raw_weights), min=0.0))
            valid = ids != 0
            weights = weights * valid.float()
            weight_chunks.append(weights)
            valid_chunks.append(valid.float())

        all_weights = torch.cat(weight_chunks, dim=1)
        all_valid = torch.cat(valid_chunks, dim=1)
        valid_count = all_valid.sum(dim=1)
        weight_sum = all_weights.sum(dim=1)
        max_weight = all_weights.max(dim=1).values
        max_ratio = torch.where(
            weight_sum > 0,
            max_weight / weight_sum.clamp(min=1e-6),
            torch.zeros_like(weight_sum),
        )
        prob = all_weights / weight_sum.unsqueeze(1).clamp(min=1e-6)
        entropy = -(prob * torch.log(prob.clamp(min=1e-8))).sum(dim=1)
        entropy_norm = torch.where(
            weight_sum > 0,
            entropy / torch.log(valid_count.clamp(min=2.0)),
            torch.zeros_like(entropy),
        )

        diagnostics['pair_valid_count_mean'] = valid_count.cpu()
        diagnostics['pair_weight_sum_log_mean'] = torch.log1p(weight_sum).cpu()
        diagnostics['pair_max_ratio_mean'] = max_ratio.cpu()
        diagnostics['pair_entropy_norm_mean'] = entropy_norm.cpu()
        return diagnostics

    def _format_hour_values(
        self,
        metrics: Dict[int, Dict[str, float]],
        key: str,
        decimals: Optional[int] = 4,
    ) -> str:
        parts = []
        for hour in range(24):
            value = metrics[hour].get(key, 0.0)
            if decimals is None:
                parts.append(f"h{hour:02d}={int(value)}")
            else:
                parts.append(f"h{hour:02d}={float(value):.{decimals}f}")
        return " ".join(parts)

    def _log_hour_slice_metrics(
        self,
        metrics: Dict[int, Dict[str, float]],
        epoch: Optional[int] = None,
    ) -> None:
        """Log hour diagnostics only to text logs, not TensorBoard."""
        logging.info(
            "Validation hour rows UTC+8: "
            + self._format_hour_values(metrics, "rows", decimals=None)
        )
        for key in [
            "auc",
            "positive_rate",
            "pred_mean",
            "pos_pred_mean",
            "neg_pred_mean",
            "pred_gap",
            "logit_gap",
            "pred_p10",
            "pred_p50",
            "pred_p90",
        ]:
            logging.info(
                f"Validation hour {key} UTC+8: "
                + self._format_hour_values(metrics, key)
            )

        base_keys = set(metrics[0].keys())
        logged = {
            "rows", "auc", "positive_rate", "pred_mean", "pos_pred_mean",
            "neg_pred_mean", "pred_gap", "pos_logit_mean", "neg_logit_mean",
            "logit_gap", "pred_p10", "pred_p50", "pred_p90",
        }
        for key in sorted(base_keys - logged):
            logging.info(
                f"Validation hour {key} UTC+8: "
                + self._format_hour_values(metrics, key)
            )

    def _log_user_pair_gate(self) -> None:
        gate = getattr(self.model, 'user_pair_residual_gate', None)
        if gate is not None:
            logging.info(f"User pair residual gate: {float(gate.detach().cpu()):.6f}")

    def _log_time_bias_diagnostics(self) -> None:
        getter = getattr(self.model, 'get_time_bias_diagnostics', None)
        if getter is None:
            return
        diagnostics = getter()
        for key, value in diagnostics.items():
            logging.info(f"Time cross bias {key}: {float(value):.6f}")

    def evaluate(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        print("Start Evaluation (PCVRHyFormer) - validation")
        self.model.eval()
        if not epoch:
            epoch = -1

        pbar = tqdm(enumerate(self.valid_loader), total=len(self.valid_loader))

        all_logits_list = []
        all_labels_list = []
        collect_diagnostics = getattr(self, 'eval_diagnostics', False)
        all_timestamps_list = [] if collect_diagnostics else None
        diagnostics_lists: Dict[str, list] = {}

        with torch.no_grad():
            for step, batch in pbar:
                logits, labels, timestamps, diagnostics = self._evaluate_step(
                    batch,
                    collect_diagnostics=collect_diagnostics,
                )
                all_logits_list.append(logits.detach().cpu())
                all_labels_list.append(labels.detach().cpu())
                if collect_diagnostics:
                    assert all_timestamps_list is not None
                    all_timestamps_list.append(timestamps.detach().cpu())
                    for key, value in diagnostics.items():
                        diagnostics_lists.setdefault(key, []).append(value.detach().cpu())

        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0).long()

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()
        logits_np = all_logits.numpy()
        timestamps_np = None
        extra_np = {}
        if collect_diagnostics:
            assert all_timestamps_list is not None
            all_timestamps = torch.cat(all_timestamps_list, dim=0).long()
            timestamps_np = all_timestamps.numpy()
            extra_np = {
                key: torch.cat(values, dim=0).numpy()
                for key, values in diagnostics_lists.items()
            }

        # Filter NaN predictions (may appear if gradients explode).
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            n_nan = int(nan_mask.sum())
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]
            logits_np = logits_np[valid_mask]
            if collect_diagnostics and timestamps_np is not None:
                timestamps_np = timestamps_np[valid_mask]
                extra_np = {key: value[valid_mask] for key, value in extra_np.items()}

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')

        if collect_diagnostics and timestamps_np is not None:
            hour_metrics = compute_hour_slice_metrics(
                probs,
                labels_np,
                timestamps_np,
                logits=logits_np,
                extra_values=extra_np,
            )
            self._log_hour_slice_metrics(hour_metrics, epoch=epoch)
            self._log_user_pair_gate()
            self._log_time_bias_diagnostics()

        return auc, logloss

    def _evaluate_step(
        self,
        batch: Dict[str, Any],
        collect_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Run a single validation step and return logits, labels and diagnostics."""
        diagnostics = (
            self._extract_validation_diagnostics(batch)
            if collect_diagnostics else {}
        )
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']
        timestamp = device_batch['timestamp']

        model_input = self._make_model_input(device_batch)
        logits, _ = self.model.predict(model_input)  # (B, 1), (B, D)
        logits = logits.squeeze(-1)  # (B,)

        return logits, label, timestamp, diagnostics
