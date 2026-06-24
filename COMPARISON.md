# Baseline vs Bestmodel 对比分析

- `baseline/` 对应官方 baseline 代码（`taac-main/baselines/official/{train,eval}`）
- `bestmodel/` 对应改进后的模型代码（`TAAC_Bestmodel`）

## 一、模型结构改进（model.py）

### 1. 引入时间感知的 Cross-Attention Bias
Baseline 的 Query Decoding 阶段对序列做注意力时只用 padding mask，没有利用"什么时候发生的行为"这一信息。Bestmodel 新增了 `TimeAwareCrossAttentionBias` 模块，用 hour/dow/lag 学习一个可门控的 additive bias 注入到注意力 logits 里：

```python
class TimeAwareCrossAttentionBias(nn.Module):
    """Gated hour/dow/lag bias for query-to-history cross-attention."""
    ...
    def forward(self, time_buckets, request_hour, request_dow,
                request_hour_bucket, seq_hour_buckets, seq_dows,
                domain_idx, num_queries):
        ...
        slopes = F.softplus(slope_raw).unsqueeze(-1)
        recency_bias = -slopes * norm_lag.unsqueeze(1)
        ...
        gate = torch.sigmoid(self.global_gate)
        bias = gate * (recency_bias + free_bias + long_bias + same_period_bias)
```

并通过 `additive_bias` 参数一路传入 `MultiHeadAttention.forward`，SDPA 时把它和 key_padding_mask 合并成 float mask，而不是简单的 0/1 bool mask。这让模型可以学到"近期行为权重更高""同一小时段/同一星期的历史行为更相关"等先验，由 `--use_time_cross_bias` 开关控制。

### 2. 序列池化由 MeanPool 换成 DIN 风格的 Target-Aware Attention Pooling
Baseline 的 GlobalInfo 拼接是简单的 `MeanPool(Seq_i)`：

```python
# baseline
valid_mask = ~seq_padding_masks[i]
seq_sum = (seq_tokens_list[i] * valid_mask_expanded).sum(dim=1)
seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)
seq_pooled = seq_sum / seq_count
```

Bestmodel 换成了类似 DIN 的 target-aware 加权池化：先用 NS token 投影出一个 attention query，再和序列里每个 token 做点积、softmax，得到针对当前候选 item 的权重：

```python
din_q = self.din_query_projs[i](ns_flat)          # (B, D) 由 NS 信息生成的查询
sim = (seq_tokens_list[i] * din_q.unsqueeze(1)).sum(-1)
sim = sim.masked_fill(~valid_mask, -1e9)
weights = F.softmax(sim, dim=-1)
seq_pooled = (seq_tokens_list[i] * weights.unsqueeze(-1)).sum(dim=1)
```

让序列摘要"知道"当前候选 item 是什么，是 baseline 缺失的 target-aware 信号。

### 3. 新增 UserPairNSTokenizer（成对 user int/dense 特征单独建模）
Baseline 把所有 user 离散/连续特征各自走标准 Embedding/MLP；Bestmodel 新增了 `UserPairNSTokenizer`，把 id 类特征（fid=62/63/64/65/66，即 `PAIR_USER_FIDS`）和其对应的权重（dense）配对处理，用全局共享 embedding table + 加权池化（同时计算 mean_pool / weighted_pool / 权重熵 entropy_norm 等统计量）生成单独一个 NS token，相比 baseline 把它们当独立标量特征处理表达力更强。

### 4. 减少无用 Embedding 参数
Baseline 给 feature_specs 里所有非 skip 的 fid 都建 embedding：

```python
for vs, offset, length in feature_specs:
    skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
```

Bestmodel 增加了"是否真正被任何 NS group 使用"的判断，没被分组用到的 fid 直接跳过建表：

```python
used_feature_indices = {fid_idx for group in groups for fid_idx in group}
for fid_idx, (vs, offset, length) in enumerate(feature_specs):
    skip = (
        fid_idx not in used_feature_indices
        or int(vs) <= 0
        or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
    )
```
节省显存、减少无效参数。

### 5. 新增频域（FFT）特征 NS token
`num_spectral_bins` 参数把每个序列域抽取的 FFT 频率分量投影成一个额外 NS token，引入周期性信号，是 baseline 完全没有的。

## 二、特征工程改进（dataset.py）

### 1. 合成周期性时间特征（sin/cos 离散化）
Baseline 没有显式时间特征。Bestmodel 新增：

```python
_FID_SIN_HOUR = 9003  # sin(2π·hour/24) 离散化
_FID_COS_HOUR = 9004
_FID_SIN_DOW  = 9005
_FID_COS_DOW  = 9006
_N_TIME_BUCKETS = 20

sin_hour = np.sin(2 * np.pi * hour_raw / 24)
cos_hour = np.cos(2 * np.pi * hour_raw / 24)
...
def _to_bucket(x):
    raw = np.floor((x + 1) / 2 * _N_TIME_BUCKETS).astype(np.int64)
    return np.clip(raw, 0, _N_TIME_BUCKETS - 1) + 1
```
用 sin/cos 双分量保留时间的周期性（避免 23 点和 0 点被当作"距离很远"），再离散化为 embedding 可查的 bucket。同时给序列里的历史行为也算出 `seq_hour_bucket` / `seq_dow`，供 `TimeAwareCrossAttentionBias` 使用。

### 2. Item ID Hash 与 Item 11 存在性标记
新增合成特征 `_FID_ITEM_ID_HASH`（对 item_id 取模哈希进 65536 个桶）和 `_FID_ITEM_11_PRESENT`（标记某 item 特征是否缺失），baseline 没有这类衍生特征。

### 3. 序列侧信息哈希分桶（降低高基数 embedding 体量）
```python
_SEQ_HASH_BUCKET_SIZES = {
    ("seq_b", 69): 131072,
    ("seq_c", 29): 65536,
    ...
}
def _hash_seq_values_inplace(values, buckets):
    valid = values > 0
    values[valid] = ((values[valid] - 1) % buckets) + 1
```
对高基数的序列侧信息字段做哈希压缩，baseline 是原样建 embedding（可能导致超大 vocab）。

## 三、训练流程改进（train.py + trainer.py）

### 1. 混合精度训练（AMP）
trainer.py 新增 bf16/fp16 支持：
```python
self.amp_dtype = torch.bfloat16 if amp == 'bf16' else torch.float16
self.scaler = torch.cuda.amp.GradScaler() if amp == 'fp16' else None
...
amp_ctx = torch.autocast(...) if self.amp else contextlib.nullcontext()
with amp_ctx:
    logits = self.model(model_input).squeeze(-1)
    ...
if self.scaler is not None:
    self.scaler.scale(loss).backward()
    ...
```
baseline 全程 fp32，没有 AMP，这能显著提速/省显存。

### 2. EMA（指数滑动平均）权重，验证时切换
```python
def _update_ema(self):
    for name, param in self.model.named_parameters():
        self.ema_state[name].mul_(self.ema_decay).add_(param.data, alpha=1.0-self.ema_decay)

@contextlib.contextmanager
def _ema_context(self):
    ...# 验证时临时换成 EMA 权重，结束后还原
```
验证阶段用 `with self._ema_context(): val_auc, val_logloss = self.evaluate(...)`，能让评估指标更稳定，是 baseline 没有的。

### 3. 按小时切片的诊断指标（compute_hour_slice_metrics）
trainer.py 新增了细粒度诊断函数，对每个 UTC+8 小时单独算 AUC、正样本/负样本预测均值差等：
```python
def compute_hour_slice_metrics(probs, labels, timestamps, logits=None, extra_values=None):
    hours = ((timestamps + 8 * 3600) // 3600) % 24
    for hour in range(24):
        ...
        hour_metrics["auc"] = float(roc_auc_score(h_labels, h_probs))
        hour_metrics["pred_gap"] = hour_metrics["pos_pred_mean"] - hour_metrics["neg_pred_mean"]
```
用于排查模型在不同时段（比如夜间流量稀疏时段）是否存在系统性偏差，由 `--eval_diagnostics` 开关控制，baseline 完全没有这层分析。

### 4. 训练前自动 EDA + 跳过 embedding 的诊断日志
train.py 新增 `run_training_eda`（调用 data_eda.py，baseline 目录里没有这个文件）在训练开始前自动跑数据探查；以及 `collect_skipped_embedding_features` / `log_skipped_embedding_features`，显式打印因为 `emb_skip_threshold` 被跳过建表的具体 fid，方便排查为何某特征没生效。

### 5. 更安全的 NS 分组构建（build_safe_ns_groups）
baseline 直接假设配置里的 fid 都在 schema 里，缺失会直接 KeyError；Bestmodel 的 `build_safe_ns_groups` 对未知 fid 警告而不是崩溃，并自动把未被任何分组覆盖的 fid 汇总进 `__rest__` 分组，避免"配置漏掉某特征导致该特征完全不参与训练"的隐性 bug。

## 总结

这份代码相对 baseline 的改进可以归为三类：

1. **结构上**加了 target-aware（DIN pooling）、时间先验（time bias、sin/cos 时间特征）、频域特征、pair 特征建模，本质是给模型补充了 baseline 缺失的几类强信号特征；
2. **特征工程上**做了哈希压缩、未用特征裁剪，控制参数量和显存；
3. **训练工程上**加了 AMP、EMA、诊断指标、EDA、更健壮的配置校验，是工程鲁棒性和训练效率的提升。
