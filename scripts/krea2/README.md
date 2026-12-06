# `scripts/krea2/` —— Krea-2 训练的入口壳与 vendor 工具

Krea-2 的**训练逻辑不在这里**：它逐字 vendor 在 `library/krea2_train/`
（来源 `scvxzf1/krea2-webui`，生成物，勿手改）。本目录只有三样东西：

| 文件 | 作用 |
| --- | --- |
| `train.py` | 入口壳：`runpy` 跑 `library/krea2_train/train.py`，只做 sys.path + 把配置链指到包内 `configs/` 快照。CLI 与上游完全一致（`--method/--preset/--methods_subdir/KEY=value`）。 |
| `sync_from_webui.py` | **唯一允许写 `library/krea2_train/` 的东西**：按 import 闭包复制、只改写包内 import、写 `VENDOR.toml`（源提交 + 逐文件 sha256）；`--check` 只校验。 |
| `probe_port.py` | 移植探针（512 档桶 / NF4 自包含底模 / 真实缓存），import 指向 vendored 的 models。 |

## 用法

```powershell
# 与上游同形的调用（推荐走 tasks.py）
python tasks.py lora METHOD=krea2_lora PRESET=default
python tasks.py lora METHOD=krea2_lora_4060_8gb PRESET=default --max_train_steps 210

# 直接调入口（参数与 krea2-webui 的 train.py 相同）
python scripts/krea2/train.py --method krea2_lora --preset default --max_train_steps 20

# 快照自己的配置根（默认是 library/krea2_train/configs）
$env:ANIMA_CONFIGS_ROOT="D:\path\to\my-configs"
```

## 上游变了怎么办

```powershell
python scripts/krea2/sync_from_webui.py --src ../krea2-webui           # 重新生成
python scripts/krea2/sync_from_webui.py --src ../krea2-webui --check   # 只校验（测试里跑这个）
```

`tests/test_krea2_train_vendor.py` 会用 `--check` 与 `--print-config` 对齐（后者要求两边合并
出来的配置逐行相同）守住"没漂"。计划与来龙去脉见
[`downstream/krea2-line-plan.md`](../../downstream/krea2-line-plan.md)。
