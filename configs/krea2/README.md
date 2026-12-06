# `configs/krea2/` —— 旧扁平配方（历史）

状态：**已被取代**，不要再按这里的形状写新配方。

Krea-2 训练现在走 `library/krea2_train/`（逐字 vendor 自 `scvxzf1/krea2-webui`），
配置是上游那条 `base.toml → presets.toml → methods/<method>.toml → CLI` 链，
快照在 `library/krea2_train/configs/`（不要手改，`scripts/krea2/sync_from_webui.py` 会覆盖）。

调用方式与上游一致：

```powershell
python tasks.py lora METHOD=krea2_lora PRESET=default
python tasks.py lora METHOD=krea2_lora_4060_8gb PRESET=default --max_train_steps 210
```

这里遗留的 `*.toml` 是 2026-12-06 之前手写 trainer 的扁平配方（键名 = 当时的
`TrainRequest` 字段，例如 `rank` / `alpha` / `lr` / `max_steps` / `timestep_sampling="sigma"`），
只作参数记录保留。要复用里面的数值，按下面的对照搬到 method 格式：

| 旧扁平键 | 新 method 键 |
| --- | --- |
| `model` | `pretrained_model_name_or_path`（NF4 自包含再配 `base_compute="nf4"` + `nf4_prequantized_path`） |
| `rank` / `alpha` | `network_dim` / `network_alpha` |
| `target_preset` | `krea2_target_preset` |
| `lr` / `lr_scheduler` / `warmup_steps` | `learning_rate` / `lr_scheduler` / `lr_warmup_steps` |
| `max_steps` / `batch_size` / `seed` | `max_train_steps` / （`[[datasets]] batch_size`）/ `seed` |
| `dropout` | `network_dropout` |
| `save_every_n_steps` / `save_last_n` | `save_every_n_steps` / `save_last_n_steps` |
| `cache` / `image_dir` | `base.toml` 的 `lora_cache_dir` / `resized_image_dir`（studio 会自动生成） |
| `timestep_sampling` | **删掉**：Krea-2 一律 `krea2_shift`，旧值会被 compat 层改写 |

自己项目的配方应放在**用户配置根**里用 `ANIMA_CONFIGS_ROOT` 指过去，不要写进
`library/krea2_train/configs/`（那是生成目录）。计划与来龙去脉见
[`downstream/krea2-line-plan.md`](../../downstream/krea2-line-plan.md)。
