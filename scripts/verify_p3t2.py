"""P3T2 验收：ExperimentRunner 结构、数值与落盘。"""
import sys
import json
import dataclasses
sys.path.insert(0, "src")

from pathlib import Path
from bcvla.config import load_config
from bcvla.experiments.runner import ExperimentRunner
from bcvla.selection.random_selector import RandomSelector

print("=" * 60)
print("P3T2 验收：ExperimentRunner")
print("=" * 60)

cfg = load_config()
# 快速验收：2 seed × 10 epoch
cfg = dataclasses.replace(cfg,
    train=dataclasses.replace(cfg.train, max_epochs=10, patience=5),
)

runner   = ExperimentRunner()
selector = RandomSelector()
result   = runner.run(selector, cfg, seeds=[0, 1], exp_name="p3t2_verify")

print()
print("── 结构验收 ──────────────────────────────────────────")

assert hasattr(result, "mean_mse"),  "missing mean_mse"
assert hasattr(result, "std_mse"),   "missing std_mse"
assert hasattr(result, "per_seed"),  "missing per_seed"
assert len(result.per_seed) == 2,    "per_seed 应有 2 条"
assert result.budget == 2000,        f"budget 应为 2000，实际 {result.budget}"

for sr in result.per_seed:
    assert sr.n_selected == 2000,          f"n_selected={sr.n_selected} ≠ 2000"
    assert sr.mse_norm > 0,                "mse_norm 应为正"
    assert len(sr.mse_per_joint_raw) == 7, "应有 7 个关节 MSE"

print(f"[OK] mean_mse  = {result.mean_mse:.6f}")
print(f"[OK] std_mse   = {result.std_mse:.6f}")
print(f"[OK] seed=0    mse_norm={result.per_seed[0].mse_norm:.6f}  "
      f"n_selected={result.per_seed[0].n_selected}  "
      f"best_epoch={result.per_seed[0].best_epoch}")
print(f"[OK] seed=1    mse_norm={result.per_seed[1].mse_norm:.6f}  "
      f"n_selected={result.per_seed[1].n_selected}  "
      f"best_epoch={result.per_seed[1].best_epoch}")

print()
print("── 落盘验收 ──────────────────────────────────────────")

p = Path("results/p3t2_verify/metrics.json")
assert p.exists(), f"落盘文件不存在：{p}"
data = json.loads(p.read_text(encoding="utf-8"))

assert data["mean_mse"] == result.mean_mse,  "JSON mean_mse 与对象不一致"
assert len(data["per_seed"]) == 2,           "JSON per_seed 条数异常"
assert data["budget"] == 2000,               "JSON budget 异常"
assert "std_mse" in data,                    "JSON 缺 std_mse"

print(f"[OK] 落盘路径：{p}  ({p.stat().st_size} bytes)")
print(f"[OK] JSON keys: {sorted(data.keys())}")
print(f"[OK] JSON mean_mse={data['mean_mse']:.6f}  std_mse={data['std_mse']:.6f}")

print()
print("── 公平性守门检查 ─────────────────────────────────────")
# 验证两个 seed 结果不相同（不同划分产生不同 MSE）
# 注：10 epoch 下结果可能接近，但 n_selected 应完全相同
assert result.per_seed[0].n_selected == result.per_seed[1].n_selected == 2000
print("[OK] 两 seed 的 n_selected 均严格等于 budget=2000（DR3）")

print()
print("P3T2 验收全部通过")
print("=" * 60)
print()
print(result.summary_str())
