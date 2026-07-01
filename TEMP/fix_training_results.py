import json
import re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 设置路径
run_dir = Path("../outputs/Exp3_LoRA-Fine-tune(Video Only)/20260427_101215")
log_path = run_dir / "training_log.txt"
out_png = run_dir / "loss_curve.png"

print(f"📖 读取训练日志: {log_path}")

# 从日志提取所有step和loss
steps_data = []

with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        match = re.search(r'Step\s+(\d+):.*Loss=([0-9.]+)', line)
        if match:
            step = int(match.group(1))
            loss = float(match.group(2))
            steps_data.append({"step": step, "loss": loss})

# 按step排序
steps_data.sort(key=lambda x: x['step'])

total_steps = len(steps_data)
num_epochs = 5
steps_per_epoch = total_steps // num_epochs

print(f"✅ 总共 {total_steps} 步，分为 {num_epochs} 个Epoch，每Epoch约 {steps_per_epoch} 步")

# 按epoch计算损失总和
epoch_sums = []
epoch_numbers = []

for epoch in range(num_epochs):
    start_idx = epoch * steps_per_epoch
    end_idx = (epoch + 1) * steps_per_epoch if epoch < num_epochs - 1 else total_steps

    epoch_losses = [item['loss'] for item in steps_data[start_idx:end_idx]]
    epoch_sum = sum(epoch_losses)

    epoch_sums.append(epoch_sum)
    epoch_numbers.append(epoch + 1)

    print(f"   Epoch {epoch + 1}: {len(epoch_losses)}步, Loss总和={epoch_sum:.4f}")

# 绘图
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epoch_numbers, epoch_sums, marker='o', linestyle='-',
        color='steelblue', linewidth=2.5, markersize=10)

# 标注数值
for epoch, loss_sum in zip(epoch_numbers, epoch_sums):
    ax.annotate(f'{loss_sum:.2f}',
                xy=(epoch, loss_sum),
                xytext=(0, 12),
                textcoords='offset points',
                ha='center',
                fontsize=11,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.7))

ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax.set_ylabel('Total Loss', fontsize=12, fontweight='bold')
ax.set_title('Training Loss by Epoch (Sum)', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(epoch_numbers)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(out_png, dpi=150, bbox_inches='tight')
plt.close()

print(f"\n🎨 损失曲线图已保存: {out_png}")
