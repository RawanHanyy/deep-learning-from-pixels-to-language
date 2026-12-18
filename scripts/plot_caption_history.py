import json
from pathlib import Path
import matplotlib.pyplot as plt

# Project paths
root = Path(__file__).resolve().parents[1]
results_dir = root / "reports" / "captioning"

# Load training history
with open(results_dir / "history.json", "r") as f:
    history = json.load(f)

epochs = [row["epoch"] for row in history]
train_loss = [row["train_token_loss"] for row in history]
val_loss = [row["val_token_loss"] for row in history]

# Find the best validation epoch
best_idx = val_loss.index(min(val_loss))
best_epoch = epochs[best_idx]
best_loss = val_loss[best_idx]

# Plot training and validation curves
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epochs, train_loss, label="Training Loss",
        color="royalblue", marker="o", linewidth=2)

ax.plot(epochs, val_loss, label="Validation Loss",
        color="darkorange", marker="s", linewidth=2)

# Highlight the selected model
ax.axvline(best_epoch, color="green",
           linestyle="--", alpha=0.7, label="Best Model")

ax.scatter(best_epoch, best_loss, color="green",
           s=100, zorder=5)

ax.annotate(
    f"Best Epoch: {best_epoch}\nValidation Loss: {best_loss:.4f}",
    xy=(best_epoch, best_loss),
    xytext=(best_epoch + 2, best_loss + 0.25),
    arrowprops={"arrowstyle": "->", "color": "green"},
    color="green"
)

ax.set_title("Image Captioning - Training and Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Token Loss")
ax.set_xticks(epochs)
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

# Save figure
output_path = results_dir / "training_curves.png"
fig.savefig(output_path, dpi=300, bbox_inches="tight")

print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_loss:.4f}")
print(f"Figure saved to: {output_path}")

plt.show()