import json
import matplotlib.pyplot as plt
import sys

if len(sys.argv) < 2:
    print("Path missing")
    exit(1)

path = sys.argv[1]
with open(path, "r") as f:
    stats = json.load(f)
    iters = stats["iters"]
    train_loss_history = stats["train_loss_hist"]
    test_loss_history = stats["test_loss_hist"]

DISP_INTERVAL = iters // len(train_loss_history)
x = list(range(DISP_INTERVAL, iters + 1, DISP_INTERVAL))
plt.plot(x, train_loss_history, label="Train")
plt.plot(x, test_loss_history, label="Test")

plt.title("Loss History")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()

plt.show()
