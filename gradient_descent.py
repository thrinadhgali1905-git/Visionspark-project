"""
Gradient descent comparison for simple linear regression.
Inputs and targets are standardized so learning rates 0.01 and 0.1
can be compared on a stable scale.
Run: python gradient_descent.py
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

STUDY_HOURS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
QUIZ_MARKS = np.array([42, 48, 55, 62, 68, 74, 81, 88])

def gradient_descent(x, y, learning_rate, iterations=200):
    w, b = 0.0, 0.0
    losses = []
    n = len(x)
    for _ in range(iterations):
        prediction = w * x + b
        error = prediction - y
        losses.append(float(np.mean(error ** 2)))
        dw = (2 / n) * np.sum(error * x)
        db = (2 / n) * np.sum(error)
        w -= learning_rate * dw
        b -= learning_rate * db
    final_loss = float(np.mean((w * x + b - y) ** 2))
    return w, b, losses, final_loss

def main():
    x = (STUDY_HOURS - STUDY_HOURS.mean()) / STUDY_HOURS.std(ddof=0)
    y = (QUIZ_MARKS - QUIZ_MARKS.mean()) / QUIZ_MARKS.std(ddof=0)

    result_001 = gradient_descent(x, y, 0.01)
    result_01 = gradient_descent(x, y, 0.1)

    print("Gradient descent comparison (200 iterations)")
    print(f"Learning rate 0.01 final loss: {result_001[3]:.8f}")
    print(f"Learning rate 0.1  final loss: {result_01[3]:.8f}")
    print("Lower final loss indicates a closer fit for this run.")

    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(9, 5.5))
    plt.plot(range(1, 201), result_001[2], label="Learning rate = 0.01")
    plt.plot(range(1, 201), result_01[2], label="Learning rate = 0.1")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (loss)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_comparison.png", dpi=160)
    print("Saved graph to outputs/loss_comparison.png")

if __name__ == "__main__":
    main()
