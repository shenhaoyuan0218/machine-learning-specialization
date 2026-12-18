"""
- Part 1: Model Representation（一元线性回归模型表示与预测）
- Part 2: Cost Function（代价函数、1D 抛物线直觉、2D 等高线与 3D 碗状曲面）
- Part 3: AI Infra 迁移（PyTorch GPU 向量化实现与数值对齐校验）
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def load_csv(csv_path, fallback_x, fallback_y):
    """优先读取本地/云端 CSV，若未上传则自动使用兜底数据"""
    if os.path.exists(csv_path):
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        return data[:, 0], data[:, 1]
    return np.array(fallback_x, dtype=np.float64), np.array(fallback_y, dtype=np.float64)


# ==========================================
# Part 1: Model Representation（模型表示）
# ==========================================
def compute_model_output(x: np.ndarray, w: float, b: float) -> np.ndarray:
    """原课循环版：计算 f_{w,b}(x^(i)) = w * x^(i) + b"""
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
    return f_wb


def compute_model_output_vec(x: np.ndarray, w: float, b: float) -> np.ndarray:
    """NumPy 向量化版（无 for 循环）"""
    return w * x + b


def run_part1_model_representation(x_small, y_small, w=200.0, b=100.0):
    print("=== Part 1: Model Representation（模型表示）===")
    m = x_small.shape[0]
    print(f"x_train = {x_small}, y_train = {y_small}, 样本数 m = {m}")

    f_wb_loop = compute_model_output(x_small, w, b)
    f_wb_vec = compute_model_output_vec(x_small, w, b)
    assert np.allclose(f_wb_loop, f_wb_vec, atol=1e-6), "循环版与向量化预测未对齐！"

    # 预测 1200 sqft (x = 1.2) 的房价
    cost_1200sqft = w * 1.2 + b
    print(f"参数 (w={w}, b={b}) -> 预测值: {f_wb_vec}")
    print(f"预测 1200 sqft 房屋价格: ${cost_1200sqft:.0f} thousand dollars")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_small, f_wb_vec, c="#0066CC", label=f"Our Prediction (w={w}, b={b})")
    ax.scatter(x_small, y_small, marker="x", c="#D62728", s=90, label="Actual Values", zorder=5)
    ax.set_title("Part 1: Housing Prices (Model Representation)")
    ax.set_xlabel("Size (1000 sqft)")
    ax.set_ylabel("Price (1000s of dollars)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("part1_model_fit.png")
    plt.close(fig)
    print("已保存拟合图: part1_model_fit.png\n")
    return f_wb_vec


# ==========================================
# Part 2: Cost Function（代价函数）
# ==========================================
def compute_cost(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    """原课循环版：计算 J(w, b) = (1 / 2m) * sum((w * x^(i) + b - y^(i))^2)"""
    m = x.shape[0]
    cost_sum = 0.0
    for i in range(m):
        f_wb = w * x[i] + b
        cost_sum += (f_wb - y[i]) ** 2
    return (1.0 / (2.0 * m)) * cost_sum


def compute_cost_vec(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    """NumPy 向量化版代价函数"""
    return float(np.mean(((w * x + b) - y) ** 2) * 0.5)


def run_part2_cost_function(x_small, y_small, x_large, y_large, b_fixed=100.0, w_demo=150.0):
    print("=== Part 2: Cost Function（代价函数）===")
    for w_test in [100.0, 150.0, 200.0, 250.0]:
        c_loop = compute_cost(x_small, y_small, w_test, b_fixed)
        c_vec = compute_cost_vec(x_small, y_small, w_test, b_fixed)
        assert np.isclose(c_loop, c_vec, atol=1e-6)
        print(f"w = {w_test:5.1f}, b = {b_fixed:5.1f} -> J(w, b) = {c_loop:8.2f}")

    # 2.1 1D 代价函数直觉图（拟合误差线 + J(w) 抛物线）
    w_range = np.linspace(0, 400, 200)
    costs = np.array([compute_cost_vec(x_small, y_small, wv, b_fixed) for wv in w_range])
    demo_cost = compute_cost_vec(x_small, y_small, w_demo, b_fixed)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    y_pred = compute_model_output_vec(x_small, w_demo, b_fixed)
    ax1.scatter(x_small, y_small, marker="x", c="#D62728", s=90, label="Actual Values", zorder=5)
    ax1.plot(x_small, y_pred, c="#0066CC", label=f"Prediction (w={w_demo}, b={b_fixed})")
    for xi, yi, ypi in zip(x_small, y_small, y_pred):
        ax1.vlines(xi, min(yi, ypi), max(yi, ypi), colors="#FF7F0E", linestyles="dotted", linewidth=2)
    ax1.set_title("Part 2.1: Fit & Prediction Errors")
    ax1.set_xlabel("Size (1000 sqft)")
    ax1.set_ylabel("Price (1000s of dollars)")
    ax1.legend()

    ax2.plot(w_range, costs, c="#0066CC", label=f"J(w) with b={b_fixed}")
    ax2.scatter([w_demo], [demo_cost], c="#FF7F0E", s=80, zorder=5, label=f"Current w={w_demo}, J={demo_cost:.1f}")
    ax2.scatter([200.0], [0.0], c="#2CA02C", s=100, marker="*", zorder=6, label="Min w=200, J=0")
    ax2.set_title("Part 2.1: Cost J(w) vs. w")
    ax2.set_xlabel("w")
    ax2.set_ylabel("Cost J(w)")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("part2_cost_1d.png")
    plt.close(fig)
    print("已保存 1D 代价直觉图: part2_cost_1d.png")

    # 2.2 6点数据集：2D 等高线 + 3D 碗状曲面（NumPy 广播实战）
    w_vals = np.linspace(50, 350, 100)
    b_vals = np.linspace(-150, 200, 100)
    W, B = np.meshgrid(w_vals, b_vals)
    preds = W[:, :, None] * x_large[None, None, :] + B[:, :, None]
    J_grid = 0.5 * np.mean((preds - y_large[None, None, :]) ** 2, axis=2)

    min_idx = np.unravel_index(np.argmin(J_grid), J_grid.shape)
    w_min, b_min, j_min = W[min_idx], B[min_idx], J_grid[min_idx]
    print(f"[6点数据集网格搜索] 近似最优: w ≈ {w_min:.1f}, b ≈ {b_min:.1f}, 最小 J ≈ {j_min:.2f}")

    fig = plt.figure(figsize=(13, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    levels = np.geomspace(j_min + 1, np.max(J_grid) * 0.5, 18)
    cs = ax1.contour(W, B, J_grid, levels=levels, cmap="viridis")
    ax1.clabel(cs, inline=True, fontsize=8, fmt="%.0f")
    ax1.scatter([w_min], [b_min], c="#D62728", marker="*", s=120, label=f"Min (w={w_min:.0f}, b={b_min:.0f})")
    ax1.set_title("Part 2.2: Cost Contour J(w, b)")
    ax1.set_xlabel("w")
    ax1.set_ylabel("b")
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(W, B, J_grid, cmap="viridis", alpha=0.85, edgecolor="none")
    ax2.scatter([w_min], [b_min], [j_min], c="#D62728", s=60)
    ax2.set_title("Part 2.2: 3D Cost Surface (Soup Bowl)")
    ax2.set_xlabel("w")
    ax2.set_ylabel("b")
    ax2.set_zlabel("J(w, b)")
    ax2.view_init(elev=28, azim=-130)
    plt.tight_layout()
    plt.savefig("part2_cost_2d_3d.png")
    plt.close(fig)
    print("已保存 2D/3D 代价曲面图: part2_cost_2d_3d.png\n")


# ==========================================
# Part 3: AI Infra 迁移 — PyTorch GPU 对齐校验
# ==========================================
def run_part3_pytorch_verify(x_small, x_large, y_large):
    print("=== Part 3: PyTorch GPU 向量化对齐校验 ===")
    try:
        import torch
        import torch.nn.functional as F

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 校验 Part 1 模型输出
        x_s_t = torch.tensor(x_small, dtype=torch.float32, device=device)
        pred_np = compute_model_output(x_small, 200.0, 100.0)
        pred_t = 200.0 * x_s_t + 100.0
        assert np.allclose(pred_np, pred_t.cpu().numpy(), atol=1e-5)

        # 校验 Part 2 代价函数（注意 PyTorch mse_loss 为 1/m，需乘 0.5）
        x_l_t = torch.tensor(x_large, dtype=torch.float32, device=device)
        y_l_t = torch.tensor(y_large, dtype=torch.float32, device=device)
        w_chk, b_chk = 209.0, 2.4
        cost_np = compute_cost(x_large, y_large, w_chk, b_chk)
        cost_t = 0.5 * F.mse_loss(w_chk * x_l_t + b_chk, y_l_t)
        assert np.isclose(cost_np, cost_t.item(), atol=1e-3)

        print(f"[PyTorch 校验全部通过] 运行设备: {device}")
        print(f"  - Part 1 模型输出对齐: {pred_t.cpu().numpy()}")
        print(f"  - Part 2 代价函数对齐: NumPy J={cost_np:.4f} | PyTorch J={cost_t.item():.4f}")
    except ImportError:
        print("未安装 PyTorch，跳过 Part 3 校验。")


def main():
    if os.path.exists("plot_style.mplstyle"):
        plt.style.use("plot_style.mplstyle")

    x_small, y_small = load_csv("housing_data_small.csv", [1.0, 2.0], [300.0, 500.0])
    x_large, y_large = load_csv(
        "housing_data_large.csv",
        [1.0, 1.7, 2.0, 2.5, 3.0, 3.2],
        [250.0, 300.0, 480.0, 430.0, 630.0, 730.0],
    )

    run_part1_model_representation(x_small, y_small, w=200.0, b=100.0)
    run_part2_cost_function(x_small, y_small, x_large, y_large, b_fixed=100.0, w_demo=150.0)
    run_part3_pytorch_verify(x_small, x_large, y_large)


if __name__ == "__main__":
    main()
