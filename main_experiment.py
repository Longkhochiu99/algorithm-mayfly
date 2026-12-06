import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from solar_model import (
    V_MEASURED, I_MEASURED, LB, UB, PARAM_NAMES,
    objective_rmse, simulate_current_exact
)
from moa_base import run_moa
from emoa import run_emoa


def main():
    # Cấu hình thực nghiệm (bạn có thể tăng N_RUNS lên 30 khi lấy số liệu chính thức cho báo cáo)
    N_RUNS = 15          # Số lần chạy độc lập để đánh giá độ ổn định
    POP_SIZE = 40        # Kích thước quần thể
    MAX_ITER = 500       # Số vòng lặp tối đa

    print("=" * 65)
    print("THỰC NGHIỆM TRÍCH XUẤT THAM SỐ PIN MẶT TRỜI (R.T.C FRANCE - SDM)")
    print(f"Cấu hình: {N_RUNS} lần chạy độc lập | Quần thể = {POP_SIZE} | Vòng lặp = {MAX_ITER}")
    print("=" * 65)

    moa_rmses, emoa_rmses = [], []
    moa_curves, emoa_curves = [], []
    best_emoa_params = None
    best_emoa_rmse = float("inf")
    best_moa_params = None
    best_moa_rmse = float("inf")

    t_start = time.time()
    for run in range(N_RUNS):
        seed = 100 + run
        # Chạy MOA gốc
        p_moa, f_moa, c_moa, nfe_moa = run_moa(
            objective_rmse, LB, UB, pop_size=POP_SIZE, max_iter=MAX_ITER, seed=seed
        )
        # Chạy EMOA cải tiến
        p_emoa, f_emoa, c_emoa, nfe_emoa = run_emoa(
            objective_rmse, LB, UB, pop_size=POP_SIZE, max_iter=MAX_ITER, seed=seed
        )

        moa_rmses.append(f_moa)
        emoa_rmses.append(f_emoa)
        moa_curves.append(c_moa)
        emoa_curves.append(c_emoa)

        if f_moa < best_moa_rmse:
            best_moa_rmse = f_moa
            best_moa_params = p_moa
        if f_emoa < best_emoa_rmse:
            best_emoa_rmse = f_emoa
            best_emoa_params = p_emoa

        print(f"Lần chạy {run + 1:02d}/{N_RUNS:02d} -> RMSE MOA: {f_moa:.6e} | RMSE EMOA: {f_emoa:.6e}")

    elapsed = time.time() - t_start
    moa_rmses = np.array(moa_rmses)
    emoa_rmses = np.array(emoa_rmses)

    # 1. In bảng thống kê kết quả RMSE (Min, Mean, Max, Std)
    print("\n" + "=" * 65)
    print("1. BẢNG THỐNG KÊ SAI SỐ RMSE QUA CÁC LẦN CHẠY")
    print("-" * 65)
    print(f"{'Chỉ số':<15} | {'MOA (Gốc)':<22} | {'EMOA (Cải tiến)':<22}")
    print("-" * 65)
    print(f"{'Min (Tốt nhất)':<15} | {np.min(moa_rmses):<22.6e} | {np.min(emoa_rmses):<22.6e}")
    print(f"{'Mean (Trung bình)':<15} | {np.mean(moa_rmses):<22.6e} | {np.mean(emoa_rmses):<22.6e}")
    print(f"{'Max (Tệ nhất)':<15} | {np.max(moa_rmses):<22.6e} | {np.max(emoa_rmses):<22.6e}")
    print(f"{'Std (Độ lệch chuẩn)':<15} | {np.std(moa_rmses):<22.6e} | {np.std(emoa_rmses):<22.6e}")
    print("-" * 65)

    # 2. Kiểm định thống kê Wilcoxon signed-rank ở mức ý nghĩa alpha = 0.05
    stat, p_value = wilcoxon(emoa_rmses, moa_rmses)
    print("\n2. KIỂM ĐỊNH THỐNG KÊ WILCOXON SIGNED-RANK (alpha = 0.05)")
    print(f"   - Giá trị p-value = {p_value:.6e}")
    if p_value < 0.05 and np.mean(emoa_rmses) < np.mean(moa_rmses):
        print("   - Kết luận: EMOA vượt trội hơn MOA CÓ Ý NGHĨA THỐNG KÊ (p < 0.05).")
    else:
        print("   - Kết luận: Chưa đủ cơ sở kết luận sự khác biệt có ý nghĩa thống kê.")

    # 3. In bộ 5 tham số tốt nhất tìm được bởi EMOA
    print("\n3. BỘ 5 THAM SỐ PIN MẶT TRỜI TỐI ƯU TÌM ĐƯỢC BỞI EMOA")
    print("-" * 65)
    for name, val_m, val_e in zip(PARAM_NAMES, best_moa_params, best_emoa_params):
        print(f"   - {name:<12}: MOA = {val_m:.6e}  |  EMOA = {val_e:.6e}")
    print(f"\nTổng thời gian chạy thực nghiệm: {elapsed:.2f} giây.")

    # 4. Vẽ biểu đồ 1: Đường cong hội tụ trung bình (Convergence Curve)
    mean_curve_moa = np.mean(moa_curves, axis=0)
    mean_curve_emoa = np.mean(emoa_curves, axis=0)

    plt.figure(figsize=(8, 5))
    plt.semilogy(mean_curve_moa, label="MOA (Gốc)", linestyle="--", linewidth=2, color="#d9534f")
    plt.semilogy(mean_curve_emoa, label="EMOA (Cải tiến - EOBL + g tuyến tính)", linewidth=2, color="#0275d8")
    plt.title("Đồ thị hội tụ trung bình trên mô hình R.T.C France (SDM)", fontsize=12, fontweight="bold")
    plt.xlabel("Số vòng lặp (Iteration)")
    plt.ylabel("Giá trị hàm mục tiêu RMSE (thang log)")
    plt.grid(True, which="both", linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bieu_do_hoi_tu.png", dpi=300)

    # 5. Vẽ biểu đồ 2: Đối chiếu đặc tuyến I-V và P-V thực đo vs mô phỏng từ EMOA
    v_smooth = np.linspace(min(V_MEASURED), max(V_MEASURED), 200)
    i_sim_smooth = simulate_current_exact(v_smooth, best_emoa_params)
    p_measured = V_MEASURED * I_MEASURED
    p_sim_smooth = v_smooth * i_sim_smooth

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Đặc tuyến I-V
    ax1.scatter(V_MEASURED, I_MEASURED, color="red", label="Dữ liệu đo thực tế", zorder=5)
    ax1.plot(v_smooth, i_sim_smooth, color="blue", linewidth=2, label="Mô phỏng từ tham số EMOA")
    ax1.set_title("Đặc tuyến Dòng điện - Điện áp (I-V)", fontweight="bold")
    ax1.set_xlabel("Điện áp V (V)")
    ax1.set_ylabel("Dòng điện I (A)")
    ax1.grid(True, linestyle=":", alpha=0.7)
    ax1.legend()

    # Đặc tuyến P-V
    ax2.scatter(V_MEASURED, p_measured, color="red", label="Dữ liệu đo thực tế", zorder=5)
    ax2.plot(v_smooth, p_sim_smooth, color="green", linewidth=2, label="Mô phỏng từ tham số EMOA")
    ax2.set_title("Đặc tuyến Công suất - Điện áp (P-V)", fontweight="bold")
    ax2.set_xlabel("Điện áp V (V)")
    ax2.set_ylabel("Công suất P (W)")
    ax2.grid(True, linestyle=":", alpha=0.7)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("dac_tuyen_IV_PV.png", dpi=300)
    print("\nĐã lưu 2 hình ảnh chất lượng cao vào thư mục dự án: 'bieu_do_hoi_tu.png' và 'dac_tuyen_IV_PV.png'.")
    plt.show()


if __name__ == "__main__":
    main()