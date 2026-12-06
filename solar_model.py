import numpy as np
from scipy.special import lambertw

# Hằng số vật lý chuẩn
Q = 1.60217646e-19   # Điện tích electron (C)
K = 1.3806503e-23    # Hằng số Boltzmann (J/K)
T_KELVIN = 273.15 + 33.0  # Nhiệt độ thí nghiệm R.T.C France: 33°C (306.15 K)
VT = (K * T_KELVIN) / Q   # Điện áp nhiệt (V)

# Bộ dữ liệu đặc tuyến I-V thực nghiệm chuẩn của pin mặt trời R.T.C France (26 điểm đo)
V_MEASURED = np.array([
    -0.2057, -0.1291, -0.0588,  0.0057,  0.0646,  0.1185,  0.1678,  0.2132,
     0.2545,  0.2924,  0.3269,  0.3585,  0.3873,  0.4137,  0.4373,  0.4590,
     0.4784,  0.4960,  0.5119,  0.5265,  0.5398,  0.5521,  0.5633,  0.5736,
     0.5833,  0.5900
])

I_MEASURED = np.array([
    0.7640, 0.7620, 0.7605, 0.7605, 0.7600, 0.7590, 0.7570, 0.7570,
    0.7555, 0.7540, 0.7505, 0.7465, 0.7385, 0.7280, 0.7065, 0.6755,
    0.6320, 0.5730, 0.4990, 0.4130, 0.3165, 0.2120, 0.1035, -0.0100,
   -0.1230, -0.2100
])

# Giới hạn tìm kiếm của 5 tham số SDM: [I_ph (A), I_sd (A), R_s (Ohm), R_sh (Ohm), n]
LB = np.array([0.0, 0.0,   0.0,   0.0, 1.0])
UB = np.array([1.0, 1e-6,  0.5, 100.0, 2.0])
PARAM_NAMES = ["I_ph (A)", "I_sd (A)", "R_s (Ohm)", "R_sh (Ohm)", "n"]


def objective_rmse(x: np.ndarray) -> float:
    """
    Hàm mục tiêu tính sai số toàn phương trung bình (RMSE) theo chuẩn bài báo PV.
    Vector nghiệm x = [I_ph, I_sd, R_s, R_sh, n]
    """
    i_ph, i_sd, r_s, r_sh, n = x
    v_term = (V_MEASURED + I_MEASURED * r_s) / (n * VT)
    # Giới hạn số mũ để tránh tràn số (overflow) khi thuật toán thử nghiệm biên
    v_term = np.clip(v_term, -50, 50)
    
    error = i_ph - i_sd * (np.exp(v_term) - 1.0) - (V_MEASURED + I_MEASURED * r_s) / r_sh - I_MEASURED
    rmse = np.sqrt(np.mean(error ** 2))
    return float(rmse)


def simulate_current_exact(v_array: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Giải phương trình dòng điện ẩn bằng hàm Lambert W để vẽ đường cong I-V mô phỏng chính xác.
    """
    i_ph, i_sd, r_s, r_sh, n = x
    a = n * VT
    term1 = (r_sh * (i_ph + i_sd) - v_array) / (r_sh + r_s)
    w_arg = (r_s * r_sh * i_sd / (a * (r_sh + r_s))) * np.exp(
        (r_sh * (r_s * (i_ph + i_sd) + v_array)) / (a * (r_sh + r_s))
    )
    i_sim = term1 - (a / r_s) * np.real(lambertw(w_arg))
    return i_sim