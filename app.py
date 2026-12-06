import time
import numpy as np
from flask import Flask, render_template, request, jsonify
from scipy.stats import wilcoxon

# Import trực tiếp từ 3 file thuật toán Python đã viết
from solar_model import (
    V_MEASURED, I_MEASURED, LB, UB, PARAM_NAMES,
    objective_rmse, simulate_current_exact
)
from moa_base import run_moa
from emoa import run_emoa

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run-experiment", methods=["POST"])
def api_run_experiment():
    data = request.get_json()
    n_runs = int(data.get("n_runs", 5))
    pop_size = int(data.get("pop_size", 40))
    max_iter = int(data.get("max_iter", 300))

    moa_rmses, emoa_rmses = [], []
    moa_curves, emoa_curves = [], []
    best_moa_params, best_emoa_params = None, None
    best_moa_rmse, best_emoa_rmse = float("inf"), float("inf")
    total_nfe_moa, total_nfe_emoa = 0, 0

    t_start = time.time()

    for run in range(n_runs):
        seed = 100 + run
        # Gọi hàm run_moa trong moa_base.py
        p_moa, f_moa, c_moa, nfe_moa = run_moa(
            objective_rmse, LB, UB, pop_size=pop_size, max_iter=max_iter, seed=seed
        )
        # Gọi hàm run_emoa trong emoa.py
        p_emoa, f_emoa, c_emoa, nfe_emoa = run_emoa(
            objective_rmse, LB, UB, pop_size=pop_size, max_iter=max_iter, seed=seed
        )

        moa_rmses.append(float(f_moa))
        emoa_rmses.append(float(f_emoa))
        moa_curves.append(c_moa.tolist())
        emoa_curves.append(c_emoa.tolist())
        total_nfe_moa += int(nfe_moa)
        total_nfe_emoa += int(nfe_emoa)

        if f_moa < best_moa_rmse:
            best_moa_rmse = float(f_moa)
            best_moa_params = p_moa.tolist()
        if f_emoa < best_emoa_rmse:
            best_emoa_rmse = float(f_emoa)
            best_emoa_params = p_emoa.tolist()

    elapsed = round(time.time() - t_start, 2)

    # Tính kiểm định Wilcoxon signed-rank từ scipy
    if n_runs >= 5:
        try:
            _, p_val = wilcoxon(emoa_rmses, moa_rmses)
            p_value = float(p_val)
        except Exception:
            p_value = 1.0
    else:
        p_value = None  # Wilcoxon cần tối thiểu 5 cặp mẫu để có ý nghĩa

    # Tính đường đặc tuyến I-V và P-V bằng hàm simulate_current_exact trong solar_model.py
    v_smooth = np.linspace(float(np.min(V_MEASURED)), float(np.max(V_MEASURED)), 100)
    i_sim_emoa = simulate_current_exact(v_smooth, np.array(best_emoa_params))
    p_measured = (V_MEASURED * I_MEASURED).tolist()
    p_sim_emoa = (v_smooth * i_sim_emoa).tolist()

    return jsonify({
        "elapsed": elapsed,
        "n_runs": n_runs,
        "pop_size": pop_size,
        "max_iter": max_iter,
        "stats": {
            "moa": {
                "min": float(np.min(moa_rmses)),
                "mean": float(np.mean(moa_rmses)),
                "max": float(np.max(moa_rmses)),
                "std": float(np.std(moa_rmses)),
                "avg_nfe": round(total_nfe_moa / n_runs)
            },
            "emoa": {
                "min": float(np.min(emoa_rmses)),
                "mean": float(np.mean(emoa_rmses)),
                "max": float(np.max(emoa_rmses)),
                "std": float(np.std(emoa_rmses)),
                "avg_nfe": round(total_nfe_emoa / n_runs)
            }
        },
        "wilcoxon_p": p_value,
        "param_names": PARAM_NAMES,
        "best_params": {
            "moa": best_moa_params,
            "emoa": best_emoa_params
        },
        "curves": {
            "iterations": list(range(1, max_iter + 1)),
            "moa_mean": np.mean(moa_curves, axis=0).tolist(),
            "emoa_mean": np.mean(emoa_curves, axis=0).tolist()
        },
        "iv_pv": {
            "v_measured": V_MEASURED.tolist(),
            "i_measured": I_MEASURED.tolist(),
            "p_measured": p_measured,
            "v_smooth": v_smooth.tolist(),
            "i_sim": i_sim_emoa.tolist(),
            "p_sim": p_sim_emoa
        }
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)