import numpy as np


def apply_eobl(pop, pop_fit, obj_func, lb, ub, elite_ratio=0.2):
    """
    Cơ chế Học đối lập ưu tú (Elite Opposition-Based Learning - EOBL):
    Tạo nghiệm đối lập dựa trên biên động [da, db] của nhóm cá thể ưu tú nhất.
    """
    n_pop, dim = pop.shape
    n_elite = max(2, int(n_pop * elite_ratio))

    sorted_idx = np.argsort(pop_fit)
    elite_pop = pop[sorted_idx[:n_elite]]

    # Biên động của nhóm ưu tú trên từng chiều tham số
    da = np.min(elite_pop, axis=0)
    db = np.max(elite_pop, axis=0)

    nfe_added = 0
    new_pop = pop.copy()
    new_fit = pop_fit.copy()

    # Áp dụng EOBL cho nhóm cá thể ưu tú
    for idx in sorted_idx[:n_elite]:
        k = np.random.uniform(0, 1, dim)
        opp_ind = k * (da + db) - pop[idx]

        # Nếu vượt biên tìm kiếm thì sinh lại ngẫu nhiên trong miền động [da, db]
        out_bounds = (opp_ind < lb) | (opp_ind > ub)
        if np.any(out_bounds):
            opp_ind[out_bounds] = np.random.uniform(da[out_bounds], db[out_bounds])

        opp_ind = np.clip(opp_ind, lb, ub)
        opp_fit = obj_func(opp_ind)
        nfe_added += 1

        # Chọn lọc tham lam: giữ lại nghiệm tốt hơn
        if opp_fit < new_fit[idx]:
            new_pop[idx] = opp_ind
            new_fit[idx] = opp_fit

    return new_pop, new_fit, nfe_added


def run_emoa(obj_func, lb, ub, pop_size=40, max_iter=500, seed=None):
    """
    Thuật toán Enhanced Mayfly Optimization Algorithm (EMOA):
    - Cải tiến 1: Hệ số hấp dẫn giảm tuyến tính g(t) từ g_max về g_min.
    - Cải tiến 2: Học đối lập ưu tú (EOBL) mở rộng vùng tìm kiếm quanh nghiệm tốt.
    """
    if seed is not None:
        np.random.seed(seed)

    dim = len(lb)
    n_m = pop_size // 2
    n_f = pop_size // 2
    nc = n_m

    # Tham số cải tiến của EMOA
    g_max = 0.85         # Hệ số hấp dẫn đầu quá trình (ưu tiên thăm dò toàn cục)
    g_min = 0.20         # Hệ số hấp dẫn cuối quá trình (ưu tiên khai thác cục bộ)
    a1 = 1.0
    a2 = 1.5
    a3 = 1.5
    beta = 2.0
    d = 0.1
    fl = 0.1
    d_damp = 0.985
    fl_damp = 0.985
    v_max = 0.1 * (ub - lb)

    # Khởi tạo quần thể
    males = np.random.uniform(lb, ub, (n_m, dim))
    females = np.random.uniform(lb, ub, (n_f, dim))
    v_males = np.zeros((n_m, dim))
    v_females = np.zeros((n_f, dim))

    male_fit = np.array([obj_func(ind) for ind in males])
    female_fit = np.array([obj_func(ind) for ind in females])
    nfe = n_m + n_f

    # Áp dụng EOBL ngay ở bước khởi tạo để tăng chất lượng quần thể ban đầu
    combined_pop = np.vstack((males, females))
    combined_fit = np.concatenate((male_fit, female_fit))
    combined_pop, combined_fit, nfe_eobl = apply_eobl(combined_pop, combined_fit, obj_func, lb, ub)
    nfe += nfe_eobl
    males, females = combined_pop[:n_m], combined_pop[n_m:]
    male_fit, female_fit = combined_fit[:n_m], combined_fit[n_m:]

    pbest = males.copy()
    pbest_fit = male_fit.copy()

    best_idx = np.argmin(male_fit)
    gbest = males[best_idx].copy()
    gbest_fit = male_fit[best_idx]

    if np.min(female_fit) < gbest_fit:
        f_idx = np.argmin(female_fit)
        gbest = females[f_idx].copy()
        gbest_fit = female_fit[f_idx]

    convergence_curve = np.zeros(max_iter)

    for it in range(max_iter):
        # CẢI TIẾN 1: Tính hệ số hấp dẫn giảm tuyến tính theo vòng lặp
        g = g_max - ((g_max - g_min) / max_iter) * it

        # 1. Cập nhật phù du cái
        for i in range(n_f):
            if male_fit[i] < female_fit[i]:
                r_mf = np.linalg.norm(males[i] - females[i])
                v_females[i] = (
                    g * v_females[i]
                    + a3 * np.exp(-beta * r_mf ** 2) * (males[i] - females[i])
                )
            else:
                v_females[i] = g * v_females[i] + fl * np.random.uniform(-1, 1, dim)

            v_females[i] = np.clip(v_females[i], -v_max, v_max)
            females[i] = np.clip(females[i] + v_females[i], lb, ub)
            female_fit[i] = obj_func(females[i])
            nfe += 1

        # 2. Cập nhật phù du đực
        for i in range(n_m):
            if male_fit[i] > gbest_fit:
                r_p = np.linalg.norm(pbest[i] - males[i])
                r_g = np.linalg.norm(gbest - males[i])
                v_males[i] = (
                    g * v_males[i]
                    + a1 * np.exp(-beta * r_p ** 2) * (pbest[i] - males[i])
                    + a2 * np.exp(-beta * r_g ** 2) * (gbest - males[i])
                )
            else:
                v_males[i] = g * v_males[i] + d * np.random.uniform(-1, 1, dim)

            v_males[i] = np.clip(v_males[i], -v_max, v_max)
            males[i] = np.clip(males[i] + v_males[i], lb, ub)
            male_fit[i] = obj_func(males[i])
            nfe += 1

            if male_fit[i] < pbest_fit[i]:
                pbest[i] = males[i].copy()
                pbest_fit[i] = male_fit[i]
            if male_fit[i] < gbest_fit:
                gbest = males[i].copy()
                gbest_fit = male_fit[i]

        # Sắp xếp quần thể
        m_order = np.argsort(male_fit)
        males, male_fit, v_males = males[m_order], male_fit[m_order], v_males[m_order]
        pbest, pbest_fit = pbest[m_order], pbest_fit[m_order]

        f_order = np.argsort(female_fit)
        females, female_fit, v_females = females[f_order], female_fit[f_order], v_females[f_order]

        # 3. Giao phối
        offspring = []
        offspring_fit = []
        for k in range(nc):
            L = np.random.uniform(0, 1, dim)
            off1 = np.clip(L * males[k] + (1 - L) * females[k], lb, ub)
            off2 = np.clip(L * females[k] + (1 - L) * males[k], lb, ub)
            offspring.extend([off1, off2])
            offspring_fit.extend([obj_func(off1), obj_func(off2)])
            nfe += 2

        offspring = np.array(offspring)
        offspring_fit = np.array(offspring_fit)

        all_males = np.vstack((males, offspring[0::2]))
        all_m_fit = np.concatenate((male_fit, offspring_fit[0::2]))
        keep_m = np.argsort(all_m_fit)[:n_m]
        males, male_fit = all_males[keep_m], all_m_fit[keep_m]

        all_females = np.vstack((females, offspring[1::2]))
        all_f_fit = np.concatenate((female_fit, offspring_fit[1::2]))
        keep_f = np.argsort(all_f_fit)[:n_f]
        females, female_fit = all_females[keep_f], all_f_fit[keep_f]

        # CẢI TIẾN 2: Học đối lập ưu tú (EOBL) tinh chỉnh nhóm nghiệm tốt nhất mỗi vòng lặp
        combined_pop = np.vstack((males, females))
        combined_fit = np.concatenate((male_fit, female_fit))
        combined_pop, combined_fit, nfe_eobl = apply_eobl(
            combined_pop, combined_fit, obj_func, lb, ub, elite_ratio=0.15
        )
        nfe += nfe_eobl
        males, females = combined_pop[:n_m], combined_pop[n_m:]
        male_fit, female_fit = combined_fit[:n_m], combined_fit[n_m:]

        # Cập nhật gbest toàn cục
        best_c_idx = np.argmin(combined_fit)
        if combined_fit[best_c_idx] < gbest_fit:
            gbest = combined_pop[best_c_idx].copy()
            gbest_fit = combined_fit[best_c_idx]

        d *= d_damp
        fl *= fl_damp
        convergence_curve[it] = gbest_fit

    return gbest, gbest_fit, convergence_curve, nfe