import numpy as np


def run_moa(obj_func, lb, ub, pop_size=40, max_iter=500, seed=None):
    """
    Thuật toán tối ưu hóa Mayfly cơ bản (MOA - Zervoudakis & Tsafarakis, 2020).
    pop_size: Tổng số cá thể (chia đều 50% đực, 50% cái).
    """
    if seed is not None:
        np.random.seed(seed)

    dim = len(lb)
    n_m = pop_size // 2  # Số lượng phù du đực
    n_f = pop_size // 2  # Số lượng phù du cái
    nc = n_m             # Số cặp giao phối tạo con cái

    # Các tham số cố định của MOA gốc
    g = 0.8              # Hệ số hấp dẫn (quán tính) cố định
    a1 = 1.0
    a2 = 1.5
    a3 = 1.5
    beta = 2.0
    d = 0.1              # Hệ số điệu nhảy giao phối (nuptial dance)
    fl = 0.1             # Hệ số bay ngẫu nhiên của phù du cái
    d_damp = 0.99
    fl_damp = 0.99
    v_max = 0.1 * (ub - lb)

    # Khởi tạo quần thể đực và cái
    males = np.random.uniform(lb, ub, (n_m, dim))
    females = np.random.uniform(lb, ub, (n_f, dim))
    v_males = np.zeros((n_m, dim))
    v_females = np.zeros((n_f, dim))

    male_fit = np.array([obj_func(ind) for ind in males])
    female_fit = np.array([obj_func(ind) for ind in females])
    nfe = n_m + n_f  # Đếm số lần đánh giá hàm mục tiêu (NFE)

    # Nghiệm tốt nhất cá nhân (pbest) và toàn cục (gbest)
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

            # Cập nhật pbest & gbest
            if male_fit[i] < pbest_fit[i]:
                pbest[i] = males[i].copy()
                pbest_fit[i] = male_fit[i]
            if male_fit[i] < gbest_fit:
                gbest = males[i].copy()
                gbest_fit = male_fit[i]

        # Sắp xếp quần thể đực và cái theo độ tốt
        m_order = np.argsort(male_fit)
        males, male_fit, v_males = males[m_order], male_fit[m_order], v_males[m_order]
        pbest, pbest_fit = pbest[m_order], pbest_fit[m_order]

        f_order = np.argsort(female_fit)
        females, female_fit, v_females = females[f_order], female_fit[f_order], v_females[f_order]

        # 3. Giao phối (Mating) tạo thế hệ con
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

        # Chia ngẫu nhiên con cái vào nhóm đực/cái và chọn lọc giữ lại cá thể tốt nhất
        all_males = np.vstack((males, offspring[0::2]))
        all_m_fit = np.concatenate((male_fit, offspring_fit[0::2]))
        keep_m = np.argsort(all_m_fit)[:n_m]
        males, male_fit = all_males[keep_m], all_m_fit[keep_m]

        all_females = np.vstack((females, offspring[1::2]))
        all_f_fit = np.concatenate((female_fit, offspring_fit[1::2]))
        keep_f = np.argsort(all_f_fit)[:n_f]
        females, female_fit = all_females[keep_f], all_f_fit[keep_f]

        # Cập nhật lại gbest nếu cần
        if male_fit[0] < gbest_fit:
            gbest = males[0].copy()
            gbest_fit = male_fit[0]
        if female_fit[0] < gbest_fit:
            gbest = females[0].copy()
            gbest_fit = female_fit[0]

        # Giảm biên độ nhảy ngẫu nhiên
        d *= d_damp
        fl *= fl_damp
        convergence_curve[it] = gbest_fit

    return gbest, gbest_fit, convergence_curve, nfe