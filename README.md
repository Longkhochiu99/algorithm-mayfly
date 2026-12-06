#  Trích xuất Tham số Mô hình Pin Mặt trời bằng Thuật toán EMOA

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243.svg)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10%2B-8CAAE6.svg)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c.svg)](https://matplotlib.org/)

Dự án mô phỏng và thực nghiệm thuật toán **Enhanced Mayfly Optimization Algorithm (EMOA)** — kết hợp cơ chế **Học đối lập ưu tú (Elite Opposition-Based Learning - EOBL)** và **Hệ số hấp dẫn giảm tuyến tính** — nhằm giải quyết bài toán nhận dạng 5 tham số phi tuyến của mô hình pin mặt trời một diode (**Single Diode Model - SDM**).

---

##  Mục lục
- [1. Tổng quan nghiên cứu](#-1-tổng-quan-nghiên-cứu)
- [2. Cấu trúc thư mục dự án](#-2-cấu-trúc-thư-mục-dự-án)
- [3. Yêu cầu hệ thống & Cài đặt](#-3-yêu-cầu-hệ-thống--cài-đặt)
- [4. Hướng dẫn chạy thực nghiệm](#-4-hướng-dẫn-chạy-thực-nghiệm)
- [5. Kết quả đầu ra & Đánh giá](#-5-kết-quả-đầu-ra--đánh-giá)
- [6. Tài liệu tham khảo](#-6-tài-liệu-tham-khảo)

---

##  1. Tổng quan nghiên cứu

Việc xác định chính xác các tham số nội tại của tế bào quang điện từ dữ liệu đo thực tế dòng điện - điện áp ($I\text{-}V$) là bài toán tối ưu hóa đa cực trị, có tính phi tuyến cao. Dự án này triển khai đối chứng giữa thuật toán **Mayfly cơ bản (MOA)** và phiên bản cải tiến **EMOA** trên bộ dữ liệu chuẩn thương mại **R.T.C France** (gồm 26 cặp điểm đo thực nghiệm ở điều kiện $33^\circ\text{C}$, $1000\text{ W/m}^2$).

### Các cải tiến chính trong EMOA:
1. **Hệ số hấp dẫn giảm tuyến tính ($g$):** Điều chỉnh cân bằng động giữa giai đoạn thăm dò toàn cục (đầu quá trình lặp) và khai thác tinh chỉnh cục bộ (cuối quá trình lặp):
   $$g(t) = g_{\max} - \frac{g_{\max} - g_{\min}}{T_{\max}} \cdot t$$
2. **Học đối lập ưu tú (EOBL):** Trích xuất biên động $[da, db]$ từ nhóm cá thể tốt nhất để sinh nghiệm đối lập $\tilde{X} = k(da + db) - X$, giúp mở rộng không gian khảo sát và hạn chế hội tụ sớm.
3. **Hàm mục tiêu (RMSE):** Đánh giá độ sai lệch giữa dòng điện mô phỏng và dòng điện đo thực tế:
   $$\text{RMSE}(X) = \sqrt{\frac{1}{N} \sum_{i=1}^{N} f_i(V_i, I_i, X)^2}$$
   Trong đó vector nghiệm $X = [I_{ph}, I_{sd}, R_s, R_{sh}, n]$ đại diện cho 5 tham số vật lý của mô hình SDM.

---

##  2. Cấu trúc thư mục dự án

```text
EMOA_Solar_Project/
├── solar_model.py        # Dữ liệu đo I-V thực tế (R.T.C France), hàm tính RMSE & giải hàm Lambert W
├── moa_base.py           # Cài đặt thuật toán Mayfly cơ bản (MOA) làm chuẩn đối chứng
├── emoa.py               # Cài đặt thuật toán EMOA cải tiến (tích hợp EOBL & hệ số g tuyến tính)
├── main_experiment.py    # Kịch bản thực nghiệm đa lần chạy, kiểm định Wilcoxon & xuất biểu đồ
└── README.md             # Tài liệu hướng dẫn sử dụng dự án
```

---

##  3. Yêu cầu hệ thống & Cài đặt

### Yêu cầu môi trường
* **Ngôn ngữ:** Python 3.8 trở lên.
* **Thư viện phụ thuộc:** `numpy`, `scipy`, `matplotlib`.

### Các bước cài đặt
1. Mở **Terminal** (hoặc Command Prompt / PowerShell) và di chuyển vào thư mục chứa mã nguồn:
   ```bash
   cd EMOA_Solar_Project
   ```
2. Cài đặt toàn bộ các thư viện toán học và trực quan hóa cần thiết:
   ```bash
   pip install numpy scipy matplotlib
   ```

---

##  4. Hướng dẫn chạy thực nghiệm

Khởi chạy kịch bản thực nghiệm chính bằng lệnh:

```bash
python main_experiment.py
```

### Tùy chỉnh tham số thực nghiệm
Bạn có thể mở file `main_experiment.py` và điều chỉnh các hằng số cấu hình ở đầu hàm `main()` tùy theo mục đích thử nghiệm:
* `N_RUNS = 15`: Số lần chạy độc lập (khuyến nghị tăng lên `30` khi lấy số liệu chính thức cho báo cáo khoa học).
* `POP_SIZE = 40`: Tổng kích thước quần thể phù du (chia đều 20 đực, 20 cái).
* `MAX_ITER = 500`: Số vòng lặp tối đa cho mỗi lần chạy.

---

##  5. Kết quả đầu ra & Đánh giá

Sau khi chạy xong (khoảng 10–20 giây), chương trình sẽ tự động cung cấp đầy đủ số liệu và hình ảnh phục vụ báo cáo:

1. **Thống kê định lượng trên màn hình Console:**
   * Bảng so sánh sai số **RMSE** qua các lần chạy theo 4 chỉ số: `Min` (Tốt nhất), `Mean` (Trung bình), `Max` (Tệ nhất) và `Std` (Độ lệch chuẩn).
   * Kết quả kiểm định phi tham số **Wilcoxon signed-rank** ở mức ý nghĩa $\alpha = 0.05$ ($p\text{-value}$) để khẳng định ý nghĩa thống kê.
   * Giá trị tối ưu của 5 tham số pin mặt trời ($I_{ph}, I_{sd}, R_s, R_{sh}, n$).

2. **Biểu đồ trực quan độ phân giải cao (300 DPI) lưu tự động trong thư mục:**
   * `bieu_do_hoi_tu.png`: Đồ thị đường cong hội tụ trung bình (thang logarit) đối chiếu tốc độ giảm sai số giữa MOA và EMOA.
   * `dac_tuyen_IV_PV.png`: Đồ thị đối chiếu đường đặc tuyến Dòng điện - Điện áp ($I\text{-}V$) và Công suất - Điện áp ($P\text{-}V$) giữa dữ liệu đo thực tế và mô hình tái tạo từ EMOA.

---

##  6. Tài liệu tham khảo

1. **Guan, B., Jiang, C., Su, S., & Wu, F. (2026).** *Elite opposition-based mayflies optimization algorithm for parameters extraction of solar cells*. Engineering Science and Technology, an International Journal, 76, 102325. https://doi.org/10.1016/j.jestch.2026.102325
2. **Zervoudakis, K., & Tsafarakis, S. (2020).** *A mayfly optimization algorithm*. Computers & Industrial Engineering, 145, 106559. https://doi.org/10.1016/j.cie.2020.106559