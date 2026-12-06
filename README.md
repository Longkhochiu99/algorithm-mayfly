# Trích xuất Tham số Mô hình Pin Mặt trời bằng Thuật toán EMOA

Dự án mô phỏng và đánh giá thực nghiệm thuật toán tối ưu hóa **Enhanced Mayfly Optimization Algorithm (EMOA)** cho bài toán nhận dạng tham số của mô hình pin mặt trời một diode (**Single Diode Model - SDM**). Hệ thống chạy đối chứng trực tiếp giữa thuật toán Mayfly cơ bản (**MOA**) và phiên bản cải tiến (**EMOA**) trên bộ dữ liệu thực nghiệm chuẩn thương mại **R.T.C France** thông qua nền tảng **Python Flask** và giao diện web trực quan.

---

## 1. Cơ sở Bài toán và Thuật toán

### 1.1. Mô hình toán học Pin mặt trời (SDM)
Đặc tuyến dòng điện - điện áp ($I\text{-}V$) của tế bào quang điện được biểu diễn qua phương trình phi tuyến gồm 5 tham số cần xác định $X = [I_{ph}, I_{sd}, R_s, R_{sh}, n]$:

$$I = I_{ph} - I_{sd} \left[ \exp\left(\frac{V + I \cdot R_s}{n \cdot V_T}\right) - 1 \right] - \frac{V + I \cdot R_s}{R_{sh}}$$

Trong đó:
* $I_{ph}$: Dòng quang điện (A).
* $I_{sd}$: Dòng bão hòa ngược của diode (A).
* $R_s, R_{sh}$: Điện trở nối tiếp và điện trở song song ($\Omega$).
* $n$: Hệ số lý tưởng của diode.
* $V_T = \frac{k \cdot T}{q}$: Điện áp nhiệt (V), tính tại nhiệt độ thực nghiệm $T = 33^\circ\text{C}$ ($306.15\text{ K}$).

Chất lượng của mỗi vector nghiệm $X$ được đánh giá bằng hàm sai số toàn phương trung bình (**RMSE**) trên $N = 26$ cặp điểm đo thực nghiệm $(V_i, I_i)$:

$$\text{RMSE}(X) = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left( I_{ph} - I_{sd} \left[ \exp\left(\frac{V_i + I_i \cdot R_s}{n \cdot V_T}\right) - 1 \right] - \frac{V_i + I_i \cdot R_s}{R_{sh}} - I_i \right)^2}$$

### 1.2. Nguyên lý và Hai cải tiến của EMOA
Thuật toán **MOA** mô phỏng hành vi bay, thu hút và giao phối của quần thể phù du (chia đều thành nhóm đực và nhóm cái). Để khắc phục hiện tượng hội tụ sớm và dao động quanh cực trị của MOA gốc, thuật toán **EMOA** tích hợp hai cơ chế cải tiến:

1. **Hệ số hấp dẫn giảm tuyến tính ($g$):**
   Thay vì giữ cố định hệ số quán tính/hấp dẫn ($g = 0.8$), EMOA điều chỉnh giảm tuyến tính theo tiến trình vòng lặp $t$:
   $$g(t) = g_{\max} - \frac{g_{\max} - g_{\min}}{T_{\max}} \cdot t$$
   *Giai đoạn đầu* ($g$ lớn, mặc định $0.85$): Tăng cường khả năng thăm dò toàn cục trên toàn không gian tìm kiếm.
   *Giai đoạn sau* ($g$ giảm về $0.20$): Giảm biên độ vận tốc để tinh chỉnh cục bộ quanh vùng nghiệm tối ưu.

2. **Học đối lập ưu tú (Elite Opposition-Based Learning - EOBL):**
   Tại bước khởi tạo và sau mỗi vòng lặp, thuật toán trích xuất nhóm cá thể tốt nhất (nhóm ưu tú) để xác định biên động $[da_j, db_j]$ trên từng chiều tham số $j$, sau đó sinh nghiệm đối lập:
   $$\tilde{X}_{i,j} = k \cdot (da_j + db_j) - X_{i,j} \quad (k \in [0, 1])$$
   Nếu nghiệm đối lập $\tilde{X}_i$ cho giá trị RMSE nhỏ hơn nghiệm hiện tại $X_i$, hệ thống thực hiện thay thế tham lam. Cơ chế này giúp mở rộng không gian khảo sát và tăng tốc độ hội tụ.

---

## 2. Cấu trúc Dự án

```text
EMOA_Solar_Project/
├── solar_model.py        # Dữ liệu đo I-V (R.T.C France), hàm tính RMSE và giải dòng điện bằng hàm Lambert W
├── moa_base.py           # Cài đặt thuật toán Mayfly cơ bản (MOA) làm chuẩn đối chứng
├── emoa.py               # Cài đặt thuật toán EMOA cải tiến (EOBL + hệ số g giảm tuyến tính)
├── app.py                # Máy chủ Backend Python Flask cung cấp API chạy thực nghiệm
├── main_experiment.py    # Kịch bản chạy độc lập qua Terminal và xuất biểu đồ độ phân giải cao (PNG)
├── templates/
│   └── index.html        # Giao diện Web hiển thị kết quả thống kê và biểu đồ trực quan
└── README.md             # Tài liệu hướng dẫn dự án
```

---

## 3. Yêu cầu Môi trường và Cài đặt

* **Phiên bản Python:** Python 3.8 trở lên.
* **Thư viện sử dụng:** `flask`, `numpy`, `scipy`, `matplotlib`.

Mở Terminal (hoặc Command Prompt / PowerShell) tại thư mục gốc `EMOA_Solar_Project` và cài đặt các thư viện cần thiết:

```bash
pip install flask numpy scipy matplotlib
```

---

## 4. Hướng dẫn Chạy Chương trình

### Phương án 1: Chạy qua Giao diện Web (Python Flask)
1. Khởi động máy chủ Flask:
   ```bash
   python app.py
   ```
2. Mở trình duyệt web và truy cập địa chỉ:
   ```text
   http://127.0.0.1:5000
   ```
3. Thiết lập các tham số đầu vào trên giao diện:
   * **Số lần chạy độc lập (`N_RUNS`):** Số lần lặp lại thí nghiệm với các hạt giống ngẫu nhiên (`seed`) khác nhau để đánh giá độ ổn định (khuyến nghị `5` lần khi chạy thử và `15`–`30` lần khi lấy số liệu báo cáo).
   * **Kích thước quần thể (`POP_SIZE`):** Tổng số cá thể phù du (mặc định `40`).
   * **Số vòng lặp (`MAX_ITER`):** Số thế hệ tiến hóa tối đa (mặc định `300`–`500`).
4. Nhấn nút **Chạy Thuật Toán Python** để hệ thống thực thi và trả về bảng thống kê RMSE, bộ 5 tham số tối ưu, kết quả kiểm định Wilcoxon signed-rank ($\alpha = 0.05$) cùng các biểu đồ hội tụ và đặc tuyến $I\text{-}V$.

### Phương án 2: Chạy qua Terminal (Xuất ảnh biểu đồ báo cáo)
Để chạy thực nghiệm trực tiếp trên dòng lệnh và tự động lưu 2 file ảnh biểu đồ (`bieu_do_hoi_tu.png`, `dac_tuyen_IV_PV.png`) độ phân giải 300 DPI vào thư mục dự án:

```bash
python main_experiment.py
```

---

## 5. Tài liệu Tham khảo

1. Guan, B., Jiang, C., Su, S., & Wu, F. (2026). *Elite opposition-based mayflies optimization algorithm for parameters extraction of solar cells*. Engineering Science and Technology, an International Journal, 76, 102325. https://doi.org/10.1016/j.jestch.2026.102325
2. Zervoudakis, K., & Tsafarakis, S. (2020). *A mayfly optimization algorithm*. Computers & Industrial Engineering, 145, 106559. https://doi.org/10.1016/j.cie.2020.106559