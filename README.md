EMOA_Solar_Project/
├── solar_model.py        # Dữ liệu đo I-V thực tế (R.T.C France) & hàm tính sai số RMSE
├── moa_base.py           # Thuật toán Mayfly gốc (MOA) để làm chuẩn so sánh
├── emoa.py               # Thuật toán EMOA cải tiến (EOBL + hệ số hấp dẫn giảm tuyến tính)
└── main_experiment.py    # Chạy thực nghiệm nhiều lần, thống kê, kiểm định Wilcoxon & vẽ biểu đồ