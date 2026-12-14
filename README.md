# Phát hiện tấn công mạng hiếm trên dữ liệu NetFlow ứng dụng Explainable AI

## 1. Giới thiệu

Dự án giải quyết bài toán phân loại đa lớp các loại tấn công mạng trên dữ liệu NetFlow, trong đó nhiều lớp tấn công chiếm tỷ lệ rất nhỏ so với lưu lượng bình thường.

Cách tiếp cận gồm ba phần:

- mô hình phân loại là LightGBM.
- xử lý mất cân bằng bằng cách kết hợp Random Under-Sampling (RUS) cho lớp `Benign` và Borderline-SMOTE cho các lớp tấn công hiếm.
- giải thích mô hình bằng SHAP để xem đặc trưng nào đóng góp nhiều nhất vào việc nhận diện từng nhóm tấn công.

Dự án có hai thí nghiệm:

| Thí nghiệm | Notebook | Dữ liệu | Nội dung |
|---|---|---|---|
| Thí nghiệm chính | `main_experiment.ipynb` | NF-UNSW-NB15-v2 | StratifiedKFold 5 fold, so sánh baseline và smote trên cả 5 fold, sau đó phân tích SHAP trên các mô hình smote |
| Thí nghiệm   kiểm chứng | `dataset_comparison.ipynb` | NF-UNSW-NB15-v1 | chỉ dùng fold 1 của StratifiedKFold 5 fold, so sánh baseline và smote trên phiên bản dữ liệu v1 |

## 2. Cấu trúc thư mục

```text
/content/
├── config.ipynb
├── main_experiment.ipynb
├── dataset_comparison.ipynb
│
├── data/
│   ├── raw/
│   │   ├── NF-UNSW-NB15-v1.csv
│   │   └── NF-UNSW-NB15-v2.csv
│   ├── processed/
│   │   ├── train/                       # train_fold_1.csv ... train_fold_5.csv
│   │   ├── test/                        # test_fold_1.csv ... test_fold_5.csv
│   │   ├── train_smote/                 # train_smote_fold_1.csv ... train_smote_fold_5.csv
│   │   └── dataset_comparison/
│   │       ├── train_fold_1.csv
│   │       ├── test_fold_1.csv
│   │       └── train_smote_fold_1.csv
│   └── scaler/
│       ├── minmax_scaler_fold_1.pkl     # ... đến minmax_scaler_fold_5.pkl
│       └── minmax_scaler_unsw_nb15_v1_fold_1.pkl
│
├── saved_models/
│   ├── baseline/                        # baseline_fold_1.pkl ... baseline_fold_5.pkl
│   ├── smote/                           # smote_fold_1.pkl ... smote_fold_5.pkl
│   ├── label_encoder.pkl
│   └── dataset_comparison/
│       ├── model_baseline_unsw_v1.pkl
│       ├── model_smote_unsw_v1.pkl
│       └── training_times_unsw_v1.pkl
│
└── outputs/
    ├── results/
    │   ├── baseline/
    │   │   ├── cv_metrics_results.csv
    │   │   └── confusion_matrix/        # confusion_matrix_fold_1.png ... fold_5.png
    │   ├── smote/
    │   │   ├── cv_metrics_results.csv
    │   │   └── confusion_matrix/
    │   └── dataset_comparison/
    │       └── unsw_nb15_v1/
    │           └── metrics_results.csv
    └── shap/
        └── smote/
            ├── sample_distribution.csv
            ├── benign/
            │   ├── csv/                 # shap_values.csv, feature_importance.csv
            │   └── images/              # summary.png, importance.png
            ├── less_rare/
            │   ├── csv/
            │   └── images/
            └── very_rare/
                ├── csv/
                └── images/
```

Các thư mục trong `processed/`, `scaler/`, `saved_models/` và `outputs/` được notebook tạo ra trong lúc chạy, chỉ thư mục `data/raw/` cần chuẩn bị trước.

## 3. Công nghệ sử dụng

| Thư viện | Vai trò |
|---|---|
| NumPy, Pandas | đọc và xử lý dữ liệu |
| Scikit-learn | chia fold, chuẩn hóa MinMax, mã hóa nhãn, tính metrics |
| imbalanced-learn | RandomUnderSampler và BorderlineSMOTE |
| LightGBM | mô hình phân loại đa lớp |
| SHAP | giải thích đóng góp của đặc trưng |
| Matplotlib, Seaborn | vẽ confusion matrix và biểu đồ SHAP |
| Joblib | lưu và tải mô hình, scaler, label encoder |

Môi trường chạy: Google Colab (khuyến nghị) hoặc Jupyter Notebook với Python 3.10 trở lên.

## 4. Chuẩn bị

Cài thư viện (Colab đã có sẵn phần lớn, riêng `imbalanced-learn`, `lightgbm` và `shap` nên cài thêm nếu thiếu):

```bash
pip install numpy pandas scikit-learn imbalanced-learn lightgbm shap matplotlib seaborn joblib
```

Đặt hai tệp dữ liệu vào `data/raw/`:

```text
data/raw/NF-UNSW-NB15-v1.csv
data/raw/NF-UNSW-NB15-v2.csv
```

Các notebook dùng đường dẫn tuyệt đối bắt đầu bằng `/content`, nên khi chạy trên Colab hãy đặt toàn bộ cấu trúc ở mục 2 trực tiếp dưới `/content`. Nếu chạy trên máy cá nhân, cần sửa lại các biến đường dẫn ở đầu mỗi cell.

Dữ liệu NetFlow có dung lượng lớn nên không đưa lên GitHub. Hãy tải bộ NF-UNSW-NB15 từ nguồn công bố của tác giả hoặc trên Google Drive rồi chuyển vào `data/raw/`.

## 5. Chạy thí nghiệm chính (NF-UNSW-NB15-v2)

Mở `main_experiment.ipynb` và chạy lần lượt các cell từ trên xuống dưới.

| Cell | Việc thực hiện | Kết quả |
|---|---|---|
| 1 | đọc dữ liệu v2, bỏ các cột `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`, `MIN_TTL`, `MAX_TTL`, `DNS_TTL_ANSWER`, `Label`; chia StratifiedKFold 5 fold (`random_state=42`) | `data/processed/train/`, `data/processed/test/` |
| 2 | với mỗi fold: chuẩn hóa MinMax trên tập train, RUS lớp `Benign` xuống 100000 mẫu, Borderline-SMOTE nâng các lớp còn dưới 5000 mẫu lên 5000 | `data/processed/train_smote/`, `data/scaler/` |
| 3 | huấn luyện LightGBM cho baseline và smote trên 5 fold, đánh giá trên tập test, vẽ confusion matrix | `saved_models/`, `outputs/results/` |
| 4 | cài thư viện `shap` | không có |
| 5 đến 8 | phân tích SHAP trên 5 mô hình smote | `outputs/shap/smote/` |

Một số chi tiết cần biết:

- baseline huấn luyện trên dữ liệu train gốc, không chuẩn hóa và không lấy mẫu lại. smote huấn luyện trên dữ liệu đã chuẩn hóa và cân bằng, và tập test của smote được chuẩn hóa bằng đúng scaler của fold tương ứng.
- tham số LightGBM dùng chung cho hai phương pháp: `objective=multiclass`, `learning_rate=0.1`, `n_estimators=150`, `random_state=42`.
- chỉ số đánh giá gồm accuracy, precision (macro), recall (macro), f1-score (macro) và thời gian huấn luyện, kèm dòng trung bình của 5 fold.
- cell 3 tạo `saved_models/label_encoder.pkl`, tệp này cần cho thí nghiệm so sánh.

Phân tích SHAP chia các lớp thành ba nhóm, mỗi nhóm lấy tối đa 500 mẫu trên mỗi fold từ tập test:

| Nhóm | Các lớp |
|---|---|
| `benign` | `Benign` |
| `less_rare` | `Exploits`, `Fuzzers`, `Generic`, `Reconnaissance`, `DoS` |
| `very_rare` | `Analysis`, `Backdoor`, `Shellcode`, `Worms` |

Với mỗi mẫu, giá trị SHAP được lấy theo lớp thực tế của mẫu đó. Mỗi nhóm xuất ra `shap_values.csv`, `feature_importance.csv` (có trung bình qua 5 fold, độ lệch chuẩn và tỷ lệ phần trăm đóng góp), biểu đồ `summary.png` và `importance.png` (top 15 đặc trưng).

## 6. Chạy thí nghiệm so sánh (NF-UNSW-NB15-v1)

Điều kiện: đã chạy cell 3 của `main_experiment.ipynb` để có `saved_models/label_encoder.pkl`.

Mở `dataset_comparison.ipynb` và chạy lần lượt 4 cell:

| Cell | Việc thực hiện | Kết quả |
|---|---|---|
| 1 | đọc dữ liệu v1, bỏ các cột như thí nghiệm chính, in phân bố nhãn, chia fold 1 | `data/processed/dataset_comparison/train_fold_1.csv`, `test_fold_1.csv` |
| 2 | chuẩn hóa MinMax, RUS và Borderline-SMOTE với cấu hình giống thí nghiệm chính | `train_smote_fold_1.csv`, `minmax_scaler_unsw_nb15_v1_fold_1.pkl` |
| 3 | huấn luyện hai mô hình baseline và smote, ghi lại thời gian huấn luyện | `saved_models/dataset_comparison/` |
| 4 | đánh giá hai mô hình trên tập test fold 1 | `outputs/results/dataset_comparison/unsw_nb15_v1/metrics_results.csv` |

## 7. Lưu ý

- chạy các cell theo đúng thứ tự, vì cell sau đọc các tệp do cell trước tạo ra.
- nội dung trong `/content` của Colab sẽ mất khi runtime bị ngắt, nên sao lưu `saved_models/` và `outputs/` lên Google Drive sau khi chạy xong.
- kết quả có thể thay đổi nếu đổi dữ liệu, tham số, random seed hoặc phiên bản thư viện.
- `dataset_comparison.ipynb` không chạy độc lập được khi chưa có `label_encoder.pkl`.
