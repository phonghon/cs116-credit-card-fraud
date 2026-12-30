# Dự đoán gian lận giao dịch thẻ tín dụng

**Đồ án môn học CS116.R11 - Lập trình Python cho Máy học**

**Nhóm 13** · Đinh Hoàng Phong · 24521330 · GVHD ThS. Nguyễn Đức Vũ

Đồ án xếp hạng giao dịch theo nguy cơ gian lận. Chỉ số chính là ROC-AUC. Các thí nghiệm đi từ hồi quy logistic, cây quyết định và rừng ngẫu nhiên đến boosting, mã hóa theo nhãn và tổ hợp mô hình.

[Nguồn dữ liệu và trang cuộc thi Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11) · [Báo cáo và kết quả (PDF)](report/pdf/bao_cao_cs116_fraud_detection.pdf)

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| [eda/](eda/) | Notebook EDA tạo bảng và biểu đồ khi chạy |
| [notebooks/](notebooks/) | Kiểm tra dữ liệu, huấn luyện, kiểm định, tái lập và tổ hợp dự đoán |
| [src/](src/) | Tiền xử lý, mã hóa đặc trưng, mô hình và suy luận |
| [scripts/](scripts/) · [configs/](configs/) · [tests/](tests/) | Điểm chạy, cấu hình và kiểm thử |
| [report/pdf/](report/pdf/) | Bản PDF báo cáo |

## Cách mở và chạy

Cài các thư viện trong [requirement.txt](requirement.txt) vào môi trường Python 3.14. Các thí nghiệm dùng GPU cần bản PyTorch phù hợp với CUDA trên máy.

~~~powershell
python -m pip install -r requirement.txt
~~~

1. Tải dữ liệu cuộc thi từ Kaggle và đặt vào `data/raw/`. EDA dùng `train.csv` và `test.csv`. Các bước xuất dự đoán dùng thêm mẫu nộp bài do Kaggle cung cấp.
2. Mở [notebook EDA](eda/00_eda.ipynb) và chọn kernel Python có pandas, NumPy, Matplotlib và ipykernel. Chạy **Run All** từ thư mục dự án hoặc `eda/`. Notebook đọc dữ liệu gốc và xuất biểu đồ dùng trong báo cáo.
3. Mở [notebook đối chứng](notebooks/15_classical_ml_benchmark.ipynb) để xem Logistic Regression, Decision Tree, Random Forest và boosting. Một số quy trình cũ yêu cầu môi trường cục bộ và artifact từ các thí nghiệm trước.
4. Xem [notebook xác nhận](notebooks/26_locked_finalist_confirmation.ipynb) và [notebook suy luận](notebooks/27_final_integrity_submission.ipynb) cho tổ hợp tự huấn luyện. Các notebook [tổ hợp theo thứ hạng](notebooks/28_rank_ensemble_followup.ipynb) và [đối chiếu OOF](notebooks/29_public_oof_complementarity.ipynb) trình bày kết quả kết hợp với dự đoán công khai.

## Tiền xử lý

- [Đối chứng học máy](src/classical_ml_preprocessing.py) dùng `ColumnTransformer` để one-hot biến phân loại, giữ cờ nhị phân và chuẩn hóa biến số cho hồi quy logistic.
- [LightGBM](src/common.py) dùng danh mục với từ điển được học từ phần huấn luyện. Bộ [mã hóa theo nhãn](src/digit_key_target_encoder.py) tạo đặc trưng huấn luyện bằng chia chéo, rồi dùng thống kê từ phần huấn luyện khi biến đổi phần kiểm định.
- Các phép biến đổi của hai nhánh hồi quy logistic và LightGBM nằm trong [nhánh cơ bản](src/glm_initialized_lightgbm.py) và [nhánh mở rộng](src/plain_joint_glm.py).
