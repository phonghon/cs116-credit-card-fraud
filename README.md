# CS116 — Dự đoán gian lận giao dịch thẻ tín dụng

Nhóm 13 · Đinh Hoàng Phong · 24521330 · GVHD ThS. Nguyễn Đức Vũ

Đồ án xếp hạng giao dịch theo nguy cơ gian lận. Chỉ số chính là ROC-AUC. Các thí nghiệm đi từ hồi quy logistic, cây quyết định và rừng ngẫu nhiên đến boosting, mã hóa theo nhãn và tổ hợp mô hình.

[Nguồn dữ liệu và trang cuộc thi Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11) · [Báo cáo PDF](output/pdf/bao_cao_cs116_fraud_detection.pdf) · [Mục lục thí nghiệm](docs/report_index.md)

## Điểm chính

| Phương án | Public ROC-AUC | Private ROC-AUC |
| --- | :---: | :---: |
| Tổ hợp tự huấn luyện | 0.95098 | 0.94770 |
| Tổ hợp tự huấn luyện kèm quy tắc vùng rủi ro thấp | 0.95104 | **0.94771** |
| Hợp nhất thứ hạng tái lập từ dennis6886 | **0.95794** | 0.94597 |
| Kết hợp dự đoán tự huấn luyện và tái lập cùng điểm Public cao nhất | **0.95794** | 0.94598 |

Tổ hợp tự huấn luyện đạt ROC-AUC trung bình 0.950275 trong kiểm định chéo xác nhận. Báo cáo trình bày đầy đủ điểm của các phương án và cách đối chiếu giữa Public và Private.

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| [eda/](eda/) | Notebook EDA độc lập, có sẵn bảng và biểu đồ sau khi chạy |
| [notebooks/](notebooks/) | Kiểm tra dữ liệu, huấn luyện, kiểm định, tái lập và tổ hợp dự đoán |
| [src/](src/) | Tiền xử lý, mã hóa đặc trưng, mô hình và suy luận |
| [scripts/](scripts/) · [configs/](configs/) · [tests/](tests/) | Điểm chạy, cấu hình và kiểm thử |
| data/raw/ | Dữ liệu Kaggle gốc gồm `train.csv`, `test.csv` và `sample_submission.csv` |
| [results/](results/) | Tóm tắt và số liệu chính của các thí nghiệm. Mô hình, checkpoint và dự đoán trung gian lưu cục bộ. |
| [report/](report/) | Mã nguồn LaTeX, BibTeX, hình và font |
| [output/pdf/](output/pdf/) | Bản PDF báo cáo |

## Cách mở và chạy

1. Đặt ba CSV của cuộc thi vào `data/raw/`. Git bỏ qua các CSV này, nên cần cung cấp chúng khi chạy từ bản sao mới.
2. Mở [notebook EDA](eda/00_eda.ipynb) và chọn kernel Python có pandas, NumPy, Matplotlib và ipykernel. Chạy **Run All** từ thư mục dự án hoặc `eda/`. Notebook đọc dữ liệu gốc và xuất biểu đồ dùng trong báo cáo.
3. Mở [notebook đối chứng](notebooks/15_classical_ml_benchmark.ipynb) để xem hồi quy logistic, cây quyết định, rừng ngẫu nhiên và boosting. Xem [mục lục thí nghiệm](docs/report_index.md) để tìm quy trình mã hóa, huấn luyện và kiểm định từng mô hình. Một số quy trình cũ yêu cầu môi trường cục bộ `D:\UIT\.venvs\ml-gpu` và các artifact đã lưu.
4. Xem [notebook xác nhận](notebooks/26_locked_finalist_confirmation.ipynb) và [notebook suy luận](notebooks/27_final_integrity_submission.ipynb) cho tổ hợp tự huấn luyện. Các notebook [tổ hợp theo thứ hạng](notebooks/28_rank_ensemble_followup.ipynb) và [đối chiếu OOF](notebooks/29_public_oof_complementarity.ipynb) trình bày kết quả kết hợp với dự đoán công khai.

## Tiền xử lý

- [Đối chứng học máy](src/classical_ml_preprocessing.py) dùng `ColumnTransformer` để one-hot biến phân loại, giữ cờ nhị phân và chuẩn hóa biến số cho hồi quy logistic.
- [LightGBM](src/common.py) dùng danh mục với từ điển được học từ phần huấn luyện. Bộ [mã hóa theo nhãn](src/digit_key_target_encoder.py) tạo đặc trưng huấn luyện bằng chia chéo, rồi dùng thống kê từ phần huấn luyện khi biến đổi phần kiểm định.
- Các phép biến đổi của hai nhánh hồi quy logistic và LightGBM nằm trong [nhánh cơ bản](src/glm_initialized_lightgbm.py) và [nhánh mở rộng](src/plain_joint_glm.py).

## Biên dịch báo cáo

Từ thư mục `report/`, chạy Tectonic với mã nguồn, BibTeX, hình và font trong cùng thư mục báo cáo.

~~~powershell
tectonic --outdir ../output/pdf bao_cao_cs116_fraud_detection.tex
~~~
