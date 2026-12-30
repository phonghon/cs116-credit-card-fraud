# Stage 3B — LightGBM HPO có ngân sách

Chạy/resume bằng đúng venv:

```powershell
Set-Location 'D:\UIT\CS116\Credit_Card_Fraud'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' scripts/run_hpo.py --seed auto --trials 12
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m unittest discover -s tests -p test_hpo.py -v
```

`--seed 42` chỉ chạy seed 42; `--seed 2026` yêu cầu seed 42 đã hoàn tất và đạt điều kiện. Budget từ 1–12 trials mỗi outer fold, không thay đổi budget sau khi run đã có config lock. `--output-dir` dành cho output riêng, không trỏ tới dữ liệu hoặc thư mục Stage cũ. Các trial đã hoàn tất được đọc lại từ checkpoint JSON, không huấn luyện lại.

Optuna chưa cài. Dùng deterministic random search, numpy Generator seed=731+fold (732/733/734), cùng danh sách candidates giữa hai outer seeds. Trial IDs 0–11, 12 trials/fold, tối đa 36 trials cho seed 42. Không thêm trials dựa trên outer score. Seed 2026 chỉ chạy nếu seed 42 có mean và pooled AUC tăng, ít nhất 2/3 folds cải thiện; quy tắc này được khóa trước training, chỉ dùng quyết định có chạy robustness check, không dùng chọn trial hoặc đổi space.

Search space 6 dimensions:

| Tham số sklearn API | Phân phối |
|---|---|
| num_leaves | Integer 15–63, giới hạn ≤2^max_depth nếu depth dương |
| max_depth | Categorical -1, 5, 6, 7, 8, 9, 10 |
| min_child_samples | Integer 30–200 |
| learning_rate | Log-uniform 0.02–0.08 |
| colsample_bytree | Uniform 0.75–1.0 |
| reg_lambda | Log-uniform 0.01–20 |

Không search bagging: giữ subsample=1 và không bật bagging_freq. Giữ objective binary, class weighting, native categorical, max_bin=127, n_estimators upper bound=1500, patience=100, learner random_state=42, CPU 2 luồng và deterministic như baseline. Tham số đối chiếu [LightGBM 4.7.0 Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html). Không truyền đồng thời aliases gây xung đột.

Outer/inner indices được đọc nguyên từ Stage 2 (42) và Stage 3A (2026), đối chiếu với deterministic reconstruction và raw labels/IDs. Vocabulary chỉ fit inner training rồi dùng chung cho các trials trong cùng fold. `search_inner` không nhận outer data hoặc outer labels; trial thắng theo inner ROC-AUC, hòa điểm chọn ID nhỏ nhất. Early stopping cũng dùng inner validation. Inner objective có selection bias; không so nó với outer baseline AUC.

Vocabulary fit lại toàn outer training; `refit_predict` dùng đúng selected parameters và rounds, không nhận outer labels. Outer predictions tính một lần cho selected trial; outer labels chỉ được truy cập để chấm metric sau bước này. Reuse các utility của Stage 1/2, không chạy lại runner Stage 1/2/3A. Các outer folds đã được phân tích trước đó nên không phải một test set hoàn toàn mới.

Memory guard giữ 1536 MiB trước load/experiment, 1024 MiB trước mỗi fit/refit; trials và folds tuần tự, xóa model và garbage collection. Sampler/checkpoint/data/config/version được khóa để resume. Không cài package, không GPU, không submission mới.

Artifacts và logs ở `results/evaluations/stage3b/`; notebook `04_lightgbm_hpo.ipynb` chỉ đọc kết quả, không tự train. Cấu hình trial tốt nhất khác nhau giữa outer folds là kết quả của một procedure HPO, không phải một global final model. Nếu sau này cần full-data model, phải chọn tham số trên toàn labeled training bằng một protocol riêng, không lấy fold có outer AUC cao nhất.
