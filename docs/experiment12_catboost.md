# Experiment12 — preflight bị chặn

Runner hiện chỉ triển khai preflight, chưa main CV.

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -B scripts/run_catboost_digit_te.py --preflight-only
```

Đọc saved inputs, kiểm OOF/splits/hash/schema và dependency, không training/install. Native exit code2 khi dependency/API chưa đạt; PowerShell wrapper có thể ánh xạ thành exit1. Lần này thiếu CatBoost. Không tái chạy các runners10/11 vì chúng có thể ghi artifacts cũ. `planned_protocol.json` chưa freeze; toàn bộ CatBoost fit/selection/refit/blend/bootstrap/checkpoint implementation còn chưa thực hiện. Notebook12 chỉ đọc báo cáo, không tự train.
