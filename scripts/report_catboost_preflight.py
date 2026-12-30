"""Báo cáo và notebook Experiment12 bị dependency blocker; không training."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_catboost_digit_te import OUT, ROOT, read
from src.common import save_json, sha256
import nbformat as nbf
import importlib.metadata as metadata


def build():
    pre = read(OUT / 'preflight.json')
    state = read(OUT / 'run_state.json')
    tests = read(OUT / 'test_results.json')
    usage = read(OUT / 'resource_usage.json')
    if state['status'] != 'dependency_blocked':
        raise ValueError('Báo cáo này chỉ dành cho missing-dependency preflight')
    planned = dict(status='draft_not_frozen_dependency_blocked', experiment='Experiment12',
        primary='0.50 * p_A1 + 0.50 * p_CatBoost', secondary='CatBoost standalone',
        parameters=dict(loss_function='Logloss', eval_metric='AUC', task_type='CPU', thread_count=2,
            grow_policy='SymmetricTree', boosting_type='Plain', learning_rate=.05, l2_leaf_reg=3,
            iterations=6000, bootstrap_type='No', random_strength=1, random_seed=42,
            border_count=128, one_hot_max_size=2, max_ctr_complexity=1, allow_writing_files=False, used_ram_limit='3gb'),
        depths=[2, 4], patience=200, class_weighting=False, resampling=False,
        selection='Highest inner best AUC; tolerance1e-5 ưu tiên depth2; rounds=best_iteration_index+1; không scaling',
        refit='T cross-fitted TE; selected depth/rounds; không outer eval_set/early stopping',
        encoding=dict(source='src/digit_key_target_encoder.py unchanged', smoothing=20, folds=5, seed=731,
            key_rules=pre['key_rules'], prior='Complement-only cho training CF; full permitted T/I cho V/J; unseen=fit prior'),
        representation='24 originals +18 numeric float64 TE; 5 raw string native categorical columns',
        split_seeds=[42, 2026], outer_folds=3, saved_split_hashes=pre['saved_split_hashes'],
        fit_budget=dict(inner=12, outer_refit=6, total_main=18),
        resources=dict(sequential=True, cpu_threads=2, maximum_rss_mib=3072, minimum_available_mib=2048,
            per_fit_seconds=600, training_seconds_budget=10800, used_ram_limit_is_soft=True,
            prolonged_violation_stop='Dừng an toàn; duration/polling cần khóa trước main CV, hiện chưa triển khai'),
        bootstrap=dict(replicates=2000, seed=110731, strata='outer_fold,target within each seed',
            paired=True, estimator='mean3 fold AUC deltas', ci='percentile95%', independent_seeds=False,
            limitation='Conditional on fixed predictions; không retraining variability, selection bias hoặc distribution shift'),
        practical_gate=dict(each_seed_mean_delta_min=.0005, each_seed_positive_folds_min=2,
            worst_fold_delta_min=-.001, valid_convergence=True, no_leakage=True, complete_aligned_oof=True),
        failure='Giữ A1; dependency/resource/cap/methodological blocker không phải performance failure',
        prohibitions=['No A1 retrain', 'No alternate weights/depths/learner seeds', 'No seed3407',
            'No final full-data CatBoost', 'No new submission', 'No auto-install', 'No Experiment13/TabM'],
        protocol_sha256=None, resolved_model_parameters=None, api_verification_passed=False,
        reason='Chưa qua dependency/API checks nên không tạo configs/experiment12_catboost_protocol.json')
    save_json(OUT / 'planned_protocol.json', planned)
    table = '| Seed | Rows | A1 mean-fold AUC | Pooled OOF AUC | Mean AP |\n|---|---:|---:|---:|---:|\n'
    for seed, s in pre['a1_verified'].items():
        table += f"| {seed} | {s['rows']} | {s['mean_cv_auc']:.8f} | {s['pooled_oof_auc']:.8f} | {s['mean_ap']:.8f} |\n"
    constraints = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata['Name']})
    (OUT / 'dependency_constraints.txt').write_text('\n'.join(constraints) + '\n', encoding='utf-8')
    command = "& 'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe' -m pip install --only-binary=:all: --upgrade-strategy only-if-needed --constraint results/evaluations/experiment12_catboost/dependency_constraints.txt 'catboost==1.2.10'"
    text = '# Experiment12 — dependency_blocked\n\nNgày 15/11/2026 (Asia/Saigon). Chỉ hoàn thành preflight; chưa chạy nested CatBoost CV. Không có kết quả performance mới.\n\n'
    text += '## A. Preflight Verification\n\n'
    text += 'Hai A1 OOF đã kiểm đủ699.960 rows/seed, unique IDs, original row order, targets, outer folds và saved inner partitions. A1/S2 split provenance khớp; A1 là primary reference. Fold AUC/AP và pooled metrics tái tính khớp tolerance1e-12. Kiểm SHA25695 entries Exp10 và72 entries Exp11, source encoder/training không đổi; kiểm12 phase proofs và60 encoder complements, complement priors và assignments. Không tạo splits mới hoặc train lại A1.\n\n' + table
    text += '\nRaw train699.960/test299.984, fraud11.689, train/test IDs không overlap. Schema24+18,5 native categorical columns đúng; feature order khớp saved inner/outer schemas. Notebook10/11 đọc và validate, không lỗi output.\n\n'
    text += f"Python `{pre['dependency']['python_executable']}`: `{pre['dependency']['error']}`. NumPy {pre['dependency']['versions']['numpy']}, pandas {pre['dependency']['versions']['pandas']}. CatBoost version installed: không có.\n\n"
    text += '## B. Locked Experimental Protocol\n\n**Chưa freeze protocol** vì dependency gate chưa đạt. `planned_protocol.json` chỉ lưu thiết kế yêu cầu: primary fixed50/50, secondary standalone, depth2/4; không phải config đã được API kiểm chứng. Exact requested parameters nằm trong draft. Tie tolerance1e-5 ưu tiên depth2; refit rounds=zero-based best iteration+1. Reuse exact m20/K5/seed731 encoder, đúng I/J và T/V boundaries. Không ghi resolved params hay protocol SHA256 giả. Main CV/checkpoint/resource-termination implementation còn phải hoàn thiện sau dependency/API verification.\n\n'
    text += '## C. Resource Probe\n\nKhông chạy CatBoost smoke/resource probe vì import thất bại. PyPI metadata xác nhận wheel `catboost-1.2.10-cp314-cp314-win_amd64.whl`; declared requirements numpy>=1.16,<3 và pandas>=0.24,<4 bao gồm versions hiện có, nhưng không chứng minh runtime compatibility. Chưa download/install wheel. [PyPI1.2.10](https://pypi.org/project/catboost/1.2.10/) và `pypi_compatibility_evidence.json`.\n\n'
    for heading, body in [
        ('D. Nested CV Results', 'Chưa chạy:0/18 main fits,0 outer evaluations. Không có selected depth/rounds, convergence hoặc train–validation gap cho CatBoost.'),
        ('E. Primary Ensemble Results', 'Chưa có CatBoost OOF; không tính50/50 blend, AUC/AP, Delta, positive folds hoặc worst-fold Delta.'),
        ('F. Secondary CatBoost Results', 'Chưa đánh giá standalone; không được diễn giải dependency blocker thành learner thua A1.'),
        ('G. Prediction Diversity', 'Pearson/Spearman/ranking disagreements chưa tính. Thiếu paired predictions; không suy từ summary AUC.'),
        ('H. Statistical Uncertainty', 'Bootstrap2000 seed110731 chưa chạy. Chưa có CI. Khi đủ OOF phải paired stratify fold×target riêng mỗi seed; repeated development rows không independent test.'),
        ('I. Model Selection', 'Outcome D: **dependency_blocked**. Gate chưa đánh giá; không phải pass/fail về performance. Giữ A1 incumbent. Không promote blend hoặc standalone.')]:
        text += f'## {heading}\n\n{body}\n\n'
    text += f"## J. Resource and Test Results\n\nPreflight wall {usage['preflight_wall_seconds']:.2f}s; sampled peak RSS{usage['approx_peak_rss_mib']:.2f}MiB, private{usage['approx_peak_private_mib']:.2f}MiB; min available{usage['minimum_available_mib']:.2f}MiB. Main/smoke/A1 fits đều0, training0s. Các số trên là preflight, không phải benchmark CatBoost.\n\n"
    text += f"Thực chạy{tests['executed_tests']} tests:8 alignment/blocker tests mới +5 EncoderTests cũ, tất cả pass;0 failures/errors/skips. Đây là kiểm trước dependency, **không phải toàn bộ mandatory tests Experiment12 đã pass**. CatBoost import check thất bại; API/Pool/save-load/fixed-model label-perturbation/selection/off-by-one/OOF blend/resume tests chưa chạy hoặc chưa triển khai. Không chạy các tests cũ ghi artifacts hoặc fit LightGBM.\n\n"
    text += 'Notebook executor ban đầu không import được `nbclient`; dùng `jupyter_client` đã có để execute6 code cells bằng đúng Python yêu cầu, không cài package. ZMQ phát RuntimeWarning về Proactor event loop và tự dùng selector thread; execution hoàn tất,0 error outputs. Đây là warning vận hành, không convergence/resource failure của CatBoost.\n\n'
    text += '## K. Artifacts and Integrity\n\nNamespace mới `results/evaluations/experiment12_catboost/`. Runner chỉ hỗ trợ `--preflight-only`, không có inert training flags. Notebook12 đọc artifacts, trình bày các bước chưa chạy và được execute riêng; xem `notebook_execution.json`. `artifact_integrity.json` xác nhận before/after SHA256 toàn727 protected files; `artifact_manifest.json` hash các files mới. Không tạo CatBoost/blend OOF, placeholder metrics, final model/submission hoặc thay các artifacts cũ.\n\n'
    text += '## L. Strategic Recommendation\n\n1. Useful ranking signal của CatBoost: chưa biết.\n2. Fixed blend cải thiện A1: chưa biết.\n3. Stability trên2 seeds: chưa đánh giá.\n4. Chưa có cơ sở promote procedure.\n5. Không lấy missing dependency làm lý do kết luận CatBoost thất bại hoặc tự chạy TabM-mini+PLE.\n6. Giữ A1; cân nhắc freeze sớm nếu dependency/compute hoặc thời gian còn lại không đủ hoàn tất đúng protocol. Không triển khai milestone tiếp theo.\n\n'
    text += 'Ngoài CatBoost còn thiếu Python packages `graphviz` và `plotly` theo declared requirements; các direct dependencies còn lại có versions thỏa metadata. Lệnh đề xuất chạy từ project root để người dùng tự quyết định (chưa thực thi; constraint pin toàn bộ packages hiện có, chỉ cho resolver bổ sung packages thiếu; conflict sẽ dừng):\n\n```powershell\n' + command + '\n```\n\n'
    text += 'Sau khi dependency có mặt, cần kiểm import/init/CPU2/native categoricals/Pool/early stopping/save-load trên training-only toy subset, khóa resolved params và protocol/hash, hoàn thiện runner/tests/guards trước main18 fits. Wheel availability không thay thế bước này.\n'
    (OUT / 'analysis.md').write_text(text, encoding='utf-8')
    (OUT / 'decision_note.md').write_text('# Quyết định Experiment12\n\nOutcome D — dependency_blocked. Giữ A1 incumbent; chưa có performance evidence cho CatBoost/blend. Không đổi environment hoặc tự chuyển architecture. Xem analysis.md và dependency_verification.json.\n', encoding='utf-8')
    (ROOT / 'docs/experiment12_catboost.md').write_text('# Experiment12 — preflight bị chặn\n\nRunner hiện chỉ triển khai preflight, chưa main CV.\n\n```powershell\n& \'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe\' -B scripts/run_catboost_digit_te.py --preflight-only\n```\n\nĐọc saved inputs, kiểm OOF/splits/hash/schema và dependency, không training/install. Native exit code2 khi dependency/API chưa đạt; PowerShell wrapper có thể ánh xạ thành exit1. Lần này thiếu CatBoost. Không tái chạy các runners10/11 vì chúng có thể ghi artifacts cũ. `planned_protocol.json` chưa freeze; toàn bộ CatBoost fit/selection/refit/blend/bootstrap/checkpoint implementation còn chưa thực hiện. Notebook12 chỉ đọc báo cáo, không tự train.\n', encoding='utf-8')
    cells = [nbf.v4.new_markdown_cell('# Experiment12 — CatBoost Shallow + Digit-TE + Fixed A1 Ensemble\n\n**dependency_blocked** — 15/11/2026. Notebook preflight thực tế; chưa chạy CatBoost, không có performance results mới.')]
    cells.append(nbf.v4.new_code_cell("from pathlib import Path\nimport json,sys\nassert Path(sys.executable).resolve()==Path(r'D:\\UIT\\.venvs\\ml-gpu\\Scripts\\python.exe').resolve()\nimport pandas as pd\nfrom IPython.display import display\nroot=Path.cwd()\nif root.name=='notebooks': root=root.parent\nout=root/'results/evaluations/experiment12_catboost'\nread=lambda name: json.loads((out/name).read_text(encoding='utf-8'))\npre=read('preflight.json')\nstate=read('run_state.json')\ndisplay(state)"))
    sections = [
        ('1. Research Motivation', 'Model diversity có thể bổ sung A1. Public scores là snapshot người dùng cung cấp, không objective; không tự xác minh score.'),
        ('2. Experimental Hypotheses', 'Primary duy nhất:0.50 A1 +0.50 CatBoost. Standalone chỉ secondary; chưa có bằng chứng cải thiện.'),
        ('3. Methodology', 'I CF5fold và mappingI→J; chọn depth/rounds trênJ. RebuildT CF rồi mappingT→V; V không làm eval_set. Reuse saved splits42/2026; không seed3407.'),
        ('4. Dataset and Feature Schema', '24 originals +18 numeric TE, keyint64/TEfloat64,m20/K5/seed731. Five raw-string categories dự kiến giữ semantic native categorical; CatBoost adapter chưa API tested.'),
        ('5. Locked CatBoost Configuration', 'Chưa lock: dependency unavailable. Draft exact requested parameters ở planned_protocol.json; chưa có resolved params.'),
        ('6. Resource Probe', 'CatBoost smoke fit/save-load chưa chạy; wheel availability chỉ metadata evidence.'),
        ('7. Inner Selection', 'Chưa chạy depth2/4, tie1e-5 chọndepth2, rounds=best index+1. Không có selected configurations.'),
        ('8. Outer CV Results', 'Không có CatBoost OOF. Bảng sau chỉ tái tính A1 saved OOF, không phải CV mới.'),
        ('9. Primary Ensemble', 'Chưa tính blend vì thiếu complete valid CatBoost OOF. Không dùng summary AUC để giả lập.'),
        ('10. Paired Comparison', 'Chưa có paired results; không tạo placeholder metrics.'),
        ('11. Statistical Uncertainty', 'Bootstrap2000 seed110731 chưa chạy; không CI. Phân tích dự kiến conditional on fixed fitted predictions.'),
        ('12. Model Diversity', 'Pearson/Spearman/ranking diagnostics chưa chạy; không kết luận complementary signal.'),
        ('13. Overfitting and Convergence', 'Chưa có CatBoost fits hoặc convergence diagnostics. Resource stop khác early stopping.'),
        ('14. Practical Selection', 'Gate chưa đánh giá. Outcome D dependency_blocked; giữ A1.'),
        ('15. Resource Usage', 'Chỉ báo preflight memory/runtime, không CatBoost benchmark.'),
        ('16. Limitations', 'Dependency thiếu; runtime ABI/API chưa kiểm, main runner chưa triển khai. Các seed development cùng labelled rows không independent test.'),
        ('17. Next Research Decision', 'Người dùng tự quyết định cài package; sau đó verify API và freeze protocol trước main CV. Không Experiment13/TabM/seed3407/final submission.')]
    for heading, body in sections:
        cells.append(nbf.v4.new_markdown_cell(f'## {heading}\n\n{body}'))
        code = None
        if heading.startswith('4.'):
            code = "schema=read('feature_schema.json')\ndisplay(schema)\nassert len(schema['features'])==42"
        elif heading.startswith('5.'):
            code = "draft=read('planned_protocol.json')\ndisplay(draft)\nassert draft['status']=='draft_not_frozen_dependency_blocked'"
        elif heading.startswith('6.'):
            code = "display(read('dependency_verification.json'))\ndisplay(read('pypi_compatibility_evidence.json'))\ndisplay(read('resource_probe.json'))"
        elif heading.startswith('8.'):
            code = "display(pd.DataFrame(pre['a1_verified']).T[['rows','mean_cv_auc','pooled_oof_auc','mean_ap']])\ndisplay(pd.DataFrame(pre['folds']))"
        elif heading.startswith('15.'):
            code = "display(read('resource_usage.json'))\ndisplay(read('test_results.json'))\nassert state['main_catboost_fits']==0\nassert not state['protocol_frozen']"
        if code:
            cells.append(nbf.v4.new_code_cell(code))
    nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python (ml-gpu)', 'language': 'python'}})
    existing = ROOT / 'notebooks/12_catboost_digit_te.ipynb'
    if existing.exists():
        previous = nbf.read(existing, as_version=4)
        if [(c.cell_type, c.source) for c in previous.cells] != [(c.cell_type, c.source) for c in nb.cells]:
            raise ValueError('Notebook source thay đổi; không tự ghi đè executed outputs')
        nb = previous
    nbf.write(nb, ROOT / 'notebooks/12_catboost_digit_te.ipynb')
    print('Wrote blocked report and notebook; no model fits')


if __name__ == '__main__':
    build()
