"""Stage 3A: repeated CV và targeted ablation; tái sử dụng CV Stage 2."""
import gc
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_data, save_json, sha256
from scripts import run_cv as cv
from src.cv_analysis import summarize, comparison_metrics
import numpy as np
import pandas as pd
import psutil

OUT = ROOT / "results/evaluations/stage3a"
OLD = ROOT / "results/evaluations/stage2"
SCAM = "is_ai_generated_scam_attempt"
PLAN = [("lightgbm_seed2026", 2026, []), ("lightgbm_no_scam_seed42", 42, [SCAM]), ("lightgbm_no_scam_seed2026", 2026, [SCAM])]


def preserve():
    snapshot = cv.read_json(OUT / "prior_stages_snapshot.json")
    changed = [p for p,h in snapshot.items() if not (ROOT/p).exists() or sha256(ROOT/p) != h]
    result = {"files_checked": len(snapshot), "unchanged": not changed, "changed": changed}
    save_json(OUT / "preservation.json", result)
    if changed:
        raise ValueError(f"Artifact trước Stage 3A đã thay đổi: {changed}")
    return result


def verify_reference():
    baseline = load_config()
    preserve()
    cv.verify_saved_run(baseline)  # Chỉ đọc; không gọi runner Stage 1/2.
    truth = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["id", "is_fraud"])
    y = truth.is_fraud.to_numpy()
    splits = dict(np.load(OLD / "cv_splits.npz"))
    cv.validate_splits(splits, y)
    original = cv.read_json(ROOT / "configs/cv.json")
    expected = cv.make_splits(y, original)
    if set(splits) != set(expected) or any(not np.array_equal(splits[k], expected[k]) for k in splits):
        raise ValueError("Splits Stage 2 khác protocol seed 42")
    records = cv.read_json(OLD / "fold_results_lightgbm.json")
    oof = pd.read_csv(OLD / "oof_lightgbm.csv")
    checked = cv.validate_oof(oof, y, splits, records)
    np.testing.assert_array_equal(oof.id, truth.id)
    summary = summarize(records, oof)
    saved = cv.read_json(OLD / "cv_summary.json")["experiments"]["lightgbm"]
    for key in ["mean_cv_auc", "std_cv_auc", "pooled_oof_auc", "mean_ap"]:
        if abs(summary[key] - saved[key]) > 1e-12:
            raise ValueError(f"Stage 2 metric sai: {key}")
    features = cv.read_json(ROOT / "results/evaluations/dataset_audit.json")["features"]
    for record in records:
        if record["parameters"] != baseline["model"] or record["inner_schema"]["features"] != features or record["outer_schema"]["features"] != features:
            raise ValueError("Hyperparameters/features Stage 2 khác baseline")
    result = {"valid": True, **checked, "summary": summary,
              "methodology": "Đã đọc implementation: select_iterations chỉ nhận inner train/validation; refit_predict không nhận outer validation labels/eval_set. Vocabulary fit inner train rồi outer train riêng. Không thấy methodological flaw nghiêm trọng trong phạm vi kiểm tra; metadata availability vẫn thiếu."}
    save_json(OUT / "stage2_verification.json", result)
    return baseline, original, features, splits, summary


def experiment_config(original, seed):
    return dict(original, seed=seed, challenger=None, targeted_ablation=False, bootstrap_replicates=0)


def report():
    verified = cv.read_json(OUT / "stage2_verification.json")
    experiments = {"lightgbm_seed42": {"seed": 42, "features": 24, **verified["summary"]}}
    records = {"lightgbm_seed42": cv.read_json(OLD / "fold_results_lightgbm.json")}
    oofs = {"lightgbm_seed42": OLD / "oof_lightgbm.csv"}
    for name, seed, exclude in PLAN:
        path = OUT / f"oof_{name}.csv"
        record_path = OUT / f"fold_results_{name}.json"
        if not path.exists() or not record_path.exists():
            continue
        records[name] = cv.read_json(record_path)
        data = pd.read_csv(path)
        splits_path = OLD / "cv_splits.npz" if seed == 42 else OUT / "cv_splits_seed2026.npz"
        truth = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["id", "is_fraud"])
        cv.validate_oof(data, truth.is_fraud.to_numpy(), dict(np.load(splits_path)), records[name])
        np.testing.assert_array_equal(data.id, truth.id)
        experiments[name] = {"seed": seed, "features": 24-len(exclude), **summarize(records[name], data)}
        oofs[name] = path
    comparisons = {}
    for seed in [42, 2026]:
        a, b = f"lightgbm_seed{seed}", f"lightgbm_no_scam_seed{seed}"
        if b in experiments:
            comparisons[str(seed)] = comparison_metrics(pd.read_csv(oofs[a]), pd.read_csv(oofs[b]), records[a], records[b])
            comparisons[str(seed)]["mean_ap_difference"] = experiments[b]["mean_ap"] - experiments[a]["mean_ap"]
    summary = {"experiments": experiments, "ablation": comparisons,
               "pending": [name for name,_,_ in PLAN if name not in experiments],
               "limits": "Sáu fold từ hai seeds không độc lập. Không gộp hai OOF như hai bộ samples độc lập; không chọn seed theo điểm cao. Ablation không chứng minh có/không Leakage. Chưa có metadata availability của cờ scam. Bootstrap bổ sung chưa thực hiện."}
    save_json(OUT / "experiment_summary.json", summary)
    pd.DataFrame([dict(experiment=k, **v) for k,v in experiments.items()]).to_csv(OUT / "experiment_results.csv", index=False)
    text = "# Stage 3A — Validation Robustness và Targeted Ablation\n\n"
    text += "| Experiment | Seed | Features | Mean CV AUC | Std AUC | Pooled OOF AUC | Mean AP |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for name,s in experiments.items():
        text += f"| {name} | {s['seed']} | {s['features']} | {s['mean_cv_auc']:.8f} | {s['std_cv_auc']:.8f} | {s['pooled_oof_auc']:.8f} | {s['mean_ap']:.8f} |\n"
    text += "\nChưa chạy/hoàn tất: " + ", ".join(summary["pending"]) + ".\n\n"
    if "lightgbm_seed2026" in experiments:
        a,b = experiments["lightgbm_seed42"], experiments["lightgbm_seed2026"]
        text += f"Seed 2026−42: delta mean AUC={b['mean_cv_auc']-a['mean_cv_auc']:+.8f}, pooled delta={b['pooled_oof_auc']-a['pooled_oof_auc']:+.8f}. Đây là variation giữa hai split schemes, không phải paired fold estimate hoặc kiểm định tương đương.\n\n"
    for name,rows in records.items():
        text += f"## {name}\n\n| Fold | AUC | AP | Best iteration | Fit+refit (s) | Train−validation gap |\n|---|---:|---:|---:|---:|---:|\n"
        for r in rows:
            text += f"| {r['fold']} | {r['roc_auc']:.8f} | {r['average_precision']:.8f} | {r['best_iteration']} | {r['training_seconds']:.2f} | {r['outer_training_auc']-r['roc_auc']:.8f} |\n"
    for seed,cmp in comparisons.items():
        text += f"\n## Ablation seed {seed}\n\nDelta AUC = A1−A0 theo folds: {cmp['fold_auc_differences']}; mean={cmp['delta_mean_cv_auc']:+.8f}; pooled={cmp['delta_pooled_oof_auc']:+.8f}; mean AP delta={cmp['mean_ap_difference']:+.8f}; cải thiện {cmp['folds_improved']}/3 folds.\n"
    recommendation = 'Hoàn tất các experiment còn thiếu trước khi chọn milestone mới.'
    if not summary['pending']:
        recommendation = 'Ưu tiên HPO LightGBM có ngân sách nhỏ trong inner validation, giữ outer validation để đánh giá và reference 24 features. Hai seeds mới chỉ cung cấp bằng chứng robustness ban đầu, chưa phải kiểm định tương đương. Không tự thực hiện milestone tiếp theo.'
    text += "\n## Đánh giá phương pháp\n\n" + summary["limits"] + " Fold variation, seed variation, sampling uncertainty và rủi ro Leakage là các khái niệm khác nhau. Chênh lệch mean giữa seeds không phải paired fold estimate.\n\n## Milestone kế tiếp\n\n" + recommendation + '\n'
    (OUT / "ablation_comparison.md").write_text(text, encoding="utf-8")
    if len(experiments) > 1:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4))
        for name,rows in records.items():
            ax.plot([r['fold'] for r in rows],[r['roc_auc'] for r in rows],marker='o',label=name)
        ax.set(xticks=[1,2,3],xlabel='Outer fold (khác mẫu giữa seeds)',ylabel='ROC-AUC');ax.legend(fontsize=7);fig.tight_layout()
        fig.savefig(OUT/'fold_auc.png',dpi=140);plt.close(fig)
    return summary


def run():
    baseline, original, features, split42, _ = verify_reference()
    versions = {p: cv.metadata.version(p) for p in ['lightgbm','pandas','numpy','scikit-learn']}
    effective = {"baseline_parameters": baseline['model'], "protocol": original, "plan": PLAN,
                 "model_random_state_note": "Giữ random_state=42 của learner; đổi outer/inner split seeds để cô lập ảnh hưởng split.",
                 "versions": versions, "raw_sha256": sha256(ROOT/'data/raw/train.csv'),
                 "cv_source_sha256": sha256(ROOT/'scripts/run_cv.py'), "preprocessing_sha256": sha256(ROOT/'src/common.py')}
    lock=OUT/'config_used.json'
    if lock.exists() and cv.read_json(lock) != __import__('json').loads(__import__('json').dumps(effective)):
        raise ValueError('Config/data/code khác checkpoint; không trộn experiments')
    save_json(lock,effective)
    before=cv.resources()
    save_json(OUT/'resource_audit.json',dict(before=before,total_mib=psutil.virtual_memory().total/2**20,used_mib=psutil.virtual_memory().used/2**20,minimum_start_mib=original['minimum_start_available_mib'],minimum_phase_mib=original['minimum_phase_available_mib']))
    report()
    cv.require_memory('Stage 3A trước load/training',original['minimum_start_available_mib'])
    train,test,sample=load_data();del test,sample;gc.collect()
    y=train.is_fraud.astype('uint8').to_numpy();ids=train.id.to_numpy();frame=train[features].copy();del train;gc.collect()
    split2026=cv.make_splits(y,experiment_config(original,2026))
    path=OUT/'cv_splits_seed2026.npz'
    if path.exists():
        saved=dict(np.load(path))
        if set(saved)!=set(split2026) or any(not np.array_equal(saved[k],split2026[k]) for k in saved):raise ValueError('Splits seed2026 khác checkpoint')
    else:np.savez_compressed(path,**split2026)
    old_out=cv.OUT
    try:
        cv.OUT=OUT  # Chỉ đổi output trong tiến trình này; code/default Stage 2 giữ nguyên.
        for name,seed,exclude in PLAN:
            save_json(OUT/'run_state.json',dict(status='running',experiment=name,phase='resource_check'))
            cv.require_memory(name,original['minimum_start_available_mib'])
            selected=[f for f in features if f not in exclude]
            if set(features)-set(selected)!=set(exclude) or len(selected)!=24-len(exclude):raise ValueError('Ablation feature set sai')
            records=cv.run_experiment(name,'lightgbm',frame[selected],y,ids,split42 if seed==42 else split2026,baseline['model'],experiment_config(original,seed))
            report();preserve();gc.collect()
    finally:cv.OUT=old_out
    save_json(OUT/'run_state.json',dict(status='complete',experiments=[n for n,_,_ in PLAN],after=cv.resources()))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.FileHandler(OUT/'run_log.txt',encoding='utf-8'),logging.StreamHandler()],force=True)
    try:run()
    except Exception as exc:
        state=cv.read_json(OUT/'run_state.json') if (OUT/'run_state.json').exists() else {'experiment':'lightgbm_seed2026','phase':'preflight'}
        state.update(status='blocked_memory' if isinstance(exc,MemoryError) else 'failed',error=f'{type(exc).__name__}: {exc}',resources=cv.resources())
        save_json(OUT/'run_state.json',state)
        preserve()
        logging.exception('Stage 3A dừng; không báo experiment chưa hoàn tất là thành công')
        sys.exit(2 if isinstance(exc,MemoryError) else 1)
