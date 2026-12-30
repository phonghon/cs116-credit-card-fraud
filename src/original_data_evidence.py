"""E24 evidence interpretation and read-only OOF handoff; no external downloads/models."""
import csv,json,re,time
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import ROOT,sha256
from src.original_data_audit import OUT,FEATURES,read,save,csv_save,deduplicate_candidates,audit_decision,validate_splits,validate_oof,assert_development_seed

PRIOR=ROOT/'results/research/public_pipeline_gap_audit'
EVAL=ROOT/'results/evaluations'

def project_audit():
    paths=['configs/experiment10_digit_te_protocol.json','configs/stage4b_protocol.json','src/digit_key_target_encoder.py','src/per_value_hierarchical_te.py','src/plain_joint_glm.py','src/glm_initialized_lightgbm.py','scripts/run_plain_joint_glm.py','src/self_generated_ensemble_sources.py','src/self_generated_ensemble.py','src/target_first_gpt.py','src/shared_digit_cnn.py']
    proof=[]
    for relative in paths:
        p=ROOT/relative;text=p.read_text(encoding='utf8')
        proof.append(dict(path=relative,sha256=sha256(p),lines_read=len(text.splitlines()),purpose='Schema/TE/train-scope/split/init_score/OOF provenance inspection'))
    save(OUT/'project_code_read_audit.json',proof)
    a=read(ROOT/'configs/experiment10_digit_te_protocol.json');assert a['original_features']==FEATURES
    splits=[]
    for seed in (42,2026):
        assert_development_seed(seed);path=EVAL/('stage2/cv_splits.npz' if seed==42 else 'stage3a/cv_splits_seed2026.npz')
        with np.load(path) as bank:validate_splits(bank,699960)
        splits.append(dict(seed=seed,path=str(path.relative_to(ROOT)),sha256=sha256(path),passed=True))
    save(OUT/'split_verification.json',dict(passed=True,seeds=splits,seed3407_used=False))
    (OUT/'representation_novelty_audit.md').write_text('''# Existing representations — do not rename them as E24 discoveries

E08 tested unsupervised marginal frequency/exact-value representations. E10/A1 adds18 complement-only m20 digit target encodings to24 raw features: six numeric source columns × integer/tenths/cents. E14 investigated generator-aware multiscale/crossed TE. E17 adds exact/hierarchical alternatives. E20/G5 uses a60-key wide registry, m50 TE, log1p for its registered numeric columns, train-local scaling and categorical/joint one-hot design with sparse GLM. GB retains G5 GLM logits and adds the frozen shallow LightGBM correction. B3 is the earlier GLM-initialized A1 correction pipeline.

These are existing competition-label representations, not verified original-data evidence. The new quantization table is descriptive, not a newly selected fraud feature. No grid/rounding feature is promoted after this audit. A source-compatibility scalar would require a verified distinct external distribution, an explicit meaning/unit mapping and train-only cross-fitting; those prerequisites are assessed separately before fraud modeling.

Saved I/J are inside outer T, V is untouched for fitting; each row has one held-out outer prediction per development seed. No reuse of an outer model as an inner-J comparator: its training population includes J labels. Historical GB is reused only for provenance/parity and E25 OOF handoff here, not fraud screening.
''',encoding='utf8')
    return ['project_code_read_audit.json','split_verification.json','representation_novelty_audit.md','historical_notebook_read_audit.json']

def source_evidence():
    metadata=read(OUT/'source_snapshots/candidate_metadata.json')
    assert metadata['ref']=='uditjain13/credit-card-fraud-detection-2026' and metadata['currentVersionNumber']==5
    data_copy=PRIOR/'updates/20261114_dataset_description/dataset_description_user_supplied.txt'
    rules_copy=PRIOR/'rules_user_supplied_excerpt.txt'
    supplied=data_copy.read_text(encoding='utf8');rules=rules_copy.read_text(encoding='utf8')
    assert 'inspired by' in supplied and 'Credit Card Fraud Detection 2026' in supplied
    assert 'playground-series-s6e11' in rules and 'EXTERNAL DATA AND TOOLS' in rules and 'publicly available' in rules
    html=(OUT/'source_snapshots/official_data_retry1.html').read_text(encoding='utf8')
    assert 'uditjain13/credit-card-fraud-detection-2026' not in html
    rule_status=dict(source_copy_verified=True,origin='User-provided exact competition Rules excerpt, cached2026-11-14',official_url='https://www.kaggle.com/competitions/playground-series-s6e11/rules',cached_path=str(rules_copy.relative_to(ROOT)),cached_sha256=sha256(rules_copy),external_data_conditionally_permitted=True,current_official_revision_independently_verified=False,conditions=['public/equally accessible and no cost or Host Reasonableness Standard','appropriate rights/licenses','no human validation/test labeling','sharing and reproducibility requirements'],source_asset_blanket_approval=False)
    license=dict(permitted=metadata['licenseName']=='CC0: Public Domain',license=metadata['licenseName'],version=5,version_known=True,evidence='Public Kaggle dataset metadata API',metadata_sha256=sha256(OUT/'source_snapshots/candidate_metadata.json'),raw_file_license_not_inspected=True)
    source=dict(tier='C',status='similarity_plus_title_inspiration_only',exact_asset_confirmed=False,version_known=True,candidate_version=5,official_title_reference=True,official_reference_origin='User-supplied Data Description copy',official_asset_hyperlink_available=False,exact_generator_or_dataset_version_confirmed=False,raw_schema_verified=False,mapping_verified=False,critical_leakage_unresolved=True,nonredundant_hypothesis=False,reason='The supplied official text identifies an inspiration title, but no owner/hyperlink/version. Public notebook claims and matching names are not independent official provenance.')
    save(OUT/'rules_verification.json',rule_status);save(OUT/'license_verification.json',license);save(OUT/'source_verification.json',source)
    candidate=dict(url='https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026',kind='candidate_dataset',owner='uditjain13',title=metadata['title'],release_date=metadata['versions'][-1]['creationDate'],update_date=metadata['lastUpdated'],license=metadata['licenseName'],version=5,format='CSV and gen.py described; files not acquired',records=20000,records_evidence='Author metadata, not independently counted',schema='26 columns claimed; named fields overlap; raw schema unverified',labels='339/20000 frauds claimed in author metadata',connection='Title inspiration in supplied official text; exact asset claimed by public notebook',evidence_url='https://www.kaggle.com/api/v1/datasets/view/uditjain13/credit-card-fraud-detection-2026',tier='C',verification_status='not_verified_as_S6E11_generator_source')
    rows=[candidate]
    descriptions=[('https://www.kaggle.com/competitions/playground-series-s6e11/overview','official_competition','Kaggle','Official indexed overview','Metric/target verified from indexed official text; no exact-source identity'),('https://www.kaggle.com/competitions/playground-series-s6e11/data','official_data','Kaggle','Official Data Description','Live JS shell; cached supplied copy names inspiration title only'),('https://www.kaggle.com/competitions/playground-series-s6e11/rules','official_rules','Kaggle','Competition Rules','Cached supplied exact Rules; current web revision unavailable'),('https://www.kaggle.com/competitions/playground-series-s6e11/discussion','official_discussion_index','Kaggle','Discussion index','Live JS shell, no organizer-source confirmation'),(candidate['evidence_url'],'candidate_metadata','uditjain13','Candidate metadata version5','Owner/license/version/self-described NumPy synthesis verified, no S6E11 relationship'),('https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9524-shallow-tree-stack?scriptVersionId=369071572','public_notebook','alexchilton','Shallow tree stack v369071572','Local cached source read: exact dataset is third-party claim; uses original label lookup, excluded'),('https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298','public_notebook','goodpjw2008','Wide stack part12','Local source reference read as text only; no independent official provenance'),('https://github.com/mrjohnsonsea/playground-series-s6e11','public_project','mrjohnsonsea','Competition baseline repository','Public source about competition schema, no organizer confirmation'),('https://github.com/alexanderdesilva/Credit-Card-Fraud-Detection','derivative_source','alexanderdesilva','Power BI dataset project','Credits same Udit dataset; no S6E11 generator relationship')]
    for url,kind,owner,title,status in descriptions:rows.append(dict(url=url,kind=kind,owner=owner,title=title,release_date='unknown/not_applicable',update_date='not_verified_current',license='not_applicable_or_not_verified',version=5 if kind=='candidate_metadata' else None,format='metadata/document/code',records=None,schema='see primary candidate / local schema',labels='not imported',connection='Evidence only; not a separate verified source dataset',evidence_url=url,tier='D' if kind in ('derivative_source','public_project') else 'C' if kind=='public_notebook' else 'not_asset_tier',verification_status=status))
    rows=deduplicate_candidates(rows);assert len(rows)<=12;csv_save(OUT/'source_candidates.csv',rows)
    save(OUT/'source_manifest.json',dict(acquired=False,selected_source=None,candidate_ref=metadata['ref'],candidate_version=5,candidate_metadata_sha256=license['metadata_sha256'],external_raw_data_files=[],external_labels_imported=False,reason='Source provenance threshold not met; no CSV/gen.py download',original_train_test_overwritten=False))
    save(OUT/'source_competition_mapping.json',dict(status='not_performed_no_verified_source',mapping={},reason='No raw source acquired; matching names do not establish units or equivalent meaning'))
    (OUT/'official_rules_audit.md').write_text('''# Competition-specific Rules audit

Official URL: https://www.kaggle.com/competitions/playground-series-s6e11/rules

The exact competition Rules supplied by the user are cached at `results/research/public_pipeline_gap_audit/rules_user_supplied_excerpt.txt`. Section2.6 permits external data and models subject to public/equal access, cost/reasonableness and appropriate rights. Section3.4b prohibits human validation/test labeling; sharing/code-license and reproducibility obligations also apply. This is verified content of the supplied Rules copy, not an independently fetched current official revision. Bounded live attempts failed or returned JavaScript shells. No Kaggle SDK, credential file or auth environment is available; no access control was bypassed.

No blanket compliance certification is made for every external asset. E24 uses no external supervised labels, external predictions or pretrained models. Even with conditional external-data permission, a provenance failure independently blocks the proposed source-specific experiment. No Rules from another competition are substituted.
''',encoding='utf8')
    (OUT/'license_audit.md').write_text(f'''# License

Candidate API: {candidate['evidence_url']}

Fetched metadata pins owner `uditjain13`, dataset id11219727, version5, lastUpdated `{metadata['lastUpdated']}`, license **CC0: Public Domain**. Version4 notes changed auth_method None to No Authentication; category and version equivalence therefore cannot be assumed. The author describes20,000 fully synthetic NumPy-generated rows,339 frauds,26columns and no real cardholders. These are author metadata claims; raw CSV/gen.py were not acquired or counted. Metadata availability and CC0 do not establish S6E11 generator lineage. Competition CSV license is separately CC BY4.0 in supplied official copies.
''',encoding='utf8')
    (OUT/'provenance_evidence.md').write_text('''# Provenance: evidence versus inference

**Official supplied Data text:** S6E11 train/test are inspired by a dataset titled Credit Card Fraud Detection 2026. It states distributions are close but different. The pasted copy has no hyperlink, owner or version. This supports title-level inspiration only.

**Primary candidate metadata:** exact asset uditjain13/credit-card-fraud-detection-2026, id11219727/version5, CC0 and author-described NumPy synthesis are verified from the downloaded public metadata snapshot. The metadata establishes no connection to Kaggle's S6E11 generator.

**Third-party code:** cached Alex Chilton source scriptVersion369071572 links the exact candidate and calls it original. It includes per-value original fraud rates and an original-only model. These are third-party claims/techniques, not organizer verification. E24 does not execute the notebook, import its predictions, download original labels or implement label lookup. The second local public notebook and derivative GitHub projects do not supply independently documented source/version lineage.

**Live evidence:** official Data/Discussion HTML is a JS shell; source hyperlink is absent. Bounded web searches returned no independently verifiable S6E11 organizer-source confirmation. Other Playground episodes returned by search were rejected as irrelevant. No authenticated Kaggle access was available. At most10 relevant deduplicated source URLs are retained; only one identifiable external dataset candidate is retained.

**Tier C:** a plausible related candidate, not an officially confirmed exact generator source/version. Neither schema similarity, title equality, prevalence nor third-party repetition upgrades it to Tier A/B. No claim is made that no original dataset exists; the conclusion is that its exact lineage could not be established in this audit.
''',encoding='utf8')
    (OUT/'leakage_risk_assessment.md').write_text('''# Leakage risk and scope

No external CSV, source labels, prediction banks or pretrained weights are imported. No exact/near-duplicate label transfer exists. Source overlap is **not measured**, not claimed zero: acquisition is blocked before source mapping/overlap stages by Tier C provenance. External labeled usage would require a separate scope and legality audit even if provenance became available.

Competition duplicate keys use only24 raw features, Decimal-normalized numerical equality and exact categorical text; complete signatures verify hash collisions. Training-label conflicts are reporting diagnostics only and are never read by domain-feature construction or a fraud model. Quantization/shift use features only; domain classification has artificial train/test-domain labels, excludes id/fraud labels and fits preprocessing vocabulary only on its domain training split. No held-out fraud label is used to select a new feature. Data/likelihood summaries are not OOF predictions.

If future evidence enabled the source-compatibility experiment, fit it only on external features and permitted I/T, cross-fit training representations, exclude J/V/test from fitting, keep G5 initialization unchanged and add exactly one preregistered scalar to the GB correction. No such fit is performed here.
''',encoding='utf8')
    save(OUT/'search_observations.json',dict(discovery_budget=12,retained_URL_count=len(rows),identifiable_external_candidates=1,queries=['Kaggle Playground Series S6E11 original data Credit Card Fraud Detection 2026','uditjain13 credit-card-fraud-detection-2026','playground-series-s6e11 dataset source','site:kaggle.com/competitions/playground-series-s6e11/data inspired','site:kaggle.com/competitions/playground-series-s6e11 original dataset','site:kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026 License','site:kaggle.com/competitions/playground-series-s6e11/rules EXTERNAL DATA'],rejected='Other Playground competitions and generic fraud sources are not evidence for S6E11',live_official_source_hyperlink_found=False,authenticated_local_access=dict(kaggle_SDK=False,credential_file=False,auth_environment=False),bounded_retries=True))
    return ['source_candidates.csv','rules_verification.json','license_verification.json','source_verification.json','source_manifest.json','source_competition_mapping.json','official_rules_audit.md','license_audit.md','provenance_evidence.md','leakage_risk_assessment.md','search_observations.json']

def decide():
    decision=audit_decision(read(OUT/'source_verification.json'),read(OUT/'rules_verification.json'),read(OUT/'license_verification.json'))
    if decision=='verified_source_experiment_eligible':raise RuntimeError('A newly verified source requires a separately frozen source feature definition before fraud fitting; no implicit source acceptance')
    final={'source_not_verified':'audit_completed_no_verified_source','rules_or_license_blocked':'audit_completed_rules_blocked','no_new_information':'audit_completed_no_usable_signal','leakage_risk_unresolved':'audit_completed_leakage_blocked'}[decision]
    save(OUT/'audit_decision.json',dict(decision=decision,final_state=final,source_tier=read(OUT/'source_verification.json')['tier'],GO=False,reason='Exact S6E11 source asset/version not established by Tier A or strongly verified Tier B evidence',competition_only_audit_required=True,source_mapping_overlap='not_applicable_no_verified_source',external_fraud_labels_used=False,fraud_model_training_allowed=False,screening_fullCV_ensemble_bootstrap='not_applicable_by_preregistered_audit_gate'))
    (OUT/'decision_note.md').write_text(f'# E24 decision\n\n`{final}` / `{decision}`. Competition-only structural audit completed, source provenance insufficient. No B24/C24 fraud fits, R24 blends or bootstrap. A negative audit is a valid research result, not a claim that no related source exists.\n',encoding='utf8')
    return ['audit_decision.json','decision_note.md']

def oof_handoff():
    from scipy.special import expit,logit
    truth=pd.read_csv(ROOT/'data/raw/train.csv',usecols=['id','is_fraud']);registry=pd.read_csv(EVAL/'experiment21_self_generated_ensemble/model_registry.csv')
    assert set(registry.seed)=={42,2026} and registry.eligible.all()
    rows=[];parities=[];references=[]
    for seed in (42,2026):
        split=dict(np.load(EVAL/('stage2/cv_splits.npz' if seed==42 else 'stage3a/cv_splits_seed2026.npz')));selected={}
        for _,item in registry[registry.seed==seed].iterrows():
            p=ROOT/item.path;assert sha256(p)==item.OOF_sha256
            frame=pd.read_csv(p,usecols=['id','y_true','fold','prediction'],float_precision='round_trip');validate_oof(frame,truth,split)
            assert item.status=='self_generated_oof_verified'
            if item.model_id in ('GB','B3'):
                proofs=json.loads(item.proofs)
                for proof in proofs:
                    assert sha256(ROOT/proof['checkpoint'])==proof['checkpoint_sha256'] if (ROOT/proof['checkpoint']).is_file() else sha256(ROOT/proof['checkpoint']/'complete.json')==proof['checkpoint_sha256']
                    cp=ROOT/proof['checkpoint']/'prediction.npy';assert sha256(cp)==proof['prediction_sha256']
                    ix=split[f"outer_valid_{proof['fold']}"];error=float(np.max(np.abs(np.load(cp,mmap_mode='r')-frame.prediction.to_numpy()[ix])));assert error<=1e-12
                    parities.append(dict(model=item.model_id,seed=seed,fold=proof['fold'],OOF_vs_checkpoint_max_error=error))
                selected[item.model_id]=frame.prediction.to_numpy(copy=True)
            rows.append(dict(model_id=item.model_id,seed=seed,path=str(p.relative_to(ROOT)),sha256=sha256(p),rows=len(frame),eligible=True,provenance='Self-generated; current SHA/alignment verified; E21 checkpoint lineage registry hash-protected',complete_outer_folds=3))
            del frame
        cnn=EVAL/f'experiment22_shared_digit_cnn/oof_CNN_seed{seed}.csv';manifest=read(cnn.parent/'artifact_manifest.json');assert sha256(cnn)==manifest[str(cnn.relative_to(ROOT))]
        frame=pd.read_csv(cnn,usecols=['id','y_true','fold','prediction'],float_precision='round_trip');validate_oof(frame,truth,split)
        rows.append(dict(model_id='CNN',seed=seed,path=str(cnn.relative_to(ROOT)),sha256=sha256(cnn),rows=len(frame),eligible=True,provenance='Self-trained E22 CNN; SHA/alignment verified; original cap diagnostics retained',complete_outer_folds=3))
        r21=expit(.75*logit(np.clip(selected['GB'],1e-6,1-1e-6))+.25*logit(np.clip(selected['B3'],1e-6,1-1e-6)))
        from sklearn.metrics import roc_auc_score
        auc=float(np.mean([roc_auc_score(truth.is_fraud.to_numpy()[split[f'outer_valid_{f}']],r21[split[f'outer_valid_{f}']]) for f in (1,2,3)]))
        references.append(dict(seed=seed,recipe='R21-01',GB=.75,B3=.25,space='clipped logit',epsilon=1e-6,recomputed_mean_fold_AUC=auc,physical_R21_bank='Deterministic recipe from the verified GB/B3 banks; no new OOF file written'))
    csv_save(OUT/'oof_inventory_verified.csv',rows);save(OUT/'existing_GB_prediction_parity.json',dict(passed=True,checks=parities,scope='Saved outer prediction.npy versus historical GB/B3 OOF, not a new model refit'));save(OUT/'incumbent_recipe_verification.json',references)
    text='# E25 — Final Ensemble Selection handoff only\n\nE24 closes without a verified original-data candidate. Do not reopen GPT or assume a source-derived feature passed evaluation. No E25 code has been implemented or executed.\n\n'
    text+='R21-01 remains the incumbent:75%GB+25%B3 clipped-logit EPS1e-6. Public0.95098 is user-reported; development mean-fold AUC was recomputed below. GB/B3 full-data bundles already exist; the existing R21 full-data inference/submission artifacts are preserved.\n\n'
    text+='| Model | Seed | Rows | Exact valid bank |\n|---|---:|---:|---|\n'
    text+='\n'.join(f"| {r['model_id']} | {r['seed']} | {r['rows']} | `{r['path']}` |" for r in rows)
    text+='\n\nR21 recipe verification: `'+json.dumps(references)+'`.\n\n'
    text+='E22 CNN has two complete self-trained OOF banks. R22-A/B frozen recipes may be replayed as existing candidates; preserve their small-gain and cap-convergence limitations. No CNN full-data refit is performed here. E23 GPT has **no full outer OOF**, only screening J predictions, and is ineligible for final ensemble mixing. E24 has no C24/OOF/R24 predictions and is ineligible.\n\n'
    text+='E21 R21-01..08 recipes remain mechanically replayable from verified source banks; replay eligibility does not mean selection/generalization approval. Respect original E21/E22 candidate selection and uncertainty caveats rather than conducting a new broad weight search. Final selection must compare only aligned same-row/same-fold self-generated OOF, preserve frozen weights and document selection bias.\n\n'
    text+='Refits: existing A1, B3 and GB full-data bundles are available according to saved bundle manifests, which must be revalidated if selected. A final recipe using CAT, TAB, X1 or E22 CNN needs an explicit approved full-data calibration/refit/inference plan because only development-fold checkpoints are established here. G5 is also the standalone GLM component in the existing GB bundle. No refit is required merely to retain the existing R21 incumbent. Before any new full-data run, pin selected recipe/budgets/rounds and verify encoder/model parity. No seed3407 use, Kaggle submission or E25 execution occurs in E24.\n'
    (OUT/'experiment25_handoff.md').write_text(text,encoding='utf8')
    return ['oof_inventory_verified.csv','existing_GB_prediction_parity.json','incumbent_recipe_verification.json','experiment25_handoff.md']
