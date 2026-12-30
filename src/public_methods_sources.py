"""Read public notebook JSON as data. This module never executes source cells."""
import ast,json,re
from pathlib import Path
from src.common import sha256

PUBLIC_FILES={
    'A':('credit-card-fraud-lb-0-9542-shallow-tree-stack.ipynb','https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9524-shallow-tree-stack'),
    'B':('s6e11-part-12-wide-stack-2nd-lm-lb-0-95298.ipynb','https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298')}


def parse_notebook(path):
    raw=json.loads(Path(path).read_text(encoding='utf-8'))
    assert isinstance(raw.get('cells'),list),'Invalid notebook JSON'
    cells=[]
    for i,c in enumerate(raw['cells']):
        source=c.get('source','');source=''.join(source) if isinstance(source,list) else source
        kind=c['cell_type'];assert kind in ['code','markdown','raw']
        record=dict(cell_index=i,cell_type=kind,source=source,functions=[],imports=[],literal_hyperparameters=[],input_paths=[],outputs=[])
        if kind=='code':
            clean='\n'.join('' if l.lstrip().startswith(('%','!')) else l for l in source.splitlines())
            try:
                tree=ast.parse(clean)
                for node in ast.walk(tree):
                    if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):record['functions'].append(dict(name=node.name,line=node.lineno,source=ast.get_source_segment(clean,node)))
                    if isinstance(node,(ast.Import,ast.ImportFrom)):record['imports'].append(ast.get_source_segment(clean,node))
                    if isinstance(node,ast.Call):
                        for kw in node.keywords:
                            if kw.arg:
                                try:value=ast.literal_eval(kw.value)
                                except (ValueError,TypeError,RecursionError):continue
                                if isinstance(value,(str,int,float,bool,type(None),list,dict,tuple)):
                                    record['literal_hyperparameters'].append(dict(line=node.lineno,key=kw.arg,value=value))
            except SyntaxError as exc:record['parse_note']=f'AST parse unavailable; raw source retained: {exc.msg}'
            record['input_paths']=re.findall(r"['\"]([^'\"\n]*(?:/kaggle/input|\.npy|\.npz|\.csv|\.json|\.pt|\.cbm)[^'\"\n]*)['\"]",source)
        for output in c.get('outputs',[]):
            text=output.get('text') or output.get('data',{}).get('text/plain') or output.get('data',{}).get('text/html') or ''
            text=''.join(text) if isinstance(text,list) else text
            record['outputs'].append(dict(output_type=output.get('output_type'),text=text,image_present=any(k.startswith('image/') for k in output.get('data',{}))))
        cells.append(record)
    return dict(path=str(Path(path).resolve()),sha256=sha256(path),cell_count=len(cells),cells=cells,source_executed=False)


def discover_sources(root,extra=()):
    locations=[root/'references/public_s6e11',root/'references',Path.home()/'Downloads',*map(Path,extra)]
    found={}
    for name,(filename,url) in PUBLIC_FILES.items():
        hits=[p/filename for p in locations if (p/filename).is_file()]
        found[name]=dict(path=str(hits[0].resolve()) if hits else None,url=url,status='available' if hits else 'public_source_missing',searched=[str(p/filename) for p in locations])
    return found


def method_registry(parsed):
    rows=[]
    def add(id_,source,indices,marker,title,formula,params,local,difference,**details):
        nb=parsed.get(source);valid=bool(nb and all(i<len(nb['cells']) for i in indices) and any(marker in nb['cells'][i]['source'] for i in indices))
        rows.append(dict(technique_id=id_,source_notebook=source,source_cell_indices=json.dumps(indices),
            code_cell_indices=json.dumps([i for i in indices if nb and i<len(nb['cells']) and nb['cells'][i]['cell_type']=='code']),
            markdown_cell_indices=json.dumps([i for i in indices if nb and i<len(nb['cells']) and nb['cells'][i]['cell_type']=='markdown']),title=title,
            source_status='code_verified' if valid else 'source_not_verified',hypothesis=details.pop('hypothesis','Representation hoặc complementary ranking có thể bổ sung A1; cần matched local ablation.'),
            formula=formula,hyperparameters=params,input_representation=details.pop('input','Original24 và các keys/TE nêu trong formula'),
            objective=details.pop('objective','Binary logloss; selection/reporting ROC-AUC'),
            provenance=details.pop('provenance','Notebook author; attribution trực tiếp trong các source cells'),
            leakage_boundaries=details.pop('leakage','TE trong permitted training partition; source outer early stopping không trùng local nested round selection.'),
            oof_generation=details.pop('oof','5-fold stratified seed42 của tác giả, khác local3fold seed42/2026.'),
            test_inference=details.pop('inference','Fold average hoặc full refit theo driver; không chạy trong E16.'),
            reported_cv_auc=details.pop('cv','NR — không tự gán score của stack cho thành phần'),reported_public_auc=details.pop('public','NR'),
            negative_ablations=details.pop('negative','Không có matched numeric effect được gán cho technique này.'),
            compute=details.pop('compute','CPU sparse/TE khả thi dự kiến; cần resource probe, không đo training trong E16.'),
            dependencies=details.pop('dependencies','numpy,pandas,scikit-learn,LightGBM'),directly_implemented=details.pop('direct',True),
            external_prediction_assets=details.pop('external',False),existing_status=local,difference_from_E00_E15=difference,
            self_reproduction=details.pop('feasible','Feasible theo spec riêng; không tự triển khai E17/E18 ở đây.'),**details))
    add('PV_A','A',[18,43],'def p3_te','Exact per-value TE',
        'rate=(sum_y+m*prior)/(count+m); A18 exact string factorization, sklearn TargetEncoder smooth=auto; A43 native float/category keys m20.',
        'inner5 seed0; A18 includes45 fixed pairs among TOP10', 'partially_implemented','A1 chỉ18 digit TE; E4B frequency khác supervised exact-value mapping.',
        leakage='A18 factorization trên train+test unlabeled; A43 prior=mean(outer training) còn dùng nhãn inner-held rows qua prior; local giữ complement-only prior.')
    add('PV_B','B',[10,12],'def add_te','Per-value TE cho24 variables',
        '(sum_y+20*prior)/(count+20), exact native numeric key; categorical string.',
        'inner5 seed0, LGB4 leaves/cap20000/lr.03/ES300', 'new_implementation_candidate','E15 LR/XGB chỉ24 raw, không phải PV24.',
        input='24 native exact-value groups; B49 reports median account_balance value support3rows. Full-refit100% vsfold80% changes support/noise. Not a local measurement; E17 must record cardinality/duplicates/unseen byI/J,T/V/fulltrain/test.',
        leakage='add_te crossfit counts nhưng prior=ya.mean() được tính trước inner splits. Local E17 sửa sang complement-only prior; không copy boundary này.')
    add('DIGIT','B',[38,40],'def digit_frame','Digit hierarchy và leading-length keys',
        'cents=rint(100x)%100; int=floor(x); ten=floor(x/10); dec=floor(10x+1e-6); L1=10*len(str(floor x))+first_digit; L2=100*len+first2.',
        'm20 hoặc separate s100 view;6 source floats', 'partially_implemented','int/dec/cents trùng A1; ten=floor(x/10) KHÁC A1 tenths=floor(10x); leading-length mới. E14 modulo/crosses không tái đề xuất.',
        negative='B37 source fold0: PV baseline.94746→all digit levels.94978→leading.94988; không gán gain này cho local. B56 parent-shrink hierarchy−.0003/fold0; independent multiscale keys khác parent smoothing. B46 modulo/crossdigit negatives.',
        leakage='Key mapping label-free nhưng source builds keys on global full=train+test. Leading digit code giả định nonnegative; local sign/zero semantics phải freeze riêng.')
    add('JOINT_GLM','B',[14,53],'def key_onehot','Joint numerical/digit one-hot GLM',
        'CSR concat(z numerics,flags,OHE cats,spline(z),OHE exact numeric +digit keys, standardized logit(TE)).',
        'C=.01,max_iter3000,tol1e-6; OHE min_frequency5; spline8knots degree3', 'new_implementation_candidate','E15 LR standardized54 inputs, không phải joint high-cardinality numerical OHE/logit-TE.',
        leakage='Source design/KO fit train+test unlabeled globally; local train-only vocab/scaler/splines. TE-stat scope cần refit trong mỗi nested training population.',
        negative='B52 joint-OHE improves older spline/TE GLM, but B61/69 plain TE-logit GLM is stronger: 5fold.95041 vsjointOHK.94991 vsold.94879. Adding jointOHK toplain costs.0002–.0026 onfold0; not initial E18 choice.',
        compute='Sparse LBFGS khả thi cần matrix probe; không dùng dense newton-cholesky Hessian cho high-cardinality OHE.')
    add('GLM_A','A',[41,45],'def joint_glm_logits','Joint GLM và XGBoost base_margin',
        'z=GLM(design); f=z+XGB correction; predict(...base_margin=z,output_margin=True).',
        'joint GLM C.01,max_iter3000,tol1e-6; XGBdepth2/lr.02/cap20000/ES300', 'new_implementation_candidate','A1 chưa có learned additive offset; E15 LR standalone không offsetboost.',
        leakage='GLM za in-sample on booster training rows; no full GLM cross-fitting. Outer early stopping dùngV; local sẽ nested I/J + GLM CF.')
    add('GLM_B','B',[74],'def bmargin','GLM-initialized LightGBM',
        'fit(init_score=z_train,eval_init_score=z_valid); inference raw=z(x)+booster.predict(x,raw_score=True); p=sigmoid(raw).',
        'default lr.02,leaves4,leaf100,subsample.8,colsample.5,lambda1,bin255,cap20000,ES300; GLM dense C.3,newton-cholesky; optional OHK LBFGS.',
        'new_implementation_candidate','Chưa triển khai; E18 phải tạo strict CF base logits và lưu GLM riêng.',
        provenance='B74 embedded gboost.py ghi rõ feature/encoding code từ megayak v7 (Apache2.0), driver của goodpjw2008.',
        leakage='GLM train margins in-sample. B74 G-test selects JOINT keys using all y before outer CV (selection leakage); count/vocab use train+test. Không gọi strict nested. Local keys fixed trước scores, all statistics train-only.',
        cv='B76 source-reported seed0/42: GLM0.95047 → boost0.95137; five seeds boost0.95136–0.95148, rank bag0.95151.',
        public='B76 boost five-seed refit0.95154 (reported; not local result).',
        negative='B56 earlier GLMinit/GLM-as-feature.94950/.94921 onfold0 belowplainLGB; laterB74/76 improvedGLM offsets differ in representation. B76 XGBoffset rankcorr.998 addsnothing; B102 pseudo-labelTE negative2folds.',
        inference='LGB predictions omit external GLM offset: explicitly add z once in raw-score space. XGB accepts base_margin at inference. Full refit factor NF/(NF-1).')
    add('GEN_POOL','B',[74],'def gen_encode','Cross-column hierarchical token pooling',
        'pool=(sum_field frauds+m0*prior)/(sum_field count+m0); h_field=(s_field+m1*pool)/(n_field+m1); Markov conditional=(s+m2*field_parent)/(n+m2).',
        'm0=50,m1=2000,m2=200; GPT2 tokenizer keys first/second/last/count; literal decimal strings',
        'mentioned_only','DR2 hierarchy khái niệm; E14 crossed/modulo khác cross-field pooling. DR3 source chưa đọc.',
        dependencies='tokenizers + public gpt2-tokenizer.json,sklearn',provenance='B74 credited megayak; tokenizer asset required, not LM model predictions.',
        leakage='gen_fold complement prior đúng theo inner-i; JOINT global G-selection vẫn là vấn đề riêng.',feasible='Source-backed reserve, không đưa vào E17 initial3variants để tránh dependency/representation expansion.')
    add('ORIG','A',[18],'orig_path','Original-data lookup',
        'Per-value original-dataset target rates m20 + prediction from original-only LightGBM300 trees.',
        'LGB300/lr.05/leaves31; original20k rows', 'mentioned_only','Project gap audit provenance đã nghiên cứu; chưa tự train model trên external data.',
        input='Original external dataset plus competition features',external=False,feasible='Không triển khai trong E16/E17/E18 initial specs; cần external-data decision riêng.',
        leakage='Không nhãn competitionV được dùng; original dataset provenance/licensing và overlap vẫn cần audit riêng.')
    add('STACK_A','A',[57,61,64],'LogisticRegression','Rank/logit regularized stacking',
        'Average-tie ranks → clipped rank-logit → penalized LR; signed coefficients allowed. Multiple public/own banks.',
        'A57 LR C.05/max_iter1000, HC30; A61 wide LR C.01/max_iter3000/tol1e-6, metaseeds7/8/9.',
        'partially_implemented','E12/13 chỉfixed50/50 probability blends; DR3 đề xuấtbounded transforms chưa đo.',
        provenance='Meta stack của Alex; base pool gồm own-trained code/cached own assets VÀ borrowed public prediction banks.',external=True,
        cv='Không coi global-OOF meta-CV là fully nested; cell61 summary và saved outputs lưu nguyên trong extraction.',public='A0 submission.csv0.95260; A0 submission_s417_wide10.csv0.95417 =90% borrowed file+10% stack.',
        leakage='Reused base global OOF + data/member selection + outer early stopping; no strict full nesting. Rank-perfold pooling chỉscale diagnostic.',
        direct=True,feasible='Tự dựng bounded local blends được; không dùng bất kỳ public prediction asset làm member.')
    add('STACK_B','B',[29,79,80,109,113],'def hill_climb','Hill climbing và wide stack',
        'Greedy rank-count weights(max60); regularized LR on clipped rank-logits(C.01); finalPart12=.7wide201+.3Part9.',
        'near-duplicate Spearman>=.99995; Part6 gate within.004best; Part11 within.008; B79Newton2000/tol1e-10; B87Newton200/tol1e-8.',
        'partially_implemented','E16 chỉ20 common+8extended predefined recipes, không optimize sourcewidepool.',
        external=True,provenance='Own meta-learner, many borrowed OOF/test banks; Part11/12 wide stacks computed offline and LOADED in109/113.',
        direct='Part2/6 stack functions present; 201-member Part12 training not implemented in these loader cells.',
        cv='B111 wide+LM0.952565, final blend0.952522, source-reported reused-base-OOF meta CV.',public='B111 Part12 0.95298 reported; not own local performance.',
        negative='B93 probit/C changes/hill+stack negative on fixed65 members; B94 public-picked.5 mix loses CV vs.75. B110 corrects overstatement about10fold.',
        leakage='Cells80/87 call meta-fold evaluation nested, but base global OOF and global member-selection are reused: not fully nested.',
        feasible='Bounded self-generated OOF blend diagnostic feasible; direct borrowed-bank reproduction disallowed for final.')
    add('LM','B',[86,87,111,113],'lm_oof','Target-first language models',
        'Target-first row likelihood / class log odds per external model; exact full serialization/training hyperparameters NOT present in loader cells.',
        'NR for full architecture/token training; B111 learned single token per column described.',
        'source_not_verified','DR3 title/reference leads now confirmed as borrowed assets, not training code in these two notebooks.',
        dependencies='External GPT2/custom LM source + GPU; pretrained decision separate',external=True,direct=False,
        provenance='masayakawamata GPT2(B87) and megayak target-first LM(B111/113); distinct authored models.',
        cv='B111 megayak LM0.95043 source-reported; marginal wide-stack gain0.000061 not attributed as independently confirmed.',
        compute='GPU feasibility/training from scratch NR without upstream source; no model weights downloaded or trained.',
        feasible='Research notes only. Full implementation and pretrained-policy decision missing, not E17/E18.')
    add('CNN','A',[50,51],'V21_NPZ_BANKS','Shared digit CNN',
        'Shared filters on digit strings described; exact architecture/objective/serialization absent from this asset-loading notebook.',
        'NR; A51 loads NPZ ids_train/ids_test/oof/test', 'source_not_verified','Không phải TabM PLE; DR3 chỉlead, không self-trained local CNN.',
        dependencies='External queyrusi source, GPU framework',external=True,direct=False,cv='B103 source-reported OOF0.94974; rankcorr.973 vsGLMboost/.966 vsGPT2.',
        provenance='queyrusi; references/public assets only',compute='VRAM/runtime unknown until upstream source audit; no CNN training.',feasible='Research notes only; do not invent architecture or runtime.')
    add('TOKEN_A','A',[76],'def gpt2_digit_tokens','GPT2 digit BPE keys không cần LM weights',
        'Floor(x+1e-9) integer as Ġ+digits, fixed digitBPE merge ranks; firsttoken/secondtoken/secondtoken+cents for balance andamount;6 extra target encodings.',
        'TargetEncoder smooth20/cv5/seed0; parent digit_features; LGB4leaves/lr.03/cap20000/ES300',
        'new_implementation_candidate','Không giống A1 decimal keys hoặc E14modulo; không phải pretrained language-model prediction.',
        provenance='A76 ghi idea azizdzhon; purePython digit-only merge table, training function lgbm_bpe_tokens củaAlex.',
        dependencies='numpy,pandas,sklearn TargetEncoder,LightGBM; no LM weights',
        cv='A76 savedoutput: tokenmember.94959,parent.94951,+.000076; wide stack mean gain.0000012 acrossmetaseeds7/8/9, below.00005 authorbar.',
        negative='A76 stackertoken coefficient−.045 vsparent+.055, belowbar; source submission.csv unchanged. B56/63 token-key variants negative elsewhere; not general proof tokens always fail.',
        feasible='Low-priority source-backed reserve only; không tự mở fourth representation trong E17 initialbudget.')
    add('RESIDUAL_MLP','B',[74,85,87],'class MLPRes','GLM residual MLP',
        'f(x)=z_GLM(x)+MLP(signed_log_standardize(raw+TE+counts)); BCEWithLogits(f,y).',
        'B74default256-256,SiLU,drop.2,AdamWlr1e-3/WD1e-4,bs4096,max40epoch,patience3. B85retained512-512/drop.4/lr2e-4 and128-128/drop.3/lr3e-4,bags5.',
        'new_implementation_candidate','Khác TabM-mini+PLE/42features trongE13. Không đồng nhất familyname vớimatchedarchitecture.',
        provenance='B74 driver và MLPRes code present; B87 loads own offline residualMLP bags.',
        external=True,direct=True,cv='B85 bags0.95122; marginal stack gain+0.000044 source-reported, not fullynested independent confirmation.',
        compute='Source reports2min/GPU/seed; local runtime/VRAM NR, không lấy sốsource làm measurement máy này.',
        dependencies='PyTorch + GLM/TE; sourcecode fits GPU model, NOT executed.',feasible='Researchreserve only; no new neural architecture trained inE16.')
    add('SHALLOW','A',[22],'def lgbm_shallow','Shallow trees',
        'Tiny additive/interacting trees on raw/encoded views.',
        'A22LGB4leaves,.05,cap20000; localS2depth2/leaves4 differs otherparams.',
        'already_implemented','E4A/E10A1/E12CB/E15XGB already cover shallow learners; publicfeatures/budgets differ.',
        negative='A78 source deep63leaves.94701 vs4leaves.94838; not a matched effect against ourlocalS2.')
    add('KNN','A',[37],'def knn_rate','kNN risk as extra view',
        '(sum100nearest neighbor labels+10*prior)/110 on standardized numericdistance.',
        'k100,torch.cdist,chunk1024', 'previously_negative','E15 deliberatelyexcluded duefullscale inference/memorycost; no re-proposal as highpriority.',
        cv='A78 source-reported.89930,stackcoefficient−.018.',negative='Source negative, not a newly measured localKNN result.',compute='Full440kqueries×560kreferences/fold; laptopnotpriority.',dependencies='PyTorch',feasible='Do not train inE16/E17/E18 initialspecs.')
    add('PLAIN_GLM','B',[61,62,69],'def plain_design','Plain GLM trên TE logits và raw columns',
        'CSR concat(StandardScaler(log1p selectedrawnumeric),flags,OHEcats,StandardScaler(logit(crossfittedTE))). No splines or numerical-valueOHE.',
        'C=.3,max_iter3000,tol1e-6,LBFGS via run_glm; source TE smoothing50,leading/digit keys.',
        'new_implementation_candidate','E15 LR raw54inputs không có logitTE block. Strong low-memory component/control forE18.',
        cv='B61 5fold plainm20.95041 vsjointOHK.94991; plainm50 bag3.95051. Fold0 plainm20.94962,m50.94976.',
        negative='B66 plainGLM replacement improvedCV but Public.95136 vsreference.95154; source cannot settle CV/testdisagreement. Do not promise Public gain.',
        leakage='Source unsupervised design globallytrain+test and add_teouterprior; local train-only +complementprior +nestedGLMoffsets required.',
        compute='Small sparse/dense GLM feasible expected; no numerical-OHE Hessian; training measurements only futureE18.')
    return rows
