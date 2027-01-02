# ad-yk-2027

VISION, Real-IAD, MPDD로 Qwen3-VL-8B-Instruct를 새로 학습하고 기존 MMAD 39,670문항에서 비교하는 절차는 [Multi-domain SFT 실행 안내](MULTIDOMAIN.md)에 있습니다.

완료된 Multi-domain SFT에서 GRPO 세 방법을 각각 학습하고 MMAD에서 비교하려면 [B300 한 장용 GRPO 실행 안내](MULTIDOMAIN.md#5-완료한-multi-domain-sft에서-세-가지-grpo-학습)를 따르세요.

Tianchi Fabric의 결함 박스로 Qwen3-VL-8B-Instruct를 학습한 뒤 MMAD 39,670문항에서 성능을 비교합니다. 기준 모델(Baseline) 하나와 학습한 어댑터 세 개를 같은 문항으로 평가합니다.

| 비교표의 모델·학습 방법 | 학습 내용 |
|---|---|
| Qwen3-VL-8B-Instruct (Baseline) | 공개 모델을 그대로 평가해 비교 기준을 잡습니다. |
| Tianchi SFT | 원단 이미지와 정상 참조 이미지를 보고 정답 선택지와 결함 박스를 출력하도록 지도 미세조정(SFT)합니다. |
| Tianchi SFT + GRPO | Tianchi SFT 체크포인트에서 일반 GRPO(Standard GRPO)를 시작합니다. 같은 문항에 답을 여러 개 생성하고 정답 여부와 출력 형식으로 채점합니다. 한 응답 안의 모든 토큰에 같은 상대 점수를 적용합니다. |
| Tianchi SFT + Evidence-Aware GRPO | 동일한 Tianchi SFT 체크포인트에서 별도로 시작합니다. 같은 방식으로 응답을 채점하되, 검증 모델이 각 박스 안에 결함이 보이는지 판정합니다. 그 판정에 따라 박스를 나타내는 토큰의 학습 신호를 조절합니다. |

두 GRPO(Group Relative Policy Optimization) 실험은 같은 Tianchi SFT 체크포인트에서 각각 시작합니다. 두 모델의 MMAD 평균을 비교하면 결함 박스를 따로 검증하는 방식이 이 실험에서 어떤 차이를 냈는지 알 수 있습니다. 이 비교는 RsEvi 논문의 실험 구성을 산업용 데이터에 적용한 것입니다. [RsEvi 논문 3.3절](https://aclanthology.org/2026.emnlp-main.2269.pdf#page=4) · [표 5](https://aclanthology.org/2026.emnlp-main.2269.pdf#page=8)

## 준비

기존 Tianchi SFT와 기본 Qwen의 전체 MMAD 평가를 마친 우분투 프로젝트에서 사용합니다. Python 3.10 가상환경 `.venv`와 GPU 한 장을 기준으로 합니다. 구현은 Transformers 4.57.3, PEFT 0.17.1, CUDA용 PyTorch, Accelerate, Pillow, pandas, tqdm을 사용합니다.

| 프로젝트 안의 경로 | 용도 |
|---|---|
| `.venv/bin/python`, `models/Qwen3-VL-8B-Instruct/` | 학습과 평가에 사용할 환경 및 기본 모델 |
| `data/tianchi-round2/`, `scripts/industrial_sft/prepare.py` | Tianchi Round 2 train2 원본과 기존 19/4/4 원단 분할 전처리기 |
| `runs/industrial-sft-*/data/{train,val,test}.jsonl` | 이전 실험과 이미지 분할 및 정답이 일치하는지 확인하는 기록 |
| `data/mmad/images/`, `data/mmad/official-20261022/mmad.json` | 전체 MMAD의 검사·정상 참조 이미지와 주석 |
| `scripts/mmad/evaluate_full_qwen.py` | 기본 모델 성능을 측정한 기존 평가기 |
| `runs/mmad-full-qwen3vl8b-1shot-v1/{answers.sqlite,scores.csv}` | 같은 평가기로 완료한 기본 모델의 결과와 실행 설정 |

위 두 기존 스크립트와 결과 파일은 실행할 프로젝트에서 준비해야 합니다. 데이터와 모델은 각 배포처에서 받을 수 있습니다. [MMAD](https://github.com/jam-cc/MMAD) · [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

## 우분투에서 실행

처음 실행할 때는 프로젝트 루트에서 저장소를 복제하고 세 어댑터를 순서대로 학습합니다.

```bash
git clone https://github.com/youn720lee/ad-yk-2027.git scripts/ad-yk-2027
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
P=scripts/ad-yk-2027/experiment.sh

bash "$P" prepare
bash "$P" sft
bash "$P" grpo
bash "$P" evidence-aware-grpo
```

`prepare`는 과거 Tianchi 실행 폴더가 하나면 자동으로 선택합니다. 여러 개가 있으면 출력된 목록에서 원하는 `train.jsonl`의 경로를 `TIANCHI_TRAIN_MANIFEST`로 지정한 후 다시 실행하세요. 저장소를 프로젝트 바깥에 복제한 경우 `AD_YK_PROJECT_ROOT`에 기존 프로젝트의 절대 경로를 지정합니다.

## MMAD 평가와 비교표

```bash
bash "$P" eval sft &&
  bash "$P" eval grpo &&
  bash "$P" eval evidence-aware-grpo &&
  bash "$P" compare
```

어댑터 평가를 시작할 때 평가기 파일의 SHA-256이 Baseline 평가 기록과 일치하는지 확인합니다. `compare`는 네 모델의 결과를 `runs/tianchi-rsevi-ablation-v1/comparison.csv`에 저장합니다. MMAD 평균은 일곱 과제 점수의 평균이고, 전체 정답률은 39,670문항 중 맞힌 비율입니다. 표에는 답을 판독할 수 없었던 문항 수도 표시합니다.

터미널의 `Baseline 대비 MMAD 평균 차이 (%p)`는 CSV에서 `MMAD Average Difference from Baseline (pp)`로 표기합니다. 해당 모델의 MMAD 평균에서 Baseline의 평균을 뺀 값입니다. 예를 들어 Baseline이 70.00%, 비교 모델이 72.00%라면 차이는 +2.00%p(퍼센트포인트)입니다. 음수이면 Baseline보다 점수가 낮습니다. 근거 검증의 효과를 볼 때는 **Tianchi SFT + Evidence-Aware GRPO의 MMAD 평균에서 Tianchi SFT + GRPO의 평균을 뺍니다**.

### 이전 버전에서 평가를 마친 경우

기존 학습이나 평가가 진행 중이면 완료될 때까지 기다려 주세요. 네 모델의 MMAD 평가가 모두 끝났다면 프로젝트 루트에서 아래 명령만 실행하면 됩니다. 기존 평가 결과를 읽어 새 이름으로 비교표를 다시 만듭니다.

```bash
git -C scripts/ad-yk-2027 pull --ff-only &&
  bash scripts/ad-yk-2027/experiment.sh compare
```

## 전체 실험을 한 번에 실행

사내 우분투 서버에서 전체 실험을 시작할 때는 프로젝트 루트에서 아래 한 줄을 실행합니다. 전처리부터 세 어댑터의 학습, MMAD 평가와 비교표 작성까지 단계가 바뀔 때마다 이름이 표시됩니다.

```bash
bash scripts/ad-yk-2027/experiment.sh run
```

`run`은 실험을 백그라운드에서 실행하고 터미널에 로그를 보여줍니다. 성공하면 `[완료]`와 `comparison.csv` 경로를, 오류가 나면 `[실패]`와 해당 단계 및 종료 코드를 표시합니다. 두 경우 모두 로그 보기가 자동으로 끝나고 프롬프트가 돌아옵니다. SSH 연결이 끊겨도 백그라운드 실험은 계속됩니다. 현재 터미널에서 직접 끝까지 실행할 때는 `bash scripts/ad-yk-2027/experiment.sh all`을 사용합니다.

다른 터미널이나 재접속한 세션에서는 프로젝트 루트에서 실행 상태를 확인합니다.

```bash
bash scripts/ad-yk-2027/experiment.sh status
```

`[진행 중]`이면 전체 실험 프로세스가 마지막으로 시작한 단계를 보여줍니다. `run`으로 시작한 작업은 로그 파일 경로와 마지막 기록 시각도 표시합니다. 프로세스가 종료 상태를 기록하기 전에 사라지면 `[중단 의심]`으로 표시합니다. 이전 버전의 실행은 기존 로그의 마지막 비교 결과와 CSV가 모두 있으면 `[완료 기록]`으로 표시합니다. 그 밖에는 `[상태 미확인]`으로 표시합니다.

## Tianchi 근거 박스 검증

`bash "$P" val evidence-aware-grpo`는 학습에서 제외한 원단 무늬 4개로 근거 박스를 검사합니다. 정답 박스와 IoU 0.5 이상 겹친 예측, 정상 원단에 박스를 표시한 비율, 출력 형식 오류를 집계합니다. 새로 실행하면 `runs/tianchi-rsevi-ablation-v1/validation/evidence-aware-grpo/metrics.json`에서 결과를 볼 수 있습니다. `baseline`, `sft`, `grpo`도 같은 명령으로 검사할 수 있습니다.

## 학습 세부 설정

두 GRPO 실험은 문항 순서와 난수 시드가 같고 각각 응답 2,048개로 학습합니다. 응답당 보상은 정답 여부(0.9)와 형식 준수 여부(0.1)로 계산합니다. Evidence-Aware GRPO에서는 고정된 Qwen3-VL-8B-Instruct가 모델이 그린 박스와 주변 이미지를 보고 결함이 있는지 판정합니다. 검증기가 결함을 확인한 박스에는 음의 학습 신호를 차단하고 결함이 없다고 판정한 박스에는 양의 신호를 차단합니다. 나머지 토큰에는 응답 전체의 상대 점수를 그대로 적용합니다.

## Cascaded-FlowGRPO에서 불량 위치와 외형을 함께 학습하기

B300 프로젝트 루트에서 아래 명령으로 Stage 1을 처음부터 학습하고, 그 결과로 Stage 2의 C1 → C2 → C3를 한 번 실행합니다. Exp D는 실행하지 않습니다.

```bash
source .venv/bin/activate && \
git -C scripts/ad-yk-2027 pull --ff-only origin main && \
python -u scripts/ad-yk-2027/flowreg_cd.py --retrain-delta --decode both
```

1. 기존 `runs/flowreg-v3/flow-L4-K24-FlowReg-Platonic-v5/run.json`의 학습 설정과 같은 train 5,180장, validation manifest를 확인합니다. 새 Stage 1에 기존 checkpoint 가중치를 불러오지 않습니다.
2. 새 `A/best_direct`에서 Cascaded GRPO를 180 Step 학습합니다. 매 rollout에서 해당 trajectory의 두 patch 분포와 focus gate를 Register와 함께 전달합니다. Replay와 KL 계산에는 각각 현재 정책과 고정한 정책으로 다시 계산한 값을 씁니다.
3. `C/best_direct`, `C/best_think`를 각각 MMAD Random 1-Shot 8,366장, 39,670문항으로 평가합니다. Step 0이 선택된 모드에는 Stage 2 update가 들어가지 않습니다. 두 모드의 문항과 정답, Normal Reference를 대조합니다.

결과는 `runs/flowreg-v3/patch-delta/`에 저장합니다. 점수는 `mmad/C-direct/scores.csv`와 `mmad/C-thinking/scores.csv`에서 확인하세요. 이전 `paired-scatter`의 같은 모드 기록이 있고 입력과 설정이 일치하면, 각 폴더의 `paired_vs_previous.json`에 3,000회 image bootstrap 결과도 저장합니다. 이 차이에는 `bottom center`의 3×3 label 수정도 포함됩니다.

### 기존 Step 100 checkpoint로 external validation 진단하기

B300 프로젝트 루트에서 아래 명령을 실행합니다. `runs/flowreg-v3/patch-delta/C/best_direct`가 Step 100인지 확인하고 학습 코드, Flow weights, validation manifest의 SHA-256을 당시 기록과 대조합니다. LoRA는 학습 당시 파일별 hash가 없어 현재 파일의 hash를 기록합니다. 검사만 하려면 마지막 명령에 `--check-only`를 붙이세요.

```bash
git -C scripts/ad-yk-2027 pull --ff-only origin main && \
.venv/bin/python -u -B scripts/ad-yk-2027/diagnose_external.py
```

1. 같은 Step 100에서 Direct와 Thinking으로 external validation 120장, 515문항을 각각 풉니다. `D-only`와 `T-only`는 각 방식만 맞힌 문항 수입니다.
2. C3의 noise 설정으로 문항당 4개씩 총 2,060개 응답을 새로 생성합니다. `Wrong+`는 마지막 보기를 구별할 수 있고 학습 신호가 있는 오답 중 양의 advantage를 받은 수입니다. `Net-`는 분석 대상 응답의 마지막 보기를 모두 확인한 그룹 중 정답 logit을 높이는 방향의 미분값 합이 음수인 그룹 수입니다. 두 항목은 마지막 token에 작용하는 신호를 보여 줍니다. 과거 학습 batch의 실제 gradient는 이 결과로 알 수 없습니다.
3. 터미널에 Task별 비교표와 저장 경로가 표시됩니다. `runs/flowreg-v3/patch-delta/diagnostics/step100-<UTC>.json`에 집계 결과를 저장합니다. 분모가 없는 비율은 `null`입니다. 재학습과 MMAD 평가는 실행하지 않으며 기존 checkpoint와 점수를 유지합니다.

### 연산과 검증

Flow의 Spatial attention을 Query에 한정해 정규화한 분포를 a, Normal Reference와 비교한 residual로 이를 조정한 분포를 p라고 둡니다. 기존 3×3 loss에서는 별도 분류기 대신 p가 각 영역에 할당한 확률을 씁니다. 경계 위의 patch는 겹친 면적에 비례해 나눕니다. Box와 영역 확률은 이 단계에서 계산합니다.

Layer 4에서 각 분포가 고른 부분이 Query 전체의 평균과 어떻게 다른지 읽습니다. 두 경우의 차이만 Qwen의 같은 위치에 한 번 더합니다. H는 Query 특징, u는 균일 분포, g는 기존 focus gate입니다.

```text
w(r) = (r − u) / ‖r‖₂
C(r) = w(r) [w(r)ᵀ H]
H′   = H + g [C(p) − C(a)]
```

두 분포가 같거나 비교할 정보가 없으면 이 연산은 H를 그대로 둡니다. Query 평균을 보존하며 text, Normal Reference, Register를 이 연산에서 바꾸지 않습니다. 추가 Box나 GT를 평가 입력으로 쓰지 않습니다. Direct validation의 `Patch` 행은 DL의 3×3 정확도, Box IoU, 두 분포의 total variation, fallback 비율을 보여줍니다. 이 지표는 checkpoint 선택에 쓰지 않습니다. 새 방식의 성능은 학습과 전체 평가를 마친 뒤 확인해야 합니다.

## 이전 실험 · Cascaded-FlowGRPO에서 위치별로 불량 유형 읽기

### B300에서 Stage 1 → Stage 2 → MMAD Direct·Thinking 실행

```bash
cd /group-volume/sdp-ai-vision/younkwan/sdp-ai-vision/emnlp2027 && \
source .venv/bin/activate && \
git -C scripts/ad-yk-2027 pull --ff-only origin main && \
python -u scripts/ad-yk-2027/flowreg_cd.py --retrain-paired --decode both
```

`--retrain-paired`는 위치와 외형을 읽는 Register를 한 쌍씩 연결한 모델을 학습합니다. 아래 순서로 한 모델만 학습하고 Exp D와 C–D 통계 비교는 건너뜁니다. 결과는 `runs/flowreg-v3/paired-scatter/`에 저장합니다.

1. **Stage 1**은 `runs/flowreg-v3/flow-L4-K24-FlowReg-Platonic-v5/run.json`에서 기존 설정을 읽고 train·validation 파일의 hash를 확인합니다. 처음 실행하면 Base Model부터 기존 5,180장으로 Flow Matching을 학습합니다. v5에 기록되지 않은 `workers`, `prefetch`, `micro_batch_images`, `max_micro_tokens`, `log_every`는 기존 trainer 기본값을 유지합니다. 원본 설정 파일을 옮겼으면 `--stage1-run 경로/run.json`으로 지정합니다.
2. **Stage 2**는 새 `A/best_direct`의 FlowReg와 LoRA에서 시작합니다. 기존 Cascaded GRPO의 C1 50, C2 50, C3 80 Step을 순차 학습하고 `C/`에 저장합니다. 같은 명령을 다시 실행하면 호환되는 실험의 체크포인트에서 재개하며 이미 끝난 학습은 건너뜁니다.
3. **평가**는 기존 validation으로 선택한 `C/best_direct`와 `C/best_think`를 각각 사용합니다. 선택한 Step이 다를 수 있으며 Step 0이면 경고를 출력합니다. MMAD Random 1-Shot에서 8,366장, 39,670문항을 두 번 평가하고 문항 ID·정답·Reference Image가 일치하는지 검사합니다. 결과는 `mmad/C-direct/scores.csv`와 `mmad/C-thinking/scores.csv`에 남습니다.

### 모델 변경 사항

Zoom 직전의 Spatial Register 8개가 각각 다른 patch 분포를 유지합니다. 각 Query patch에 대해 Normal Reference Image의 대응 특징을 뺀 벡터를 `r_i`, 위치별 attention을 `a_ki`, 가중평균을 `μ_k`로 둡니다. patch 하나를 빼고 나머지 가중치는 그대로 둔 채 평균을 다시 계산할 때 줄어드는 weighted scatter는 `a_ki / (1 − a_ki) × ‖r_i − μ_k‖²`입니다.

8개 행의 점수를 합쳐 하나의 Heatmap과 Box를 만듭니다. 각 행을 따로 정규화한 분포는 첫 Zoom block에서 같은 번호의 Morphology Register에 전달합니다. 유효한 점수가 없는 행에서는 기존 attention을 유지합니다. 이 연산은 Stage 1의 `--paired-scatter`로 켜며 GRPO와 평가에서는 checkpoint 설정을 따릅니다. 학습 데이터, loss, reward와 평가 방식은 그대로입니다.

## 이전 실험 · Cascaded-FlowGRPO의 Patch Contribution

Query Image의 각 patch에서 Normal Reference Image와 대응하는 특징을 뺍니다. 이 차이에 Zoom 직전 Spatial Register의 attention을 곱한 값을 `z_i`라고 하면 전체 차이는 `d = sum(z_i)`입니다. 각 patch를 계산에서 하나씩 뺐을 때 `d`의 제곱 길이가 얼마나 줄어드는지 구합니다.

```text
score_i = max(0, ||d||² − ||d − z_i||²) = max(0, z_i · (2d − z_i))
```

양수인 점수를 정규화한 Heatmap으로 Box의 중심과 폭을 구합니다. 첫 Zoom block에서는 같은 분포로 Morphology Register가 읽을 Query 특징을 조절합니다. 이때 기존 focus gate를 쓰고 Reference Image에 준 가중치는 유지합니다. 양수인 점수가 없으면 Spatial Attention으로 Box를 구하고 Morphology 가중치는 그대로 둡니다. Heatmap은 국소 특징 차이에 대한 기여도를 보여 줍니다. 최종 답에 미친 인과 효과나 GT Mask와의 일치율은 별도로 검증해야 합니다.

### B300에서 Stage 1 재학습부터 MMAD 평가까지

```bash
cd /group-volume/sdp-ai-vision/younkwan/sdp-ai-vision/emnlp2027 && \
source .venv/bin/activate && \
git -C scripts/ad-yk-2027 pull --ff-only origin main && \
python -u scripts/ad-yk-2027/flowreg_cd.py --retrain-patch --decode both
```

1. 기존 `runs/flowreg-v3/flow-L4-K24-FlowReg-Platonic-v5/run.json`에서 학습 설정을 읽고 train·validation 파일의 hash를 확인합니다. 새 Stage 1은 Base Model부터 시작합니다. v5 기록에 없는 `workers`, `prefetch`, `micro_batch_images`, `max_micro_tokens`, `log_every`에는 기존 trainer 기본값을 씁니다. 원본 기록을 옮겼으면 `--stage1-run 경로/run.json`으로 지정합니다.
2. 새 결과는 `runs/flowreg-v3/patch-contribution/` 아래에 저장합니다. Exp C와 D 모두 새 `A/best_direct`의 FlowReg와 LoRA를 불러옵니다. C는 Cascaded-FlowGRPO로 50 + 50 + 80 Step, D는 Mixed GRPO로 180 Step 학습합니다. 기존 5,180장만 사용합니다. 두 실험 모두 Patch Contribution을 사용하며 이전 Shared Defect Evidence는 끕니다.
3. MMAD Random 1-Shot에서 각 실험의 `best_direct`와 `best_think`를 8,366장, 39,670문항씩 평가합니다. 기존 validation 기준에 따라 Step 0도 선택될 수 있습니다. Stage 1의 Step 0은 FlowReg 학습 전이고, C나 D의 Step 0은 Stage 1에서 선택한 가중치에 GRPO를 적용하기 전입니다.
4. `mmad/{C,D}-{direct,thinking}/scores.csv`에 점수를 저장합니다. 같은 문항과 정답인지 확인한 뒤 3,000회 paired bootstrap 결과를 `mmad/paired-direct.txt`와 `mmad/paired-thinking.txt`에 기록합니다. MMAD의 DL 점수는 위치를 묻는 객관식 문항의 정답률입니다.

평가가 끝나면 `python -u scripts/ad-yk-2027/build_flowgrpo_demo.py --patch-contribution`으로 Exp C Direct의 Box와 Heatmap을 확인할 수 있습니다. 데모는 Step 0을 제외하고 기존 GT 조건을 통과한 예시만 보여 줍니다. 전체 평가의 localization 성능을 대표하지 않습니다.

## Cascaded-FlowGRPO의 Shared Defect Evidence

### B300에서 Exp C의 응답과 불량 위치를 검증하고 시연용 HTML 만들기

MMAD Random 1-Shot의 `C-direct` 평가가 끝난 뒤 B300에서 실행합니다. 추론에 쓸 GPU와 같은 평가의 `best_direct` checkpoint, VisA 이미지와 GT Mask가 필요합니다.

```bash
cd /group-volume/sdp-ai-vision/younkwan/sdp-ai-vision/emnlp2027 && \
git -C scripts/ad-yk-2027 pull --ff-only origin main && \
.venv/bin/python -B -u scripts/ad-yk-2027/build_flowgrpo_demo.py
```

마지막 줄의 `HTML:` 뒤에 표시된 파일 하나를 사내 PC로 옮겨 브라우저에서 여세요. 기본 파일명은 `Cascaded-FlowGRPO_ExpC_GT.html`입니다. 이전 버전의 HTML에는 GT 검증 정보가 없어 B300에서 새로 만들어야 합니다.

- 입력 화면에는 실제 양품(Reference Image), 검사품(Query Image), 질문과 보기가 나옵니다. 두 사진은 원본 그대로입니다.
- 출력 화면에는 평가 기록에 저장된 응답과 그에 해당하는 보기가 나옵니다. 불량 사진에서는 **BBox**, **Heatmap**, **GT Mask**를 각각 켜거나 겹쳐 볼 수 있습니다. 사진을 누르면 확대됩니다.
- 노란 BBox는 모델의 Spatial Head가 자세히 살펴보도록 선택한 영역입니다. Heatmap은 Layer 0에서 얻은 Query 패치별 특징 차이입니다. 붉은색일수록 그 사진에서 차이가 큽니다. 초록색 GT Mask는 데이터셋에 표시된 실제 불량 영역입니다. 정상 사진(OC, OA와 일부 AD)에서는 Heatmap만 볼 수 있습니다.
- **실제 입력과 출력 보기**에서 영어 원문과 응답 기록, 불량 사진의 BBox 좌표와 GT 포함 픽셀 수를 확인할 수 있습니다. **자동 시연**은 7초마다 다음 Task로 넘어갑니다.

#### 시연 사례를 고르는 기준

`runs/flowreg-v3/shared-evidence/<ID>/mmad/C-direct/`의 평가 기록과 `C/checkpoint_provenance.json`을 대조합니다. Step 0에서 평가했거나 checkpoint가 일치하지 않는 실행은 제외합니다. 공식 정답과 저장된 응답이 일치한 VisA 문항을 같은 checkpoint로 다시 추론해 같은 응답과 Heatmap을 얻은 경우만 사용합니다.

AD·DL·DC·DD·DA의 불량 사진은 아래 세 조건을 모두 충족해야 합니다.

1. Spatial Head의 focus gate가 0.5 이상이고, 예측 BBox와 GT Mask의 모든 불량 픽셀을 감싼 최소 사각형의 IoU가 0.50 이상입니다.
2. 예측 BBox 안에 GT Mask 불량 픽셀의 80% 이상이 들어갑니다. 불량 영역이 여러 개면 모두 합쳐 계산합니다.
3. 화면 표시용으로 값을 반올림하기 전 Heatmap 최고점 패치의 중심이 GT Mask의 불량 픽셀과 예측 BBox 안에 모두 있습니다. Heatmap 전체의 Segmentation 정확도를 측정하는 기준은 아닙니다.

GT Mask는 시연 사례를 고르고 결과를 비교하는 데만 씁니다. 모델 입력이나 BBox 보정에는 쓰지 않습니다. Training Protocol, Evaluation Protocol, 39,670문항의 공식 점수는 그대로 유지합니다. 선별한 사례로 전체 정확도를 추정할 수 없습니다.

Task마다 최대 두 문항을 고릅니다. 서로 다른 제품을 우선 배정하고 양품과 검사품 사진을 재사용하지 않습니다. 탈락한 문항이 많으면 GPU 실행 시간이 길어질 수 있습니다. 7개 Task 중 하나라도 조건을 만족하는 사례가 없으면 기준을 유지하고 새 HTML을 저장하지 않습니다.

- `--check-masks`로 GPU 추론 전에 GT Mask 경로만 확인할 수 있습니다. 기본 경로는 `data/mmad/images/VisA/<제품>/ground_truth/bad/<번호>.png`입니다.
- 원본 VisA를 따로 보관한다면 `--gt-root /path/to/VisA`를 붙입니다. 그 아래 `<제품>/Data/Masks/Anomaly/<번호>.png`에서도 찾습니다. 실제 선별 시 해상도가 다르거나 비어 있는 Mask는 제외합니다.
- 유효한 실행이 여러 개면 `--run <ID>`를 붙이세요. ID는 Stage 1 가중치 SHA-256의 첫 12자리입니다. `--per-task 1`은 Task별로 한 문항씩만 찾습니다.

### B300에서 Exp C와 Exp D를 연속 실행하기

프로젝트 루트에서 아래 명령을 실행합니다. 두 실험 모두 같은 Stage 1 `best_direct`에서 시작하고 Shared Defect Evidence를 켭니다. Exp C와 Exp D를 차례로 학습한 뒤 각 모델을 MMAD Random 1-Shot 39,670문항으로 평가합니다.

```bash
source .venv/bin/activate && \
git -C scripts/ad-yk-2027 pull --ff-only origin main && \
python -u scripts/ad-yk-2027/flowreg_cd.py --decode direct
```

실행기는 `runs/flowreg-v3/*/best_direct`에서 데이터와 모델 설정이 맞고 학습이 끝난 Stage 1을 찾습니다. 후보가 여러 개면 마지막 명령에 `--stage1 runs/flowreg-v3/<Stage-1-폴더>/best_direct`를 추가하세요. 기존 모델에 Spatial Head가 없으면 이 연산을 적용할 수 없습니다.

`--decode direct`는 `best_direct`, `--decode thinking`은 `best_think`를 평가합니다. `--decode both`는 두 결과를 별도로 기록합니다. 검증에서 Step 0이 선택되면 경고를 출력합니다. 이 경우 선택된 가중치에는 GRPO 업데이트가 없습니다.

출력은 `runs/flowreg-v3/shared-evidence/<Stage-1-가중치-hash-앞-12자리>/` 아래에 저장합니다. `C/`와 `D/`에는 학습 결과가 남고 `mmad/`에는 각 평가의 `scores.csv`, `answers.sqlite`와 Exp C − Exp D의 3,000회 paired bootstrap 결과가 저장됩니다.

### 개별 실험 설정

Stage 2에서 `--shared-defect-evidence`를 켜면 Spatial과 Morphology가 Global보다 더 주목한 Query Image 영역에 가중치를 더 줍니다. 각 velocity 계산에서 첫 번째 Zoom block의 visual cross-attention에만 적용합니다. 두 그룹의 일치도는 Zoom bias를 더하기 전에 계산합니다. 이 연산은 각 Register의 Query 가중치 합과 Reference Image 가중치를 유지합니다. 학습할 파라미터는 늘지 않습니다.

Stage 1의 기존 FlowReg checkpoint를 그대로 사용합니다. `flowreg_config.json`에서 `mode=flow`, `num_registers=24`, `platonic_subspaces=true`, `num_blocks>=2`여야 합니다. 원래 checkpoint에 새 옵션이 없으면 기본값은 꺼짐입니다.

1. 기존 Exp C 명령에 `--shared-defect-evidence`를 추가하고 새 `--out`을 지정합니다. 아래는 기본 preset을 쓰는 예시입니다. 기존 명령에 별도 옵션이 있다면 유지하세요.

```bash
python -u scripts/ad-yk-2027/flowreg_grpo.py \
  --cascade-rl --shared-defect-evidence \
  --init-ckpt runs/flowreg-v3/flow-L4-K24-GroundedFlow-LoRA16/best_direct \
  --data-dir runs/flowreg-v3/data \
  --out runs/flowreg-v3/exp-c-shared-evidence
```

2. Step 0부터 학습 모델과 KL 계산용 Reference Policy에 같은 연산을 적용합니다. 저장된 checkpoint의 `flowreg_config.json`에서 `"shared_defect_evidence": true`를 확인할 수 있습니다. 같은 실험을 재개할 때는 같은 코드와 명령을 사용하세요. 기존 실행 폴더는 코드 hash가 달라져 새 코드로 재개할 수 없습니다.
3. MMAD Random 1-Shot 평가에서는 기존 checkpoint 선택 기준과 decoding 설정을 유지하고 `--flowreg`와 `--out` 경로만 바꿉니다. 평가기가 checkpoint에서 설정을 읽습니다. 연산의 효과는 같은 Stage 1에서 시작한 Exp C의 OFF와 ON으로 비교합니다. Exp D에서도 같은 비교가 필요하면 기존 `--mixed-rl` 명령에 동일한 옵션을 추가하고 별도 폴더를 사용합니다.

저장소 루트에서 `python -m unittest tests.test_flowreg_shared_evidence tests.test_flowreg_grpo`로 합성 입력과 mock 모델을 검사할 수 있습니다. DC와 DL 개선 여부는 MMAD 39,670문항에서 따로 확인해야 합니다. AD, DD, DA, OA, OC의 변화도 각각 보고합니다.
