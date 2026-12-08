# Multi-domain SFT와 MMAD 평가

VISION, Real-IAD, MPDD에서 학습한 Qwen3-VL-8B-Instruct를 같은 우분투 프로젝트에서 완료한 Qwen Baseline과 비교합니다. 이전 Tianchi SFT 결과가 있으면 비교표에 함께 표시합니다. 이 실행은 SFT 한 단계만 학습합니다.

## 1. 서버 환경과 접근 권한

기존 프로젝트 루트에서 실행하세요. B300 한 장, Python 3.10, 기존 `.venv`, 로컬 `models/Qwen3-VL-8B-Instruct`, `data/mmad/images`, Baseline 평가기와 결과를 사용합니다. 기존 환경의 Transformers, PEFT, CUDA용 PyTorch, Hugging Face Hub, Pillow, SciPy, NumPy, pandas가 필요합니다.

```bash
git -C scripts/ad-yk-2027 pull --ff-only
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export MD_PER_SOURCE=1000
P=scripts/ad-yk-2027/multidomain.sh
python -c 'import torch, transformers, peft, huggingface_hub, scipy, numpy, PIL, pandas; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0), transformers.__version__, peft.__version__)'
```

VISION과 Real-IAD는 접근 승인이 필요한 저장소입니다. 사용할 Hugging Face 계정으로 두 데이터셋의 이용 조건을 수락한 뒤 서버 터미널에서 같은 계정의 읽기 토큰으로 로그인하세요. 토큰은 대화형 입력에 붙여 넣습니다. [VISION 공식 배포](https://huggingface.co/datasets/VISION-Workshop/VISION-Datasets) · [Real-IAD 공식 배포](https://huggingface.co/datasets/Real-IAD/Real-IAD)

```bash
python -c 'from huggingface_hub import login; login(add_to_git_credential=False)'
```

## 2. 다운로드부터 비교표까지

한 번에 실행하려면 아래 명령을 씁니다. 다운로드 → 전처리 → SFT → MMAD 평가 → 비교표 순서로 진행합니다. 시작한 터미널에 로그가 보이고 종료되면 프롬프트가 돌아옵니다. 재접속 후 같은 `MD_PER_SOURCE` 값으로 `bash "$P" status`를 실행하면 마지막 단계를 확인할 수 있습니다.

```bash
bash "$P" run
```

단계별로 실행하려면 아래 명령을 **위의 `run` 대신** 사용하세요. 다운로드와 학습 중단 시 같은 단계부터 다시 실행할 수 있습니다. 학습은 마지막으로 저장한 체크포인트 이후부터, 평가는 기존 평가기가 저장한 답안 이후부터 이어집니다.

```bash
bash "$P" download vision &&
  bash "$P" download realiad &&
  bash "$P" download mpdd &&
  bash "$P" prepare &&
  python -m json.tool "runs/multidomain-sft-cap${MD_PER_SOURCE}-seed17-v1/data/counts.json" &&
  bash "$P" sft &&
  bash "$P" eval &&
  bash "$P" compare
```

원본과 추출 파일은 `data/multidomain/{vision,realiad,mpdd}`, 어댑터는 실험 폴더의 `sft/final`, MMAD 답안은 `mmad/sft/answers.sqlite`, 최종 표는 `comparison.csv`에 저장합니다. 사내망에서 HTTP 401/403이 뜨면 다운로드 단계에서 표시된 저장소와 계정 승인을 확인하세요. 접근 승인이 있어도 사내 프록시가 파일 호스트를 차단할 수 있습니다.

## 3. 학습에 들어가는 데이터

| 원천 | 코드가 사용하는 배포본과 라벨 | 분할 |
|---|---|---|
| VISION | 공식 14개 제품 아카이브의 COCO 박스. 명시적인 결함 박스가 있는 이미지에서 시작하고, crowd·무효 박스 등으로 개수를 정할 수 없는 이미지는 제외 | 배포본의 train/val 유지. 라벨 없는 inference와 박스 없는 이미지는 제외 |
| Real-IAD | 공식 1024px 배포본, 30개 제품 종류·30,210개 실물·151,050장. 카메라 시점별로 정상 99,721장, 결함 51,329장. 결함 마스크의 8연결 성분에서 박스 추출 | 공식 train과 test에서 감독학습용 외부 코호트를 구성. 같은 실물의 다섯 시점은 같은 분할에 배정 |
| MPDD | 6개 제품 종류·1,346장. 공식 train 정상 888장, 공식 test 정상 176장·결함 282장. 비어 있지 않은 마스크의 8연결 성분에서 박스 추출 | 공식 train과 test를 외부 감독학습용으로 재분할. 공개 실물 ID가 없어 사진 단위로 배정 |

Real-IAD와 MPDD에서는 고정 시드의 그룹 해시로 약 90%를 학습 후보, 10%를 검증 후보로 정합니다. 이 분할로 얻은 점수는 Real-IAD·MPDD의 공식 테스트 성능으로 보고할 수 없습니다. MPDD는 고정 리비전의 공개 미러에서 SHA-256을 검증합니다. 저자 원본을 쓸 때는 `data/multidomain/mpdd/MPDD/<제품>/`에 추출해도 됩니다. [Real-IAD 프로젝트](https://realiad4ad.github.io/Real-IAD/) · [MPDD 저자 배포처](https://github.com/stepanje/MPDD) · [MPDD 미러](https://huggingface.co/datasets/meksamiao/mpdd/tree/7b6f213b2203f696b7018e8d94033fce6aacb30b)

기본 실행은 출처마다 같은 수의 **서로 다른 검사 이미지**를 뽑습니다. 각 출처의 이미지 수는 1,000장과 가장 작은 출처의 적격 학습 이미지 수 중 작은 값입니다. 정상·결함과 제품 종류를 번갈아 뽑고, 한쪽 표본이 소진되면 나머지를 사용합니다. 검증에는 출처당 최대 300장을 별도로 둡니다. 세 원천의 적격 데이터를 전부 쓰려면 처음부터 `export MD_PER_SOURCE=0`으로 실행하세요. 이 설정은 별도 실험 폴더를 사용하며 출처별 학습량은 서로 다릅니다.

정상 참조가 있을 때는 같은 출처·제품·분할에서 다른 실물 또는 사진을 고릅니다. Real-IAD에서는 같은 카메라로 찍은 정상 실물을 씁니다. VISION에는 이 처리 방식으로 확인한 정상 풀이 없어 검사 이미지만 입력합니다. 두 번째 이미지 유무가 정답을 직접 알려주지 않도록 전체 분할에서 정상·결함별 참조 제공 비율을 맞춥니다(정수 반올림 차이 허용). 사용한 이미지의 파일 바이트를 MMAD 이미지 트리와 대조합니다. 재인코딩되거나 다른 각도로 촬영된 중복까지 검출하는 검사는 아닙니다.

## 4. 학습량과 평가

한 이미지에 결함 유무, 주석 영역 수, 가장 큰 박스 중심의 3×3 격자 위치 중 한 문항을 배정합니다. 마스크에서 얻은 ‘영역 수’는 연결 성분 수입니다. 한 epoch에 이미지당 한 문항을 쓰고, 세 예시 중 하나에는 정답 문자만, 나머지에는 근거와 정답을 출력하도록 학습합니다. 정상 근거는 빈 값, 결함 근거는 최대 세 박스입니다. 전체 학습량은 최대 3,000문항과 1,500회 업데이트입니다(기본 예산). Qwen 언어 어텐션에 LoRA rank 16, 학습률 5e-5, 업데이트당 2문항, bfloat16, 시드 17을 사용합니다.

정확한 학습량은 전처리 후 `data/counts.json`의 `sft_qa`와 `splits.train`에서 확인하세요. 파일에는 출처별 적격·선택 이미지 수, 정상/결함 수, 참조를 받은 정상/결함 수, 문항 유형, 검사한 MMAD 파일 수도 기록됩니다. 결과를 논문에 기재할 때는 원본 사진 수와 실제 SFT 문항 수를 구분하세요.

평가는 기존 Baseline의 평가기 해시와 설정에 맞춰 **검사 이미지 8,366장, 39,670문항**을 풉니다. 비교표는 문항 식별자와 정답까지 서로 일치하는지 확인한 뒤 작성합니다. 비교할 값은 MMAD 7개 과제 평균, 결함 유무, 결함 위치, 전체 정답률이며, 이미 완료한 Baseline을 다시 추론할 필요는 없습니다.

## 5. 완료한 Multi-domain SFT에서 세 가지 GRPO 학습

세 방법 모두 `runs/multidomain-sft-cap1000-seed17-v1/sft/final`과 해당 SFT의 원래 `data/train.jsonl`을 읽습니다. 각 방법의 학습 결과는 별도 디렉터리에 저장합니다. 학습에는 VISION·Real-IAD·MPDD만, 최종 문답 평가에는 기존 MMAD 39,670문항을 사용합니다.

| 비교표에 표시할 방법 | 실행 인수 | 학습 신호 |
|---|---|---|
| Multi-domain SFT + GRPO | `grpo` | 정답 0.9, 형식 0.1의 응답 단위 보상 |
| Multi-domain SFT + GRPO (Response-Level Box Reward) | `response-level-box-grpo` | 같은 응답 보상에 박스 점수의 0.25배를 추가 |
| Multi-domain SFT + Evidence-Aware GRPO | `evidence-aware-grpo` | 정답·형식 보상을 유지하고 박스 검증 결과와 학습 방향이 충돌하는 좌표 토큰의 업데이트를 차단 |

박스 검증에는 LoRA를 잠시 끈 고정 Qwen을 사용합니다. 올바른 형식으로 출력한 박스마다 검사 이미지의 해당 영역을 잘라 결함이 보이는지 판정합니다. 응답 단위 박스 점수는 (지지된 박스 수 − 기각된 박스 수) / 제안한 박스 수입니다. 박스가 없거나 형식이 틀리면 추가 점수는 0입니다. 판독하지 못한 박스는 분자에 0으로 반영합니다. 두 검증 조건은 같은 판정 규칙을 사용합니다. 기존 SFT와 같이 최대 세 박스를 요청합니다.

### 서버에서 실행하기

1. 기존 저장소와 환경을 열고 학습·평가에 쓸 파일을 확인합니다.

```bash
# emnlp2027 프로젝트 루트에서 실행
git -C scripts/ad-yk-2027 pull --ff-only origin main
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 MD_PER_SOURCE=1000 MD_GRPO_STEPS=128 MD_GRPO_SEED=17
P=scripts/ad-yk-2027/multidomain_grpo.sh
bash "$P" check
```

2. 세 방법을 순차 학습한 뒤 각 최종 어댑터로 MMAD 전체를 평가합니다. 학습 시드 17, 방법당 128스텝, 스텝당 2개 문항, 문항당 응답 8개, 응답당 최대 생성 길이 160토큰, 학습률 1e-6입니다. 각 방법에 같은 순서로 256개 문항을 제시해 총 2,048개 응답을 생성하는 예산입니다. 16스텝마다 어댑터와 옵티마이저 상태를 저장합니다.

```bash
bash "$P" run
```

3. 실제로 끝났는지와 결과 파일을 확인합니다. 다른 터미널에서 보려면 1번의 작업 경로와 환경 변수를 동일하게 설정하세요. 연결이 끊기면 먼저 `status`를 확인합니다. 실패·중단 후 같은 설정으로 `run`을 다시 실행하면 저장한 학습 단계·MMAD 답안에서 이어갑니다.

```bash
bash "$P" status
OUT="runs/multidomain-grpo-cap${MD_PER_SOURCE}-steps${MD_GRPO_STEPS}-seed${MD_GRPO_SEED}-v1"
cat "$OUT/comparison.csv"
```

한 단계씩 실행할 때는 2번의 `run` 대신 다음 순서를 사용합니다.

```bash
(
    set -e
    for arm in grpo response-level-box-grpo evidence-aware-grpo; do
        bash "$P" train "$arm"
    done
    for arm in grpo response-level-box-grpo evidence-aware-grpo; do
        bash "$P" eval "$arm"
    done
    bash "$P" compare
)
```

기존 Qwen baseline과 Multi-domain SFT의 MMAD 답안을 재사용합니다. 비교표에는 두 모델과 세 GRPO 모델의 과제별 점수, MMAD 평균, 전체 정답률, 무효 답안 수가 들어갑니다. 실행 로그는 `$OUT/logs/`, 각 모델의 학습 요약은 `$OUT/<실행 인수>/diagnostics.json`, 스텝별 통계는 `$OUT/<실행 인수>/metrics/`에 남습니다. 특히 두 검증 모델의 `grade_sums`에서 실제로 판독한 박스 수를, 토큰별 학습 모델의 `total_masked_tokens`에서 학습 방향을 조절한 토큰 수를 확인할 수 있습니다.

## 6. 불량 유형과 외형 묘사를 위한 GRPO 실험

두 실험 모두 같은 Multi-domain SFT 체크포인트에서 시작합니다. 준비 단계에서 기존 학습 이미지 안의 불량 영역과 비교 후보를 고릅니다. 같은 문항과 같은 수의 응답을 사용하며, 두 번째 실험에서는 생성된 외형 묘사로 후보 중 원래 영역을 찾아가는 보상을 추가합니다. 정확성 보상만 쓰는 첫 번째 실험과 비교하면 영역을 다시 찾는 보상의 효과를 측정할 수 있습니다. 기존 세 GRPO 실험과는 문항과 학습 표본이 달라집니다.

```bash
# emnlp2027 프로젝트 루트에서 실행
git -C scripts/ad-yk-2027 pull --ff-only origin main
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 MD_PER_SOURCE=1000 MD_GRPO_STEPS=128 MD_GRPO_SEED=17
P=scripts/ad-yk-2027/morphology_grpo.sh
bash "$P" run
```

`run`은 전처리, 입력 검증, 두 어댑터의 학습과 MMAD 39,670문항 평가, 비교표 작성까지 순서대로 실행합니다. 터미널 연결이 끊겼다면 동일한 환경에서 `bash "$P" status`로 단계를 확인하세요. 한 단계씩 실행하려면 위의 `run` 대신 다음 명령을 사용합니다.

```bash
(
    set -e
    bash "$P" prepare
    bash "$P" check
    for arm in morphology-correctness-grpo morphology-cycle-grpo; do
        bash "$P" train "$arm"
    done
    for arm in morphology-correctness-grpo morphology-cycle-grpo; do
        bash "$P" eval "$arm"
    done
    bash "$P" compare
)
OUT="runs/morphology-grpo-cap${MD_PER_SOURCE}-steps${MD_GRPO_STEPS}-seed${MD_GRPO_SEED}-v1"
cat "$OUT/data/counts.json"
cat "$OUT/comparison.csv"
```

표의 `Morphology Correctness` 행은 정확성 보상만 사용한 대조군입니다. `Morphology Correctness + Region Retrieval` 행은 영역을 다시 찾는 보상을 더한 모델입니다. 비교기는 기존 Qwen과 SFT의 MMAD 결과를 읽고, 같은 설정의 과거 GRPO 실험에서 평가 기록을 확인할 수 있는 행도 표에 담습니다. 두 새 실험의 출발 체크포인트, 학습 데이터, 학습 설정과 각 평가의 문항·정답을 대조합니다. 최종 표에서는 전체 평균과 함께 `Defect Classification`과 `Defect Description` 열을 확인하세요. MMAD의 두 열은 객관식 정답률입니다.

현재 모델은 원본 마스크에서 판독할 수 있는 두 속성을 학습합니다. `shape`는 한 축으로 길쭉한지 두 축의 퍼짐이 비슷한지, `orientation`은 장축이 수평·수직·대각선 중 어디에 가까운지 나타냅니다. 유형 레이블이 있고 후보 유형이 두 개 이상일 때만 유형 정확성을 채점합니다. 외형을 측정할 수 없거나 비교할 후보가 없는 표본은 제외하므로 `data/counts.json`에서 출처별 실제 표본 수를 확인하세요. 영역 재식별에는 LoRA를 끈 고정 Qwen에 두 패치를 두 순서로 보여줍니다. 두 번 모두 원래 패치를 골라야 보상을 줍니다. `morphology-cycle-grpo/diagnostics.json`의 `groups_changed_by_cycle`은 이 보상이 후보 응답의 상대적 학습 신호를 바꾼 그룹 수입니다.

VISION 표본에 압축 COCO RLE 마스크가 있고 전처리에서 pycocotools 누락이 표시되면 활성화된 환경에서 `python -m pip install pycocotools`를 실행한 뒤 같은 명령을 다시 실행하세요.


## 7. 박스 기반 CycleGRPO와 형태 주석 대조군

같은 Multi-domain SFT 어댑터와 같은 학습 표본에서 아래 네 조건을 비교합니다. 기존 두 실험을 마쳤으면 어댑터와 MMAD 답안을 재사용합니다. 기존 실행이 진행 중이면 새 실행기는 해당 실행의 잠금이 풀릴 때까지 기다립니다.

| 실행 인수 | GRPO가 학습하는 신호 |
| --- | --- |
| `morphology-correctness-grpo` | 원본 유형 레이블과 마스크에서 얻은 형태·방향에 따른 정확성 |
| `morphology-annotation-grpo` | 정확성 및 생성된 속성으로 후보 두 개의 마스크 주석을 구별할 수 있는지 |
| `morphology-cycle-grpo` | 정확성 및 주석으로 후보를 구별한 설명을 읽은 고정 Qwen이 두 제시 순서에서 모두 원래 패치를 고르는지 |
| `cyclegrpo-box` | 원본 이미지에서 목표 박스를 설명한 뒤 같은 정책이 설명으로 박스를 다시 찾았을 때의 IoU. 설명 생성과 박스 복원을 함께 학습 |

마지막 행은 우리 산업 코호트와 기존 Qwen3-VL-8B SFT 체크포인트에 맞춘 CycleGRPO 비교군입니다. 박스 모델에는 이미지와 목표 박스를 주고, 형태 모델에는 불량 패치와 유형·형태 감독 정보를 줍니다. 네 실험의 표본·스텝·첫 응답 후보 수를 맞춥니다. 박스 방법은 설명 8개 각각에서 박스 응답을 2개 더 생성하므로 모델별 생성량과 GPU 시간은 다릅니다. 이번 실험은 공통 LoRA 어댑터와 기존 토큰별 clipped GRPO 손실을 씁니다. 원 논문의 주 설정은 G=K=6이며 표 8에는 Qwen3-VL-8B 박스 실험이 있습니다. [CycleGRPO 원문](https://arxiv.org/html/2607.11581v2#S4.SS2)

### B300 한 장에서 MMAD 비교

프로젝트 루트에서 실행하세요. `run`은 학습 표본을 준비하고 입력을 확인한 뒤, 필요한 어댑터를 학습하고 각 어댑터를 MMAD 39,670문항에서 평가합니다.

```bash
git -C scripts/ad-yk-2027 pull --ff-only origin main
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 MD_PER_SOURCE=1000 MD_GRPO_STEPS=128 MD_GRPO_SEED=17
P=scripts/ad-yk-2027/cycle_comparison.sh
bash "$P" run
```

다른 터미널에서 같은 경로와 환경 변수로 `bash "$P" status`를 실행하면 현재 단계를 볼 수 있습니다. 결과 파일은 다음 명령으로 확인합니다.

```bash
OUT=runs/cycle-comparison-cap1000-steps128-seed17-v1
cat "$OUT/comparison.csv"
```

단계별 실행은 `prepare`, `check`, `train <실행 인수>`, `eval <실행 인수>`, `compare` 순서입니다. 비교표에는 Qwen baseline과 SFT의 기존 MMAD 점수도 실립니다. 모든 행의 문항 식별자와 정답, 각 어댑터 파일 및 평가기 지문을 대조합니다.

### 같은 불량을 다른 말로 설명했을 때의 평가

검증용 이미지에서 형태를 측정할 수 있는 불량을 골라, 같은 패치를 보면서 원래 설명과 같은 뜻의 표현, 한 속성을 바꾼 설명에 각각 어떻게 응답하는지 검사합니다. 검증 모델은 문장 쌍을 두 순서로 읽고 어떤 진술이 사진과 맞는지 객관식으로 답합니다. 이 점수는 제시된 설명을 판별하는 성능입니다. MMAD 비교를 마친 뒤 같은 환경에서 아래 명령을 실행하세요.

```bash
bash "$P" review-prepare
bash "$P" score-draft
cat "$OUT/language-results/draft/comparison.csv"
```

`draft`는 자동 생성한 설명 쌍을 쓴 결과입니다. 사람 검수 결과가 필요하면 `$OUT/language/review.tsv`에 저장한 후보 문장과 이미지를 `bash "$P" review`로 터미널에서 검수하고 승인·제외를 기록합니다. 검수가 끝난 뒤 아래 명령을 실행하면 승인한 사례로 여섯 모델을 평가합니다. 표에는 각 모델이 평가한 사례 수와 원본 설명·바꿔 쓴 설명의 판정 결과가 포함됩니다.

```bash
bash "$P" score-reviewed
cat "$OUT/language-results/reviewed/comparison.csv"
```

승인한 사례나 문장을 고친 뒤에는 `score-reviewed`를 다시 실행하세요. 검수표 버전별 예측과 비교표는 `language-results/reviewed/versions/`에 보관하며, `language-results/reviewed/comparison.csv`는 마지막으로 완료한 표입니다.


## 8. 실행 상태 요약과 모델 간 차이의 유의성

아래 두 명령은 읽기 전용입니다. 학습이나 평가를 시작하지 않고 `runs/` 아래 파일을 바꾸지 않습니다. 프로젝트 루트에서 실행하세요.

```bash
git -C scripts/ad-yk-2027 pull --ff-only origin main
bash scripts/ad-yk-2027/server_status.sh
.venv/bin/python scripts/ad-yk-2027/mmad_paired_analysis.py
```

`server_status.sh`는 두 실행기의 상태와 마지막 로그, 실행 중인 프로세스, 네 방법의 학습 진행과 보상 추이, 모델별 MMAD 답안 수, 저장된 비교표를 한 번에 출력합니다. 다른 설정으로 실행한 실험은 같은 `MD_PER_SOURCE`, `MD_GRPO_STEPS`, `MD_GRPO_SEED`를 지정한 뒤 실행하세요.

`mmad_paired_analysis.py`는 Qwen baseline, SFT, GRPO 일곱 모델의 문항별 답안을 대조합니다. 먼저 모든 모델이 같은 39,670문항과 정답을 갖는지 확인하고, 각 `scores.csv`의 점수를 답안에서 다시 계산해 일치하는지 봅니다. MMAD 채점기와 같이 `Object Structure`와 `Object Details` 문항은 `Object Analysis`로 합쳐 계산하고, 무효 답은 저장된 점수와 맞는 방식(오답 처리 또는 제외)으로 다룹니다. 이어서 모델 쌍마다 한쪽만 맞힌 문항 수와 정확 McNemar 검정의 p값, 과제별 점수와 MMAD 평균 차이의 95% 구간을 출력합니다. 구간은 출처 안에서 이미지를 복원추출하는 부트스트랩 10,000회로 구하며, 한 이미지의 문항은 함께 뽑습니다. 학습 시드는 하나이므로 이 구간에는 시드에 따른 변동이 들어 있지 않습니다. 쌍마다 과제별로 답이 달라진 문항의 비율도 출력하며, SFT와 비교하는 쌍에서는 달라진 답 가운데 원본 모델의 답과 같은 것이 얼마나 되는지도 셉니다. 마지막에는 SFT 전후의 출처별 점수와 답 글자 분포, 출처별 점수 차이와 그 95% 구간을 보여 줍니다.


## 9. 학습량을 키운 재실험

첫 비교(7절)에서는 정책 학습이 SFT의 MMAD 답을 1% 안팎만 바꿨습니다. `dose_rerun.sh`는 같은 SFT 어댑터, 같은 896쌍, 같은 시드와 롤아웃 설정으로 형태 보상 세 방법을 다시 학습하되 학습률을 1e-6에서 1e-5로 올리고 896쌍을 세 번 반복합니다(두 프롬프트씩 1,344단계). 첫 비교는 256개 프롬프트에서 멈췄습니다. 결과는 단계 수와 학습률이 이름에 들어간 새 폴더에 저장하므로 첫 비교의 폴더는 바뀌지 않습니다.

```bash
git -C scripts/ad-yk-2027 pull --ff-only origin main
bash scripts/ad-yk-2027/dose_rerun.sh first     # Region Retrieval만 학습
bash scripts/ad-yk-2027/dose_rerun.sh status    # 진행 상황, 읽기 전용
bash scripts/ad-yk-2027/dose_rerun.sh rest      # Region Retrieval 평가 후 대조군 두 방법 학습·평가
bash scripts/ad-yk-2027/dose_rerun.sh analyze   # SFT 및 첫 비교와의 대응 비교, 읽기 전용
```

`first`와 `rest`는 7절의 `run`처럼 백그라운드에서 실행되고 화면에는 로그가 이어집니다. Ctrl+C는 로그 보기만 끝냅니다. 이 스크립트는 셸에 남아 있는 `MD_GRPO_STEPS` 같은 값을 쓰지 않고 자기 설정을 고정합니다. 다른 학습량으로 돌릴 때는 `DOSE_LR`, `DOSE_STEPS`, `DOSE_SAVE_EVERY`를 지정하세요.

`rest`는 방법마다 학습과 MMAD 평가를 이어서 끝낸 뒤 다음 방법으로 넘어가므로 Region Retrieval의 점수가 가장 먼저 나옵니다. 세 방법만 돌리면 네 방법 비교표(`comparison.csv`)는 만들지 않으며, 점수 비교는 `analyze`로 봅니다. `analyze`는 평가가 끝난 방법만 포함하고, 각 방법을 SFT, 같은 보상의 첫 실행, 원본 모델, 같은 실험의 대조군과 짝지어 8절과 같은 검정과 구간을 출력합니다. 출처별 점수 차이와 구간, 답 글자 분포는 재실험의 방법에 대해서도 나옵니다. 실험이 도는 중에 실행해도 됩니다.

`status`의 학습 항목에서 볼 것은 네 가지입니다. 회차별 줄(`pass 1`, `pass 2`, …)은 같은 896쌍을 다시 볼 때 보상, 정답률, 유형 정확도가 오르는지 보여 줍니다. `steps 1-112` 같은 줄은 체크포인트 사이 구간의 같은 지표로, 한 회차 안에서의 변화를 보여 줍니다. 두 종류의 줄에서 `flat groups`는 여덟 응답의 보상이 모두 같아 학습 신호가 없었던 그룹 수이고, `changed by …`는 추가 보상 항이 그룹 안 응답들의 상대 평가를 바꾼 그룹 수입니다. 줄 끝의 `weights vs SFT`는 그 구간의 마지막 단계에 저장한 어댑터가 SFT에서 떨어진 정도입니다(직전 체크포인트와의 차이가 아닙니다). 아래쪽 `weights vs SFT at …` 줄은 회차 경계의 체크포인트와 최신 상태에 대해 값이 바뀐 비율과 저장 정밀도까지 보여 줍니다. `pace` 줄은 단계당 시간과 남은 시간의 추정입니다.

실행기 `cycle_comparison.sh`는 같은 설정을 환경 변수로도 받습니다. `MD_GRPO_LR`(기본 1e-6), `MD_SAVE_EVERY`(16), `MD_ARMS`(네 방법), `MD_STAGES`(`all`, `train`, `eval`), `MD_ORDER`(`stage`, `arm`), `MD_MORPHOLOGY_PAIRS`(다시 쓸 학습 쌍 폴더)이며, 지정하지 않으면 첫 비교와 똑같이 동작합니다. 학습률은 폴더 이름에 들어가므로 `1e-5`, `2.5e-6`처럼 한 가지 표기만 받습니다.
