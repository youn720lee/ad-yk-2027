# ad-yk-2027

Tianchi Fabric 결함 박스로 Qwen3-VL-8B-Instruct를 학습하고 MMAD 39,670문항에서 세 어댑터를 비교합니다. 일반 GRPO와 evidence-aware GRPO는 같은 SFT 체크포인트에서 각각 시작합니다.

| 실험 | 초기 모델 | 학습 신호 |
|---|---|---|
| `sft` | 기본 Qwen3-VL-8B-Instruct | Tianchi 정답 선택지와 결함 박스 |
| `plain` | `sft/final` | 정답·형식 보상에 대한 그룹 상대 이점 |
| `evidence` | `sft/final` | 같은 보상에 더해, 고정 Qwen 8B가 개별 박스를 판정하여 근거 토큰에 적용할 이점의 부호를 결정 |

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

프로젝트 루트에서 다음 명령을 실행합니다.

```bash
git clone https://github.com/youn720lee/ad-yk-2027.git scripts/ad-yk-2027
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
P=scripts/ad-yk-2027/experiment.sh

bash "$P" prepare
bash "$P" sft
bash "$P" plain
bash "$P" evidence
```

`prepare`는 과거 Tianchi 실행 폴더가 하나면 자동으로 선택합니다. 여러 개가 있으면 출력된 목록에서 원하는 `train.jsonl`의 경로를 `TIANCHI_TRAIN_MANIFEST`로 지정한 후 다시 실행하세요. 저장소를 프로젝트 바깥에 복제한 경우 `AD_YK_PROJECT_ROOT`에 기존 프로젝트의 절대 경로를 지정합니다.

## 평가

```bash
for mode in sft plain evidence; do
  bash "$P" eval "$mode" || break
done
bash "$P" compare
cat runs/tianchi-rsevi-ablation-v1/comparison.csv
```

`compare`는 일곱 과제 평균, 전체 정답률, 해석할 수 없는 답안 수, 모델별 문항 수를 출력합니다. 최종 비교는 같은 SFT에서 시작한 `evidence`와 `plain` 사이의 점수 차이(%p)입니다. 기존 평가기의 SHA-256과 기본 모델 실행 기록이 일치해야 어댑터 평가가 시작됩니다.

처음부터 전처리, 세 모델 학습, 세 번의 MMAD 평가와 결과표 생성을 차례로 실행하는 명령은 다음과 같습니다.

```bash
mkdir -p runs/tianchi-rsevi-ablation-v1
nohup bash scripts/ad-yk-2027/experiment.sh all \
  > runs/tianchi-rsevi-ablation-v1/pipeline.log 2>&1 </dev/null &
tail -f runs/tianchi-rsevi-ablation-v1/pipeline.log
```

근거 박스 자체를 점검하려면 `bash "$P" val evidence`를 실행합니다. 학습에 사용하지 않은 Tianchi 검증 무늬 4개에 대해 정답 박스와 IoU 0.5 이상 겹친 예측, 정상 원단에 박스를 표시한 비율, 형식 오류를 `runs/tianchi-rsevi-ablation-v1/validation/evidence/metrics.json`에 기록합니다. 같은 명령에 `base`, `sft`, `plain`을 지정하면 해당 모델을 검사합니다.

## 방법

두 GRPO 분기는 같은 문항 순서, 난수 시드, 보상식(정답 0.9, 형식 0.1)과 2,048개 응답의 학습 예산을 사용합니다. `evidence` 분기는 생성한 박스 주변을 잘라 고정한 Qwen3-VL-8B-Instruct에 보여줍니다. 검증기가 지지한 근거에는 음의 이점을, 지지하지 않은 근거에는 양의 이점을 차단합니다. 일반 토큰은 응답 단위의 이점을 유지합니다. 원 논문의 방법을 산업용 데이터와 단일 GPU에 맞춰 구현했습니다. [RsEvi 논문](https://aclanthology.org/2026.emnlp-main.2269/)
