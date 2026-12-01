# PyTorch Day 데모 — Pod 파인튜닝 · Serverless 애니메이션 · Runpod MCP

- 작성자: 김진의
- 리뷰어: 미정
- 상태: 완료 (예제 1은 재현 코드 공개, 예제 2·3은 발표 기록)
- 실행 확인일: 2026-11-18 (예제 1), 2026-11-20 (예제 3)
- 관련 주간 기록: 5주차 발표 (2026-11-24)
- 재현 코드: 이 폴더 (`train.py`, `busan_finetune.ipynb`). 같은 레시피가 [omg-runpod-llm](https://github.com/wlsdml1114/omg-runpod-llm/tree/main/tutorials/05-pytorch-lora-pod-qwen3-busan)에도 있습니다.
- 블로그: [RKUG 커뮤니티 글](https://runpod-korea-ug.pages.dev/articles/pytorch-day-busan-lora/) (원문 [blog.md](blog.md))

## 확인하려는 질문

PyTorch Day Korea 2026 Runpod 세션에서 "Pod와 Serverless로 실제로 뭘 만들 수 있나"를 보여 주려고 만든 예제 세 개입니다. 5주차에 같은 자료로 다시 발표했습니다.

1. **Pod:** GPU 한 장을 개발 머신처럼 쓰면, 작은 LLM의 말투를 몇십 초 학습으로 바꿀 수 있을까?
2. **Serverless:** 쉬는 동안 워커 0대인 엔드포인트로 짧은 애니메이션 한 편을 끝까지 만들 수 있을까?
3. **Runpod MCP:** 콘솔에 들어가지 않고 대화로 엔드포인트 상태와 비용을 확인할 수 있을까?

## 예제 1 · 표준어 LLM을 부산 사투리로 (재현 가능)

### 준비 환경

- Runpod 제품 유형: Pod (Secure Cloud)
- GPU: RTX 4090 24GB × 1
- 컨테이너 이미지: `runpod/pytorch:2.1.0-cu1320-torch2130-ubuntu2404` (PyTorch 2.13.0 · CUDA 13.2 템플릿)
- 주요 라이브러리: PyTorch 2.13.0+cu132, transformers 5.x, peft (실행일 최신, 버전 고정 안 함)
- 모델: [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0)
- 데이터: 부산 사투리 질문·답변 60쌍 (`busan.jsonl`)
- 스토리지: Container Disk 30GB 이상, 볼륨 없이도 됨

### 예상 사용량과 비용

2026-11-18 표시가 RTX 4090 Secure $0.89/시간. 패키지 설치, 모델 다운로드, 학습, 전후 비교까지 10분 안쪽이면 약 $0.15입니다.

### 실행 방법

| 파일 | 내용 |
| --- | --- |
| `busan_finetune.ipynb` | 발표에서 쓴 노트북. 학습 중 loss 그래프가 실시간으로 그려지고 마지막에 학습 전후 답변 표가 나옴 |
| `train.py` | 노트북과 같은 학습을 터미널에서. 인자로 epoch·rank 등을 바꿀 수 있음 |
| `ask.py` | 저장한 어댑터로 다른 질문하기 (`--base`면 원래 모델) |
| `busan.jsonl` | 학습 데이터 60쌍 |
| `evidence/talk-run-2026-11-18.json` | 2026-11-18 `train.py` 실행 기록 (step별 loss, 학습 전후 답변) |
| `tests/test_recipe.py` | GPU 없이 데이터 형식, 노트북 설정 일치를 확인 |

Pod를 띄운 뒤 Jupyter Terminal에서:

```bash
cd /workspace
git clone https://github.com/Pseudo-Lab/runpod-playground.git
cd runpod-playground/hands-on/05-pytorch-day-demo
pip install -r requirements.txt
python train.py
python ask.py "주말에 뭐 하면 좋을까?"
```

`train.py`가 끝나면 `busan-lora/`(LoRA 어댑터, 약 34MB)와 `results.json`이 생깁니다. 노트북으로 하려면 `busan_finetune.ipynb`와 `busan.jsonl`을 Jupyter에서 열어 위에서부터 실행합니다.

설정을 바꿔 보려면 결과를 덮어쓰지 않게 `--out`과 `--report`도 같이 바꿉니다.

```bash
python train.py --epochs 4 --out busan-lora-e4 --report results-e4.json
python train.py --rank 16 --alpha 32 --out busan-lora-r16 --report results-r16.json
```

GPU 없이 파일 구성만 확인하려면 `python -m unittest discover -s tests -v`.

### 결과

- LoRA r=8, alpha=16, 7개 투영층 → 학습 파라미터 0.504% (870만 개)
- batch 8 × 8 epoch = 64 step, 어댑터 34MB

| 실행 | 학습 시간 | loss (첫 step → 마지막 step) | 최대 GPU 메모리 |
| --- | ---: | --- | ---: |
| `train.py` ([기록](evidence/talk-run-2026-11-18.json)) | 14.7초 | 5.478 → 1.572 | 7.79GB |
| 노트북 (발표 화면, 그래프 갱신 포함) | 17.0초 | 5.48 → 1.57 | 기록 안 함 |

- 두 실행 모두 RTX 4090 × 1, 같은 설정, 1회씩입니다.
- 측정 구간은 학습 루프만입니다. Pod 기동, 모델 다운로드·로딩은 들어가지 않습니다.

| 질문 (학습 데이터에 없음) | 학습 전 | 학습 후 |
| --- | --- | --- |
| GPU가 딥러닝에 왜 필요해? | GPU(그래픽 처리 단위)는 딥러닝에서 매우 중요한 역할을 하며, … | 데이터 처리 속도가 빠르다 아이가. 한 번에 수백만 개의 데이터를 동시에 계산할 수 있어, 학습이 빨라진데이. |
| 파이썬에서 리스트는 뭐야? | 파이썬에서 **리스트**는 데이터를 저장하고 관리하는 가장 기본적인 자료형 중 하나입니다. … | 리스트는 아이가 여러 개의 데이터를 묶어 저장하는 기다. 예를 들어, [1,2,3]처럼 … |

말투가 바뀌는 것은 확인했지만 사투리가 자연스러운지, 내용이 정확한지는 평가하지 않았습니다. 두 질문은 예시입니다.

## 예제 2 · Claude가 계획하고 Runpod Serverless가 그린다 (발표 기록)

애니메이션 컷 편집기 안에 Claude 패널을 붙이고, 돈이 드는 생성은 승인 버튼을 눌러야만 Runpod Serverless 엔드포인트를 부르게 했습니다.

| 항목 | 내용 |
| --- | --- |
| 엔드포인트 | MiniMax-H3-Image (참조 시트 + 캡션 → 키프레임), MiniMax H3 (키프레임 → 5초 영상) |
| 배포 | GitHub 저장소 연결 빌드 (키프레임 엔드포인트 빌드 13분 38초) |
| GPU | RTX PRO 6000 Blackwell 96GB, 워커 0~2대, idle 60초 |
| 속도·비용 | 키프레임 워커가 켜져 있을 때 장당 약 20초, cold start 약 2~3분. H3 5초 영상 약 $0.07 |
| 결과 | 요청 한 번 → 5컷 콘티 → 키프레임 12장·영상 18개 생성 → 25초 애니메이션 1편, 요청부터 완성까지 37분 |

Claude가 생성된 영상의 프레임을 직접 보고 캐릭터 얼굴이 달라진 컷 3개를 탈락시킨 뒤, 동작 설명을 고쳐 다시 만들거나 키프레임 정지 화면으로 대체했습니다.

편집기와 H3 워커 코드는 아직 공개하지 않았습니다. 같은 H3 워크플로를 Serverless에 올리는 방법과 측정은 [01번 핸즈온](../01-comfy-api-vs-runpod-h3/README.md)을 참고하세요.

## 예제 3 · Runpod MCP로 대화하듯 관리하기 (발표 기록)

Runpod MCP 서버를 Claude에 연결하면 Pod, 엔드포인트, 빌드, 워커 로그, 비용을 도구로 조회하고 바꿀 수 있습니다.

"키프레임 엔드포인트 상태랑 이번 주 비용 알려줘"라고 물었을 때(2026-11-20) Claude가 `get-endpoint` → `list-endpoint-builds` → `endpoint-health` → `list-serverless-billing`을 차례로 불러 다음을 정리했습니다.

- GitHub 빌드 13분 38초 만에 완료
- 이번 주 작업 16건 완료, 실패 0건
- 이번 주 비용 $1.09 (GPU $1.08)

데모를 준비하면서도 빌드 완료 확인, 워커 로그로 모델 로딩 확인, 잘못 만든 템플릿 정리, 비용 확인을 대화로 했습니다. 연결 방법은 [Runpod MCP 저장소](https://github.com/runpod/runpod-mcp)를 보세요.

## 5주차 Q&A에서 나온 것

- **LoRA 랭크·epoch은 어떻게 정했나?** 모델이 작아서 랭크는 8로 두었고, 8 epoch쯤에서 loss가 더 줄지 않아 8을 골랐습니다. 학습이 십몇 초라 여러 설정을 한꺼번에 돌려 표로 비교하고 하나를 골랐습니다. `train.py --rank --epochs`로 같은 비교를 해 볼 수 있습니다.
- **Serverless 한 번 호출 비용은?** MiniMax H3 5초 영상 기준 약 $0.07.
- **H3에 필요한 VRAM은?** 8bit 기준 약 50~55GB라 L40S(48GB) 대신 RTX PRO 6000(96GB)을 썼습니다.
- **Pod와 Serverless 중 뭐가 싸나?** 상시로 돌리면 Pod, 간헐적이면 Serverless. 영상 생성이나 큰 LLM처럼 cold start가 긴 모델은 그 대기 시간까지 같이 따져 봐야 합니다.

## 실습 종료 후 정리

- 예제 1: 어댑터(`busan-lora/`)가 필요하면 내려받거나 Hugging Face에 올린 뒤 Pod를 Terminate합니다. Stop만 하면 디스크 비용이 계속 나갈 수 있습니다.
- Serverless 엔드포인트는 Active(최소) 워커 0이면 쉬는 동안 GPU 비용이 없습니다. 더 쓰지 않으면 엔드포인트를 삭제합니다.

## 다음에 확인할 것

- 예제 1을 데이터·epoch을 바꿔 돌렸을 때 학습 데이터 문장을 그대로 외우는 정도
- 예제 2의 편집기·워커 코드 공개 범위 정리

## 참고 자료

- [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- [PEFT LoRA 문서](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)
- [runpod/runpod-mcp](https://github.com/runpod/runpod-mcp)
