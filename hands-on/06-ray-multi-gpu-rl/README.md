# 6. GPU 3대를 빌려 Ray로 묶으면 3배 빨리 배울까?

- 작성자: coolspeed
- 리뷰어: 미정
- 상태: 완료
- 실행 확인일: 2026-11-24 (Pod 삭제 확인 포함)
- 관련 Issue / 주간 기록: 미등록
- 발표 자료: [HTML 슬라이드](slides.html) · [PDF](slides.pdf) — 본편 50장 + 부록 2장
- 블로그: [GPU 3대를 빌렸다. 3배 빨라지진 않았다.](blog.md)
- 실험 코드: [ray-warp-ppo/](ray-warp-ppo/README.md) · RunPod 자동화: [runpod/](runpod/)

## 확인하려는 질문

RunPod에서 GPU 3대를 빌려 Ray로 한 클러스터로 묶으면, 로봇이 걷는 법을 배우는 강화학습이 GPU 1대일 때보다 3배 빨리 끝날까요?

네 다리 로봇이 울퉁불퉁한 지형을 걷도록 PPO로 학습시키며 아래 조건을 비교했습니다.

- **GPU 1대**와 **Ray로 묶은 GPU 3대**
- 3대를 묶는 두 방식: 각자 신경망을 고친 뒤 가중치를 평균 내는 방식(`avg`)과, 미니배치마다 기울기를 모아 한 번에 고치는 방식(`grad`)
- GPU 한 대에 올리는 가상 로봇 수: 1,024대부터 49,152대까지
- 가중치를 주고받는 간격: 매번, 네 번에 한 번
- 로봇이 주변 땅 높이를 보는지 여부 (재실험)

성공 기준은 처리량이 아니라 **도착선까지 걸린 시간**으로 잡았습니다. 모든 실행이 아무것도 모르는 상태에서 평지부터 시작하고, 모든 가상 로봇의 평균 지형 단계가 정해 둔 값(첫 실험 16, 재실험 20)에 닿으면 도착한 것으로 봤습니다. 재실험은 Pod을 만들기 전에 가설 세 개와 판정 기준을 적어 두고 시작했습니다. 기준은 [analysis/judge_vision.py](analysis/judge_vision.py) 머리말에 있습니다.

## 준비 환경

- Runpod 제품 유형: Pod (Secure Cloud), Global Networking을 켠 Pod 3대를 같은 데이터센터에 생성
- GPU 종류와 개수: RTX 3090 24GB × 1장짜리 Pod 3대. 재고가 없으면 RTX 4090, RTX 5090 순으로 넘어가도록 만들었고, 실제 실행은 모두 3090이었습니다
- 컨테이너 이미지·태그: `runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404`
- 주요 라이브러리 버전: Python 3.12.3, PyTorch 2.8.0+cu128, MuJoCo 3.14.0, MuJoCo Warp 3.14.0, Warp 1.18.0, Ray 2.60.0
- 모델·데이터와 출처: 외부 모델과 데이터는 없습니다. 로봇과 지형은 [quadruped_env.py](ray-warp-ppo/quadruped_env.py)가 코드로 만듭니다. 학습 방식은 공개 연구인 Rudin 외(2021)의 방식을 따랐습니다
- 필요한 스토리지: 컨테이너 디스크 30GB. 첫 실험은 10GB network volume에 로그를 모았고, 재실험은 volume 없이 각 Pod에 쓴 로그를 단계마다 로컬로 가져왔습니다

로컬에서 GPU 한 대로만 돌려 보려면 CUDA가 되는 NVIDIA GPU와 `requirements.txt`의 패키지면 됩니다. Ray는 필요 없습니다.

## 예상 사용량과 비용

Pod 3대를 동시에 켜 두는 실험이라, 비용은 `시간당 단가 × 3대 × 켜 둔 시간`으로 늘어납니다. 가격과 재고는 실행 시점마다 달라서 금액은 [runpod/budget.example.json](runpod/budget.example.json)에 실행하는 사람이 직접 적도록 했습니다. 값이 0이면 `up`이 시작을 거부합니다.

지출을 막는 장치는 세 겹으로 두었습니다.

- `hardCapUsd`와 `maxClusterHours`로 마감 시각을 계산하고, 그 시각이 지나면 Pod을 지웁니다
- 마감 시각에 스스로를 지우는 watchdog을 Pod마다 띄웁니다
- 같은 일을 하는 watchdog을 로컬 PC에서도 하나 더 띄웁니다 (`python runpod/cluster.py watchdog`)

RTX 3090은 재고가 자주 비었습니다. 목록에 재고가 있다고 나와도 생성 요청은 실패하는 일이 많아서, 한 종류에 5분씩 시도하고 다음 종류로 넘어가는 [runpod/acquire.py](runpod/acquire.py)를 따로 만들었습니다. 3대가 다 모이지 못한 채 지운 Pod도 비용에 들어갑니다.

## 실행 방법

저장소를 clone한 뒤 이 폴더로 이동합니다.

```bash
cd hands-on/06-ray-multi-gpu-rl
pip install -r requirements.txt
```

### GPU 한 대로 돌려 보기

```bash
cd ray-warp-ppo
python train.py plans/one_gpu.json
```

`one_gpu.json`은 로봇 4,096대로 평균 단계 16에 닿을 때까지(최대 1,000번 고치기) 도는 예시 계획입니다. `"ray": null`은 Ray 없이 한 프로세스에서 돌린다는 뜻입니다. 땅 높이를 보게 하려면 계획의 `base.env`를 `{"scan": true}`로 바꿉니다. 학습한 신경망은 `python evaluate.py CHECKPOINT.pt OUT.json`으로 지형 단계별 성적을 냅니다.

### RunPod에서 3대를 묶어 돌리기

키는 환경변수 이름 `RUNPOD_API_KEY`로 `.env`에 둡니다. `.env`, `runpod/budget.json`, `.state/`는 `.gitignore`에 들어 있습니다.

```bash
cp .env.example .env                                   # RUNPOD_API_KEY 값을 채웁니다
cp runpod/budget.example.json runpod/budget.json       # 상한과 현재 단가를 채웁니다
mkdir -p .state/ssh && ssh-keygen -t ed25519 -N "" -f .state/ssh/id_ed25519

python runpod/acquire.py 60                            # 최대 60분 동안 같은 종류 3대를 모읍니다
python runpod/cluster.py watchdog &                    # 로컬 마감 감시
python runpod/cluster.py ssh-config
python runpod/deploy.py bundle ray-warp-ppo/plans/vision/*.json
python runpod/deploy.py setup                          # 코드 복사, 패키지 설치, 버전 출력
python runpod/deploy.py ray                            # 전용 주소로 Ray 헤드 1대 + 워커 2대
python runpod/orchestrate.py                           # check → solo-a → join1 → join2 → solo-b → join3

python analysis/analyze_vision.py .state/runs/v 20 summary.json
python analysis/judge_vision.py summary.json judgement.json

python runpod/cluster.py down                          # Pod 삭제 후 계정에 남은 Pod 수 확인
python runpod/cluster.py billing
```

Ray는 Pod의 전용 주소(Global Networking)로만 통신하고, 인터넷에는 SSH(22번)만 열었습니다. 3대를 직접 묶는 순서는 [ray-warp-ppo/cluster/README.md](ray-warp-ppo/cluster/README.md)에 따로 적었습니다.

**이 폴더의 RunPod 스크립트는 완료한 실험에 쓴 것을 폴더 구조에 맞춰 경로만 옮긴 보존본입니다.** 옮긴 뒤에 확인한 것은 문법 검사, 계획 파일 재생성 결과의 일치, 판정 스크립트 결과의 일치, 그리고 로컬 GPU 한 대에서 `train.py`를 세 번 고치는 만큼만 돌린 짧은 실행입니다. RunPod에서의 유료 실행은 다시 하지 않았습니다. `runpod/`의 스크립트는 재실험(땅 높이 보기)에 쓴 판입니다. 첫 실험의 계획 파일은 넣지 않았습니다.

## 결과 확인 방법

- **도착선까지 걸린 시간**: 실행마다 `log.jsonl`에 신경망을 고친 횟수, 평균 지형 단계, 경과 시간이 한 줄씩 쌓입니다. 평균 지형 단계가 도착선에 처음 닿은 줄을 그 실행의 도착 시점으로 봅니다
- **구성끼리의 비교**: 같은 구성을 세 번에서 여섯 번 돌려 가운데 값을 씁니다. 이 문서의 시간은 모두 기준 구성을 1로 놓은 상대값입니다
- **처리량**: GPU들이 1초에 쌓은 연습량(전이 수)입니다. 묶는 구현이 제대로 됐는지 보는 값이고, 성공 기준은 아닙니다
- **한 번 고치는 시간의 구성**: 연습(물리 계산), 신경망 학습, 주고받기로 나눠 기록합니다
- **네트워크**: 계획의 `net` 단계가 가중치 크기의 데이터를 각 Pod과 주고받는 시간을 잽니다
- **학습된 로봇의 실력**: `evaluate.py`가 지형 단계마다 끝까지 걸어간 로봇의 비율을 냅니다

## 결과와 시행착오

모두 측정값이고, RTX 3090 Pod 3대에서 쟀습니다. 추정값은 따로 표시했습니다.

### 첫 실험 — 땅을 보지 못하는 로봇, 도착선은 평균 단계 16

시간은 가장 느린 구성을 1로 놓은 값입니다. 세 번(첫 줄은 여섯 번) 돌린 가운데 값입니다.

| 구성 | 한 번 고칠 때 쓰는 로봇 | 도착선까지 걸린 시간 |
| --- | --- | --- |
| GPU 1대 · 4,096대 | 4,096 | 0.33 |
| GPU 3대 · 4,096대씩 · 가중치 평균 | 12,288 | 0.34 |
| GPU 3대 · 4,096대씩 · 기울기 평균 | 12,288 | 도착하지 못함 |
| GPU 1대 · 16,384대 | 16,384 | 0.48 |
| GPU 3대 · 16,384대씩 · 가중치 평균 | 49,152 | 0.49 |
| GPU 1대 · 49,152대 | 49,152 | 1.00 |

- **연습량은 늘었습니다.** 가중치 평균으로 묶은 3대는 1대의 2.2배(3대 몫의 75%)를 쌓았습니다. 기울기 평균은 3대 몫의 10%로, 묶고도 1대보다 느렸습니다. 미니배치마다 네트워크를 건너기 때문입니다
- **그런데 더 빨리 도착하지는 않았습니다.** GPU마다 로봇 수를 그대로 두고 3대를 묶으니, 연습을 2.8배 쓰고도 도착 시간은 1대와 같았습니다(1 대 1.04)
- **같은 수의 로봇을 3대에 나누면 2.0배 빨랐습니다.** 49,152대를 1대에 다 올린 것과 3대에 나눠 올린 것을 비교한 값입니다. 3배가 아닌 이유는 고칠 때마다 가중치를 주고받는 시간과, 로봇 수가 줄어도 줄지 않는 물리 계산 비용입니다
- **하지만 1대에 3분의 1만 올려도 똑같이 빨랐습니다.** 도착선까지 신경망을 고친 횟수가 로봇 4,096대에서 49,152대까지 거의 같았습니다. 도착 시간은 `고친 횟수 × 한 번 고치는 시간`이라, 로봇이 가장 적은 구성이 가장 빨랐습니다

### 재실험 — 주변 땅 높이를 보는 로봇, 도착선은 평균 단계 20

로봇 몸통 주변 187곳(17 × 11 격자, 0.1m 간격)의 땅 높이를 입력에 더했습니다. 시간은 GPU 1대의 가장 빠른 구성을 1로 놓은 값이고, 1대 구성은 여섯 번, 3대 구성은 세 번 돌린 가운데 값입니다. 30번의 실행이 모두 도착했습니다.

| 구성 | 가중치 평균 간격 | 도착선까지 걸린 시간 | 도착선까지 고친 횟수 |
| --- | --- | --- | --- |
| GPU 1대 · 1,024대 | | 1.68 | 1,656 |
| GPU 1대 · 4,096대 | | 1.00 | 775 |
| GPU 1대 · 16,384대 | | 1.70 | 625 |
| GPU 3대 · 1,024대씩 | 네 번에 한 번 | 1.99 | 1,506 |
| GPU 3대 · 4,096대씩 | 매번 | 1.56 | 711 |
| GPU 3대 · 4,096대씩 | 네 번에 한 번 | 1.18 | 747 |
| GPU 3대 · 16,384대씩 | 네 번에 한 번 | 1.92 | 629 |

- **이번에도 3대가 1대보다 빠르지 않았습니다.** 가장 빠른 3대 구성은 가장 빠른 1대 구성의 0.85배 빠르기였습니다. 두 구성의 실행 범위가 겹치므로, 확인한 것은 "더 빠르지 않다"까지입니다
- **묶어도 고친 횟수는 줄지 않았습니다.** GPU마다 로봇 수가 같을 때 3대의 고친 횟수는 1대의 0.91–1.01배였고, 한 번 고치는 시간은 1.1–1.7배였습니다
- **덜 자주 주고받는 것은 도움이 됐습니다.** 가중치 평균을 매번에서 네 번에 한 번으로 줄이자 25% 빨리 도착했습니다
- **필요한 로봇 수는 늘었습니다.** 땅을 보지 못할 때는 1,000대쯤이면 충분했는데, 땅을 보게 하자 1,024대는 4,096대보다 2.1배 많이 고쳐야 했습니다. 그래도 GPU 한 대에 올라가는 수보다는 훨씬 적습니다

이 과제에서의 결론은, GPU 3대를 빌렸다면 한 학습에 묶기보다 서로 다른 시드나 설정으로 세 번 따로 돌리는 쪽이 낫다는 것입니다. 묶는 것이 이득인 경우는 한 번 고칠 때 필요한 로봇이 GPU 한 대에 다 올라가지 않을 때인데, 이 과제는 그만큼 필요하지 않았습니다.

### 시행착오

- **처음 설계가 질문과 어긋나 있었습니다.** "3배 빨리 끝나나"를 물으면서 연습량을 3배로 늘리는 실험을 짰습니다. 도중에 알아차리고 같은 수의 로봇을 3대에 나누는 실험을 더했습니다
- **반장(driver)이 도는 기계가 유리했습니다.** 첫 실험에서 다른 Pod의 1대 실행은 고칠 때마다 반장과 가중치를 주고받았습니다. 재실험에서는 1대 실행의 반장을 그 Pod 안에서 돌렸습니다
- **묶은 실행 두 번이 중간에 멈췄습니다.** 로봇 위치에 유한하지 않은 값이 나와 지형 조회가 죽었습니다. 같은 설정으로 다시 돌렸고, 이 폴더의 코드에는 고쳐져 있습니다
- **빌린 RTX 3090이 로컬 PC의 RTX 5070 Ti보다 느렸습니다.** 로봇 4,096대일 때 1초에 쌓는 연습량이 13.1만 번 대 17.1만 번이었습니다. 지형 설정이 조금 다르고 CPU 같은 다른 부품도 달라서, 차이가 전부 GPU 때문이라고는 할 수 없습니다
- **재고가 없어 3대를 모으는 데 여러 번 실패했습니다.** 위 "예상 사용량과 비용"의 `acquire.py`가 그래서 생겼습니다

### 아직 확인하지 못한 것

- 과제 하나, GPU 한 종류, 구성마다 세 번에서 여섯 번의 실행입니다. 다른 로봇이나 더 어려운 과제에서는 필요한 로봇 수가 달라질 수 있습니다
- 3대를 가장 유리하게 묶었을 때의 빠르기(1대의 가장 좋은 설정 대비 0.76배, 주고받는 시간이 0이어도 1.1배)는 측정값으로 계산한 추정입니다
- 더 빠른 네트워크나 한 기계 안의 GPU 여러 장에서는 주고받는 시간이 달라집니다. 재 보지 않았습니다

## 실습 종료 후 정리

실행 로그를 로컬로 가져온 뒤 Pod 3대와 network volume을 모두 삭제했습니다. `python runpod/cluster.py down`은 Pod을 지운 다음 계정에 남은 Pod 수를 다시 조회해 0이 아니면 실패로 끝납니다. network volume은 Pod을 지워도 남아 저장 비용이 계속 나가므로 `python runpod/cluster.py volume-delete`로 따로 지웁니다.

체크포인트(`*.pt`)는 가져오지 않았고 이 폴더에도 없습니다. 실행 로그 원본도 이 폴더에 넣지 않았습니다.

## 다음에 확인할 것

- 묶기 전에, GPU 한 대에 로봇을 몇 대 올릴 때 가장 빨리 도착하는지부터 재기
- 3대를 한 학습에 묶는 대신 시드와 설정을 나눠 동시에 돌렸을 때, 쓸 만한 결과를 얻기까지의 시간 비교하기
- 로봇이 GPU 한 대에 다 올라가지 않을 만큼 필요한 과제에서 다시 재기
- 같은 데이터센터의 다른 GPU 종류에서 처리량과 도착 시간 비교하기

## 참고 자료

- Rudin 외, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning" (2021) — [논문](https://arxiv.org/abs/2109.11978) · [legged_gym](https://github.com/leggedrobotics/legged_gym) · [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) · [MuJoCo](https://mujoco.org/)
- [Ray 문서](https://docs.ray.io/)
- [RunPod Global Networking 문서](https://docs.runpod.io/pods/networking)
- 발표 첫머리에 소개한 금거미 데모: [coolspeed.org/gold-spider](https://www.coolspeed.org/gold-spider/)
