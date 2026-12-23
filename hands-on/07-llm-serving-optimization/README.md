# FP8 양자화부터 EAGLE-3까지, 4가지 서빙 최적화로 얼마나 빨라질까?

- 작성자: ldyoung4032
- 리뷰어: 미정
- 상태: 완료
- 실행 확인일: 2026-12-14 ~ 2026-12-15
- 관련 Issue / 주간 기록: 미정
- 발표 자료: [HTML](slides.html)
- 앞선 실험: [4. GPU 한 장으로 동시 요청을 얼마나 처리할 수 있을까?](../04-gpu-concurrency-limit/README.md) (1차)

## 확인하려는 질문

1차에서 RTX 5090 한 장으로 Kanana 1.5 8B를 서빙할 때 요청 시간의 약 98%가 답변 생성(decode)이라는 것을 확인했습니다. decode는 토큰 하나를 만들 때마다 모델 가중치 전체를 GPU 메모리에서 읽기 때문에, 계산보다 읽기가 병목입니다. 그래서 이번에는 decode를 줄이는 방법을 한 번에 하나씩 바꾸며 측정했습니다.

| 회차 | 질문 | 바꾼 것 |
|---|---|---|
| 2차 | 읽는 양을 줄이면? | FP8 동적 양자화로 가중치를 절반 크기로 |
| 3차 | 같은 앞부분을 다시 계산하지 않으면? | 모든 요청에 붙는 시스템 프롬프트를 캐시 (prefix caching) |
| 4차 | 읽는 횟수를 줄이면? | 작은 모델(2.1B)이 짐작하고 8B가 한 번에 검증 (speculative decoding) |
| 5차 | 짐작 비용을 거의 없애면? | 8B 전용 EAGLE-3 head를 직접 학습해 짐작에 사용 |

합격 기준은 품질, 속도, 동시 처리, 비용 순서로 봅니다. 품질이 떨어지는 방법은 빨라도 채택하지 않습니다.

## 준비 환경

- Runpod 제품 유형: Pod, On-Demand, Secure Cloud
- GPU 종류와 개수: NVIDIA GeForce RTX 5090 (32GB) 1장, vCPU 약 27개 할당(AMD EPYC 9554), RAM 약 94GB
- 컨테이너 이미지·태그: `runpod/pytorch:1.5.0-cu1281-torch280-ubuntu2404` (1차와 같은 템플릿)
- 주요 라이브러리 버전:
  - 2~4차 측정: vLLM 0.26.0, PyTorch 2.11.0 (CUDA 13.0 빌드), 드라이버 595.112.07
  - 5차 학습: [speculators](https://github.com/vllm-project/speculators) 0.10.0a133, transformers 5.27.0, PyTorch 2.15.0
  - 5차 측정과 hidden state 추출: vLLM 0.35.0 (`extract_hidden_states` 기능을 쓰려고 별도 가상환경에 설치)
- 모델·데이터와 출처:
  - target: [`kakaocorp/kanana-1.5-8b-instruct-2505`](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505) (Apache-2.0)
  - draft (4차): [`kakaocorp/kanana-1.5-2.1b-instruct-2505`](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) (Apache-2.0). 8B와 토크나이저가 같은 유일한 작은 Kanana 모델입니다.
  - 부하 데이터 (2·4차): [`FreedomIntelligence/sharegpt-korean`](https://huggingface.co/datasets/FreedomIntelligence/sharegpt-korean). 저장소에는 넣지 않았습니다. [`dataset/README.md`](dataset/README.md)의 revision으로 받습니다.
  - 시스템 프롬프트 질문 (3·5차): Claude가 작성한 한국어 질문 1,012개, [`dataset/eagle/questions-claude.jsonl`](dataset/eagle/questions-claude.jsonl)
  - 생성 품질 질문 (2차): Claude가 작성한 100개, [`dataset/quality-eval/`](dataset/quality-eval/README.md)
  - EAGLE-3 학습 데이터 (5차): 질문은 Kanana 8B와 Claude가 작성, 답변은 FP8 Kanana 8B가 생성. [`dataset/eagle/train/`](dataset/eagle/train/)
- 필요한 스토리지: 측정 Pod 컨테이너 디스크 50GB, 학습 Pod 150GB (hidden state 저장에 필요)

## 예상 사용량과 비용

GPU 단가는 1차 산정 때의 콘솔 표시 가격(시간당 $1.19, 2026-11-09)을 그대로 썼고 이번에 다시 확인하지 않았습니다. 사용 시간은 측정 로그의 시작과 끝 시각이며, Pod 준비와 대기 시간은 빠져 있습니다.

| 회차 | 측정 로그 기준 시간 | 비용 (추정) |
|---|---|---|
| 2차 BF16·FP8 번갈아 3회 + 품질 답변 | 약 2.5시간 | 약 $3.0 |
| 3차 prefix caching | 약 1.5시간 | 약 $1.8 |
| 4차 speculative decoding | 약 1.4시간 | 약 $1.7 |
| 5차 hidden state 추출, 학습, 측정 | 약 1.4시간 (학습 자체는 약 13분) | 약 $1.7 |
| 합계 | 약 6.8시간 | 약 $8 (Pod 준비 시간 포함 시 더 큼) |

학습 데이터의 질문과 품질 평가용 질문을 Claude로 만든 비용은 포함하지 않았습니다.

## 실행 방법

키와 토큰은 환경변수로만 다루고 저장소에 올리지 않습니다. 프로젝트 복사, 도구 설치, 서버 시작은 [04 실험의 실행 방법](../04-gpu-concurrency-limit/README.md#실행-방법)과 같습니다. 폴더 이름만 `07-llm-serving-optimization`으로 바꿉니다. 별도 표시가 없으면 Pod의 이 폴더에서 실행합니다.

측정 조건(서버 옵션)은 모두 [`configs/experiment.toml`](configs/experiment.toml)의 `[conditions.*]`에 있습니다. `session`은 조건마다 서버를 켜고, 측정하고, 끄기를 순서를 바꿔 가며 반복합니다. 같은 명령을 다시 실행하면 끝난 측정은 건너뜁니다.

```bash
export VLLM_API_KEY=<서버에 쓸 임의의 키>
export OPENAI_API_KEY=$VLLM_API_KEY
```

### 2차: BF16과 FP8 번갈아 측정 + 품질 답변

```bash
PYTHONPATH=src python -m llm_serving_bench.session --round round3 \
  --conditions bf16,fp8 --repeats 3
```

3차부터 모든 조건에서 prefix caching을 껐습니다. 1차와 처음 2차 측정은 vLLM 기본값(켜짐)이라 같은 질문을 다시 보낼 때 prefill 일부를 건너뛰었기 때문에, 2차 결론은 이 재측정(`round3`)을 기준으로 합니다. 품질 답변은 `dataset/quality-eval/questions.jsonl`의 질문 100개에 대해 같은 명령 안에서 생성됩니다.

### 3차: 시스템 프롬프트 prefix caching

```bash
PYTHONPATH=src python -m llm_serving_bench.session --round round4-sysprompt \
  --conditions fp8,fp8-prefix --repeats 3 --bench system-prompt --levels 1,16,64,128
```

`fp8-prefix` 조건은 단계마다 캐시를 비워, 앞 단계의 질문을 다시 쓰지 않게 합니다. 캐시 비우기 API에는 `VLLM_SERVER_DEV_MODE=1`이 필요하며 설정 파일에 들어 있습니다.

### 4차: 2.1B draft로 speculative decoding

```bash
PYTHONPATH=src python -m llm_serving_bench.session --round round5-spec \
  --conditions fp8-draft-bf16-k1,fp8-draft-bf16-k2,fp8-draft-bf16-k3 --repeats 1 --levels 1,32,64,128
```

draft를 켜면 vLLM 0.26이 비동기 스케줄링을 끄고 V1 실행기를 씁니다. 같은 실행 방식의 FP8 기준선은 서버 옵션 `--no-enable-prefix-caching --quantization fp8 --no-async-scheduling`으로 따로 측정했습니다(결과 폴더 `fp8-v1-sync`). 이 조건은 Pod에서만 설정 파일에 추가해서 `configs/experiment.toml`에는 없습니다.

### 5차: EAGLE-3 head 학습과 측정

1. **학습 데이터 만들기 (로컬 또는 Pod).** 질문 생성 → 거르기 → 답변 생성 → 내보내기 순서입니다. 각 단계 설명은 [`questions.py`](src/llm_serving_bench/eagle/questions.py)와 [`answers.py`](src/llm_serving_bench/eagle/answers.py) 맨 위에 있습니다. FP8 서버가 떠 있어야 합니다.

   ```bash
   PYTHONPATH=src python -m llm_serving_bench.eagle.questions generate --base-url http://localhost:8000
   PYTHONPATH=src python -m llm_serving_bench.eagle.questions review   # 평가 질문과 비슷한 질문을 사람이 확인
   PYTHONPATH=src python -m llm_serving_bench.eagle.questions build
   PYTHONPATH=src python -m llm_serving_bench.eagle.answers generate --base-url http://localhost:8000
   PYTHONPATH=src python -m llm_serving_bench.eagle.answers export --train-size 3000 --val-size 150
   ```

   이번에 쓴 결과물은 `dataset/eagle/train/`에 들어 있어서 이 단계는 건너뛰어도 됩니다.

2. **hidden state 추출.** vLLM 0.35를 별도 가상환경에 설치하고, 8B의 중간층 출력을 파일로 저장하는 모드로 서버를 켭니다. 실제로 쓴 옵션입니다.

   ```bash
   vllm serve kakaocorp/kanana-1.5-8b-instruct-2505 --quantization fp8 --max-model-len 8192 \
     --gpu-memory-utilization 0.85 \
     --speculative_config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [2, 16, 29, 32]}}}' \
     --kv_transfer_config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "/workspace/eagle/hs-tmp"}}'
   ```

   그다음 speculators의 데이터 준비(`prepare_data`, 출력 `/workspace/eagle/prep`)와 오프라인 hidden state 생성(`generate_offline_data.py`, 3,150건)을 실행했습니다. 이 두 단계의 정확한 명령줄은 기록하지 못했습니다. speculators 문서의 EAGLE-3 오프라인 학습 예제를 따르세요.

3. **학습.** 실제 명령은 [`results/round6-train/train_command.txt`](results/round6-train/train_command.txt)에 있습니다.

   ```bash
   speculators --verifier-name-or-path kakaocorp/kanana-1.5-8b-instruct-2505 \
     --data-path /workspace/eagle/prep --hidden-states-path /workspace/eagle/prep/hidden_states \
     --save-path /workspace/eagle/checkpoints --draft-vocab-size 32000 --epochs 5 --lr 1e-4 \
     --total-seq-len 8192 --train-data-ratio 0.9524 --on-missing raise --save-best
   ```

4. **측정.** 학습한 head를 붙여 서버를 켜고, 3차와 같은 질문과 시스템 프롬프트로 측정합니다. FP8만 켠 기준선도 같은 Pod, 같은 vLLM 0.35에서 측정합니다.

   ```bash
   vllm serve kakaocorp/kanana-1.5-8b-instruct-2505 --quantization fp8 \
     --speculative-config '{"method": "eagle3", "model": "/workspace/eagle/checkpoints/checkpoint_best", "num_speculative_tokens": 3}'
   PYTHONPATH=src python -m llm_serving_bench.loadgen.system_bench --base-url http://localhost:8000 \
     --round round6-eagle3-k3 --condition fp8 --levels 1,16,64
   ```

   k=1은 `num_speculative_tokens`를 1로, 결과 폴더는 `round6-eagle3-k1`로 바꿉니다. 5차는 세 조건 모두 prefix caching이 켜진 상태(vLLM 기본값)였고 단계 사이에 캐시를 비우지 않았습니다.

## 결과 확인 방법

- 측정 결과는 `results/<round>/<condition>/concurrency/concurrency-<동시 요청>-rep<n>.json`에 쌓입니다. `vllm bench serve` 형식이며 TTFT, TPOT, 요청 시간, 처리량이 들어 있습니다.
- 요약과 비용 계산은 `PYTHONPATH=src python -m llm_serving_bench.analysis.report`로 만듭니다.
- speculative decoding의 적중률은 서버의 Prometheus 지표(`vllm:spec_decode_*`)에서 계산합니다.
- 테스트: `uv run --with pytest pytest -q` (GPU 없이 실행되며, 가짜 서버로 데이터 생성 단계 전체를 확인합니다).

저장소에는 요약(`results/round2-fp8/summary.json`)과 학습 기록(`results/round6-train/`)만 넣었습니다. 요청별 원본 결과는 회차마다 수십~수백 MB라 넣지 않았습니다. 학습한 head 가중치(1.8GB)도 넣지 않았습니다.

## 결과와 시행착오

### 공통 측정 조건

- RTX 5090 1장, temperature 0, 모든 측정에서 실패한 요청 0건
- 부하 도구는 GPU와 같은 Pod에서 실행 (네트워크 지연 미포함)
- TPOT은 토큰 하나를 만드는 시간, TTFT는 첫 토큰까지의 시간입니다. 모두 p50(중앙값)입니다.

### 2차: FP8 양자화 (측정값, BF16·FP8 번갈아 3회 평균)

- TPOT 25~42% 단축, 처리량 34~72% 증가 (동시 1~256)
- 생성 품질: 질문 100개에 대한 두 모델의 답변을 블라인드로 짝지어 비교했을 때 87%가 동등한 품질이었습니다.
- 두 모델의 답변이 글자까지 같은 경우는 100개 중 17개뿐이었습니다. 표현은 달라졌지만 품질 차이는 보이지 않았습니다.

### 3차: 시스템 프롬프트 prefix caching (측정값, FP8, 3회 평균)

입력 약 118토큰 중 시스템 프롬프트 약 48토큰을 재사용해 캐시 적중률은 약 40%였습니다.

| 동시 요청 | TTFT p95 (끔 → 켬) | TPOT p50 (끔 → 켬) | 요청 시간 p50 (끔 → 켬) | 처리량 tok/s (끔 → 켬) |
|---|---|---|---|---|
| 1 | 27.9 → 33.3ms | 6.34 → 6.34ms | 1.03 → 1.03초 (0%) | 160 → 160 |
| 16 | 107.5 → 87.9ms | 7.02 → 6.96ms | 1.37 → 1.34초 (−2%) | 2,187 → 2,204 |
| 64 | 150.1 → 131.7ms | 10.57 → 9.79ms | 2.07 → 1.91초 (−8%) | 5,777 → 6,147 |
| 128 | 433.9 → 312.4ms | 16.11 → 14.84ms | 3.13 → 2.86초 (−9%) | 7,337 → 7,906 |

한가할 때는 효과가 없고, 붐빌수록 효과가 커졌습니다. 요청이 몰리면 prefill이 decode와 GPU를 나눠 쓰는데, 그 계산을 건너뛰어 TPOT과 처리량까지 좋아졌습니다.

### 4차: 2.1B draft로 speculative decoding (측정값, 조건별 1회)

| 동시 요청 | FP8만 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| 1 | 6.2ms | 6.7ms (+8%) | 7.0ms (+13%) | 7.5ms (+20%) |
| 32 | 7.7ms | 10.7ms (+39%) | 11.1ms (+44%) | 11.2ms (+46%) |
| 64 | 10.1ms | 15.6ms (+54%) | 17.0ms (+69%) | 17.7ms (+75%) |
| 128 | 15.5ms | 27.9ms (+80%) | 29.0ms (+87%) | 30.1ms (+94%) |
| target 1회당 얻는 토큰 | 1 | 1.78 | 2.39 | 2.86 |

TPOT p50입니다. 첫 번째 짐작의 적중률은 78%로 높았지만 모든 조건에서 느려졌습니다. 같은 실행 방식(V1, 동기 스케줄링)의 FP8 기준선과 비교해도 −2%, +23%, +34%, +56%(동시 1, 32, 64, 128)였습니다.

동시 1에서 한 라운드에 1.78토큰을 얻으므로 라운드가 11.0ms보다 짧아야 이득인데, 실제로는 12.0ms였습니다. target 실행 6.2ms에 draft 실행 3.6ms가 더해졌기 때문입니다. draft 한 번의 비용이 target의 절반을 넘으면 많이 맞혀도 남는 것이 없습니다.

### 5차: EAGLE-3 head 직접 학습 (측정값, 1회)

**학습:** 8B 전용 EAGLE-3 head(층 1개)를 학습 대화 3,150개(학습 3,000, 검증 150)로 5 epoch 학습했습니다. RTX 5090 1장에서 약 13분 걸렸습니다. Kanana 1.5 8B용 EAGLE-3 head는 2026-12-14 기준 Hugging Face에 공개된 것이 없었습니다.

**측정:** 같은 Pod, vLLM 0.35, 3차와 같은 질문과 시스템 프롬프트입니다. 세 조건 모두 prefix caching이 켜져 있었습니다.

| 동시 요청 | 지표 | FP8만 | + EAGLE-3 k=1 | + EAGLE-3 k=3 |
|---|---|---|---|---|
| 1 | 요청 시간 p50 | 1.26초 | 0.90초 (−29%) | 0.85초 (−33%) |
| 1 | 처리량 tok/s | 162 | 209 (+29%) | 213 (+31%) |
| 16 | 요청 시간 p50 | 1.38초 | 1.19초 (−14%) | 1.28초 (−7%) |
| 16 | 처리량 tok/s | 2,221 | 2,565 (+15%) | 2,529 (+14%) |
| 64 | 요청 시간 p50 | 2.01초 | 2.18초 (+8%) | 2.78초 (+38%) |
| 64 | 처리량 tok/s | 5,937 | 5,653 (−5%) | 4,456 (−25%) |

첫 번째 짐작의 적중률은 약 43%로 2.1B draft보다 낮았지만, 처음으로 이득이 났습니다.

**왜 이번에는 이득이 났나 (k=1)**

속도 배율 ≈ (1 + α) ÷ (1 + c). α는 짐작 적중률, c는 draft 한 번 시간을 target 한 번 시간으로 나눈 값입니다.

| 방법 | α | c | 배율 |
|---|---|---|---|
| 2.1B draft (4차) | 0.78 | 0.57 | 1.13배 |
| EAGLE-3 (5차) | 0.43 | 약 0.08 (추정) | 1.32배 |

EAGLE-3의 c는 동시 1의 실측 TPOT에서 역산한 추정값입니다. 덜 맞혀도 거의 공짜라 더 많이 남았습니다. 반대로 동시 64처럼 붐비면 짐작을 검증하는 비용이 커져 이득이 사라졌습니다.

### 결론

| 방법 | 결과 | 판단 |
|---|---|---|
| FP8 양자화 | TPOT −25~42%, 처리량 +34~72%, 품질 차이 없음 | 채택 |
| 시스템 프롬프트 캐시 | 동시 1 효과 없음, 동시 128 요청 시간 −9% | 켜 두는 것이 이득 |
| speculative decoding (2.1B draft) | 모든 조건에서 느려짐 (vLLM 0.26) | 채택 안 함 |
| EAGLE-3 (직접 학습) | 동시 1 요청 시간 −29~33%, 동시 64는 k=1에서 +8% | 동시 요청이 적을 때만 |

가장 확실한 이득은 FP8이었습니다. speculative decoding은 적중률보다 짐작 비용이 결과를 갈랐고, 비용이 거의 없는 EAGLE-3에서 처음 이득이 나왔습니다.

### 시행착오

| 문제 | 원인 | 조치 |
|---|---|---|
| 1차·2차 측정이 실제보다 빠르게 나옴 | prefix caching 기본값이 켜져 있어, 같은 질문을 다시 보낸 단계가 prefill 일부를 건너뜀 | 3차부터 모든 조건에서 끄고 2차를 번갈아 3회로 재측정 |
| 처음 3차 측정이 의도와 다름 | 시스템 프롬프트 없는 ShareGPT로 측정해서, 확인하려던 시스템 프롬프트 캐시 효과가 드러나지 않음 | Claude가 쓴 질문 1,012개 + 시스템 프롬프트로 다시 측정 (`--bench system-prompt`) |
| draft 조건만 다른 실행 방식으로 측정됨 | vLLM 0.26이 draft model 사용 시 V1 실행기 + 동기 스케줄링으로 바뀜 | 같은 방식의 FP8 기준선(`fp8-v1-sync`)을 추가 측정 |

### 아직 확인하지 못한 부분

- 4차와 5차는 조건별 1회 측정입니다. 3회 반복한 2·3차보다 흔들림이 클 수 있습니다.
- 4차(vLLM 0.26, ShareGPT, prefix caching 끔)와 5차(vLLM 0.35, 시스템 프롬프트 질문, prefix caching 켬)는 버전과 조건이 달라 직접 비교할 수 없습니다. 각자의 FP8 기준선 대비 변화로만 비교했습니다.
- EAGLE-3 head의 검증 적중률이 5 epoch에서도 오르는 중이었습니다. 더 학습하면 결과가 달라질 수 있습니다.
- FP8 draft(`fp8-draft-fp8-*`)는 설정만 만들고 측정하지 않았습니다.
- 품질은 2차(BF16 vs FP8)에서만 비교했습니다. speculative decoding은 이론상 출력이 같아야 하지만 직접 확인하지 않았습니다.

## 실습 종료 후 정리

Pod의 컨테이너 디스크는 Pod를 멈추면 지워지므로 결과를 먼저 로컬로 복사합니다. 로컬에서 실행합니다. 학습 Pod에서는 `/workspace/eagle/checkpoints`도 함께 복사합니다.

```bash
ssh <pod> "tar -czf - -C /workspace/07-llm-serving-optimization results" | tar -xzf - -C .
```

시작 로그에 API 키가 찍힐 수 있으니, 서버 로그를 보관하거나 공유하기 전에 `non-default args` 줄을 지웁니다. 복사를 확인한 뒤 RunPod 콘솔에서 Pod를 **Terminate**합니다. Network Volume은 쓰지 않았습니다.

## 다음에 확인할 것

- 동시 요청 수에 따라 draft length(k)를 바꾸는 설정
- EAGLE-3 head 추가 학습 (5 → 15 epoch)
- 2.1B draft를 같은 조건(vLLM 0.35, 시스템 프롬프트 질문)에서 다시 비교하고 반복 측정
- 학습한 head를 Hugging Face에 공개

## 참고 자료

- [vLLM Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode.html)
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)
- [speculators](https://github.com/vllm-project/speculators)
- [EAGLE-3 논문 (Li et al., 2025)](https://arxiv.org/abs/2503.01840)
