# 실험·핸즈온

실험별로 폴더 하나에 설명과 코드를 모읍니다.

| 실험 | 담당자 | 상태 | 자료 |
| --- | --- | --- | --- |
| [01. Comfy API vs Runpod Serverless — 같은 H3 워크플로 비교](01-comfy-api-vs-runpod-h3/README.md) | 김진의 | 완료 | [발표 PDF](01-comfy-api-vs-runpod-h3/slides.pdf) · [블로그](https://runpod-korea-ug.pages.dev/articles/comfy-api-vs-runpod-h3/) |
| [2. RunPod을 로컬 GPU의 대안으로 쓸 수 있을까?](02-runpod-as-near-local/README.md) | coolspeed | 완료 | [HTML 발표](02-runpod-as-near-local/slides.html) · [블로그 HTML](02-runpod-as-near-local/blog.html) · [실측 결과](02-runpod-as-near-local/reports/ace-step-results.md) |
| [3. 8bit에서 4bit로 내리면 손해일까?](03-quantization-8bit-vs-4bit/README.md) | kimjaejeong | 완료 | [발표 PDF](03-quantization-8bit-vs-4bit/slides.pdf) · [결과 데이터](03-quantization-8bit-vs-4bit/results/) |
| [4. GPU 한 장으로 동시 요청을 얼마나 처리할 수 있을까?](04-gpu-concurrency-limit/README.md) | ldyoung4032 | 완료 | [HTML 발표](04-gpu-concurrency-limit/slides.html) · [PDF 발표](04-gpu-concurrency-limit/slides.pdf) · [결과 요약](04-gpu-concurrency-limit/results/round1/summary.json) |
| [5. PyTorch Day 데모 — Pod 파인튜닝 · Serverless 애니메이션 · Runpod MCP](05-pytorch-day-demo/README.md) | 김진의 | 완료 | [블로그](https://runpod-korea-ug.pages.dev/articles/pytorch-day-busan-lora/) · 재현 코드 (`train.py`, 노트북) |
| [6. GPU 3대를 빌려 Ray로 묶으면 3배 빨리 배울까?](06-ray-multi-gpu-rl/README.md) | coolspeed | 완료 | [HTML 발표](06-ray-multi-gpu-rl/slides.html) · [PDF 발표](06-ray-multi-gpu-rl/slides.pdf) · [블로그](06-ray-multi-gpu-rl/blog.md) · [실험 코드](06-ray-multi-gpu-rl/ray-warp-ppo/README.md) |
| [7. LLM 서빙 성능을 높이는 방법들, 실제로 얼마나 빨라졌나 — FP8 · prefix caching · speculative decoding · EAGLE-3](07-kanana-serving-speedup/README.md) | ldyoung4032 | 완료 | [HTML 발표](07-kanana-serving-speedup/slides.html) · [EAGLE-3 학습 기록](07-kanana-serving-speedup/results/round6-train/) |

[핸즈온 양식](../templates/hands-on.md)을 복사해 시작하세요. 한 실험을 여러 명이 함께 진행하거나, 앞선 결과를 다른 조건으로 재현해도 좋습니다.

자료에는 작성자, 실행 환경, 비용, 결과와 실습 종료 방법을 남깁니다. 부분 구현이나 실패한 실험도 확인한 범위를 적어 공유할 수 있습니다.
