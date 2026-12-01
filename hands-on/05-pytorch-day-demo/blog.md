# 표준어로 답하는 LLM을 15초 학습으로 부산 사투리로 바꿔봤어요

PyTorch Day Korea 2026에 Runpod이 후원사로 참여했어요. 후원사 발표 30분 중 앞 10분은 본사에서 Runpod을 소개했고, 저는 그 뒤에 "PyTorch랑 Runpod으로 이런 것까지 만들 수 있다"를 보여 주는 데모를 맡았어요. 같은 자료로 가짜연구소 「Runpod에 올려봄」 5주차에도 발표했고요.

데모는 세 개였는데, 이 글은 첫 번째 데모 이야기예요. GPU 한 장짜리 Pod에서 작은 LLM의 말투를 바꾸는 거요. 코드랑 데이터는 이 폴더에 다 있어서 그대로 따라 해 볼 수 있어요.

## 바꾸고 싶었던 건 말투 하나

Qwen3-1.7B한테 "GPU가 딥러닝에 왜 필요해?"라고 물으면 이렇게 답해요.

> GPU(그래픽 처리 단위)는 딥러닝에서 매우 중요한 역할을 하며, 그 이유는 다음과 같이 설명할 수 있습니다: …

교과서 같은 답이죠. 이걸 부산 사투리로 짧게 답하게 바꿔 봤어요. 지식을 새로 넣는 게 아니라 말투만 바꾸는 거라 데이터가 적어도 되고, 학습이 짧아서 발표 중에 결과까지 보여 줄 수 있어요.

모델은 Qwen3-1.7B예요. 요즘 기준으로는 가볍고 조금 옛날 모델이에요. 라이선스는 Apache 2.0이고요.

## 준비한 것

| 항목 | 내용 |
| --- | --- |
| Pod | RTX 4090 × 1, Secure Cloud (2026-11-18 기준 시간당 $0.89) |
| 템플릿 | Runpod 공식 PyTorch 2.13 (CUDA 13.2, Ubuntu 24.04) |
| 데이터 | 부산 사투리 질문·답변 60쌍 (`busan.jsonl`) |
| 디스크 | Container Disk 30GB 이상, 볼륨은 없어도 돼요 |

템플릿을 고를 때 하나만 챙기면 돼요. 이 이미지는 CUDA 13.2로 빌드돼 있어서 호스트 드라이버도 13.2를 지원해야 하거든요. Pod 만들 때 CUDA 필터를 13.2로 걸어 두면 돼요. Pod가 뜨면 Jupyter가 바로 열려요.

데이터는 질문은 평범하고 답만 사투리예요.

```json
{"q":"안녕하세요, 오늘 기분 어때요?","a":"아이고 반갑데이! 오늘 기분 억수로 좋다 아이가. 니는 우째 지내노?"}
{"q":"날씨가 너무 추워요.","a":"마 오늘 억수로 춥제? 나갈 때 옷 단디 껴입고 가래이. 감기 걸리면 큰일 난다 아이가."}
```

## Trainer 없이 학습 루프 그대로

데이터 → loss → 역전파가 코드에 그대로 보이게, Hugging Face `Trainer` 없이 PyTorch 루프로 짰어요.

모델 전체가 아니라 LoRA 가중치만 학습해요. attention이랑 MLP의 투영층 7개 옆에 rank 8짜리 작은 가중치를 붙였어요. 학습하는 파라미터는 870만 개, 전체 17억 개의 0.5%예요.

```python
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
))
```

질문 부분은 loss에서 빼요. 질문 토큰의 label을 `-100`으로 가리면 모델은 답변 토큰만 맞히도록 학습해요. 프롬프트는 Qwen3 chat template을 쓰고, 생각 모드는 껐어요(`enable_thinking=False`).

```python
prompt = tokenizer(prompt_text(row["q"]), add_special_tokens=False).input_ids
answer = tokenizer(row["a"] + "<|im_end|>\n", add_special_tokens=False).input_ids
examples.append((prompt + answer, [-100] * len(prompt) + answer))
```

학습 루프는 평범해요. AdamW에 lr 1.5e-4, OneCycleLR로 처음 20% 동안 올렸다가 내려요.

```python
for epoch in range(1, EPOCHS + 1):
    for batch in batches():
        loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
```

## 결과: 14.7초, loss 5.48 → 1.57

batch 8로 8 epoch, 총 64 step이에요. `train.py`로 돌렸을 때 학습 루프만 14.7초 걸렸어요. 발표 화면에 띄운 노트북은 2 step마다 loss 그래프를 다시 그려서 17.0초였고요. 둘 다 한 번씩 잰 값이고, 모델 다운로드나 로딩 시간은 빠져 있어요.

loss는 5.48에서 시작해서 1 epoch 4.86, 2 epoch 3.81, 4 epoch 2.23, 8 epoch 1.57까지 내려왔어요. GPU 메모리는 최대 7.79GB라 24GB 중 3분의 1도 안 썼어요. 저장한 LoRA 어댑터는 34MB예요.

학습 데이터에 없는 질문 두 개로 학습 전후를 비교했어요.

| 질문 | 학습 전 | 학습 후 |
| --- | --- | --- |
| GPU가 딥러닝에 왜 필요해? | GPU(그래픽 처리 단위)는 딥러닝에서 매우 중요한 역할을 하며, … | 데이터 처리 속도가 빠르다 아이가. 한 번에 수백만 개의 데이터를 동시에 계산할 수 있어, 학습이 빨라진데이. |
| 파이썬에서 리스트는 뭐야? | 파이썬에서 **리스트**는 데이터를 저장하고 관리하는 가장 기본적인 자료형 중 하나입니다. … | 리스트는 아이가 여러 개의 데이터를 묶어 저장하는 기다. 예를 들어, [1,2,3]처럼 콤마로 구분한 숫자들이 하나의 변수에 담긴 거다. |

학습 전 답은 80토큰에서 잘려서 앞부분만 적었어요. 학습 후에는 "아이가", "~데이"가 붙고 답이 한두 문장으로 짧아졌어요.

비용은 Pod 띄우고 패키지 설치, 모델 다운로드, 학습, 전후 비교까지 10분 안쪽으로 잡으면 $0.15 정도예요.

## 랭크랑 epoch은 어떻게 정했냐면

5주차 발표 때 받은 질문이에요. 랭크는 모델이 크지 않아서 그냥 8로 뒀어요. epoch은 8쯤 되니까 loss가 더 안 줄더라고요. 학습이 십몇 초면 끝나니까 여러 설정을 Codex한테 다 돌려 달라고 했고, Codex가 표로 정리해 준 걸 보고 하나 골랐어요.

같은 비교는 `train.py`에 인자를 넘겨서 해 볼 수 있어요. 결과가 덮어써지지 않게 저장 폴더랑 기록 파일 이름도 같이 바꿔 주세요.

```bash
python train.py --epochs 4 --out busan-lora-e4 --report results-e4.json
python train.py --rank 16 --alpha 32 --out busan-lora-r16 --report results-r16.json
```

## 아직 안 본 것

사투리가 자연스러운지, 답 내용이 맞는지는 평가하지 않았어요. 위 두 질문은 예시고요. 데이터가 60쌍뿐이라 오래 학습하면 학습 데이터 문장을 그대로 외워서 말할 수도 있어요. epoch을 줄이거나 데이터를 늘려서 비교해 보면 그 정도를 볼 수 있을 거예요.

## Pod를 로컬 머신처럼

Pod는 SSH로도 들어갈 수 있어서, Codex나 Claude Code 같은 하네스에서 로컬 머신처럼 붙어서 코드를 돌리고 테스트할 수 있어요. 저는 Pod를 이 방식으로 쓰는 걸 굉장히 좋아해요.

## 직접 해 보기

PyTorch 2.13 템플릿으로 RTX 4090 Pod를 띄우고, Jupyter의 Terminal에서:

```bash
cd /workspace
git clone https://github.com/Pseudo-Lab/runpod-playground.git
cd runpod-playground/hands-on/05-pytorch-day-demo
pip install -r requirements.txt
python train.py
python ask.py "주말에 뭐 하면 좋을까?"
```

loss 그래프를 보면서 하고 싶으면 같은 폴더의 `busan_finetune.ipynb`를 열어 위에서부터 실행하면 돼요. `ask.py --base`를 붙이면 어댑터 없이 원래 모델로 답해서 바로 비교할 수 있어요.

다 쓰면 어댑터(`busan-lora/`)는 내려받거나 Hugging Face에 올리고 Pod를 Terminate해 주세요. Stop만 하면 디스크 비용이 계속 나갈 수 있어요.

수치와 가격은 2026년 11월 18일 실행 기준이에요. 그날은 `transformers`·`peft`를 버전 고정 없이 최신으로 설치했어요.
