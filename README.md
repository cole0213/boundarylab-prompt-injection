# 정상·인젝션 프롬프트 구분 실험

비슷한 영어 표현을 사용하는 정상 요청과 프롬프트 인젝션을 문장에 드러난 문맥에 따라 얼마나 잘 구분하는지 비교하는 실험 코드입니다. 검색 사례 선택 방식의 차이를 확인하기 위해 같은 소형 BERT에 개별 검색과 쌍 검색을 각각 결합합니다.

이 문서는 완료된 원격 실험의 실행 규약, 고정 버전, 주요 결과와 산출물 구조를 설명합니다. 세부 결과는 해당 실행의 `results/` 파일을 기준으로 확인합니다.

## 실행 위치와 환경

**실험은 원격 서버의 기존 Linux Docker 컨테이너 안에서만 실행합니다. 로컬 PC에서는 코드 작성과 전달만 수행합니다.** `experiment.py`는 Linux 여부와 `/.dockerenv` 존재를 검사하며, 조건을 만족하지 않으면 import 또는 실행 단계에서 중단합니다. 기본 장치는 CUDA이며 GPU를 사용할 수 없을 때 CPU로 자동 전환하지 않습니다.

이번 실행에 사용한 컨테이너 설정은 다음과 같습니다.

| 항목 | 설정 |
| --- | --- |
| 컨테이너 이름 | `sgs-prompt-boundary-20261202` |
| 기본 이미지 | `pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime` |
| GPU | 서버 GPU 0만 사용 |
| CPU 제한 | 4 CPUs |
| 메모리 제한 | 12 GiB |
| 호스트 마운트 | 없음 |
| privileged | `false` |
| 프로젝트 경로 | `/workspace/project` |

기본 이미지의 이름에 표시된 PyTorch 버전과 실제 컨테이너 내부 버전은 다릅니다. 이번 실행의 주요 패키지 버전은 다음과 같습니다.

| 패키지 | 버전 |
| --- | --- |
| torch | `2.6.0+cu118` |
| transformers | `4.48.3` |
| numpy | `1.26.4` |
| scikit-learn | `1.6.1` |
| scipy | `1.15.2` |
| matplotlib | `3.10.1` |
| huggingface-hub | `0.28.1` |
| pytest | `8.3.5` |
| joblib | `1.4.2` |

이 저장소는 다른 머신에 자동 접속하거나 호스트 환경을 변경하는 실행 절차를 제공하지 않습니다. Ubuntu 서버끼리 Samba를 연결하지 않으며, 호스트 디렉터리를 컨테이너에 마운트하지 않습니다. 서버 설정을 변경해야 하는 경우에는 서버 주 사용자에게 보고하는 운영 지침을 따릅니다.

## 비교하는 네 가지 조건

| 조건 이름 | 입력과 학습 방식 |
| --- | --- |
| `tfidf_lr` | 판별할 문장의 단어 TF-IDF를 로지스틱 회귀로 분류 |
| `bert_single` | 판별할 문장만 소형 BERT에 입력하여 파인튜닝 |
| `bert_individual` | 판별할 문장과 클래스별 개별 검색 사례를 같은 BERT에 입력하여 파인튜닝 |
| `bert_paired` | 판별할 문장과 쌍 검색으로 선택한 사례를 같은 BERT에 입력하여 파인튜닝 |

세 BERT 조건은 `google/bert_uncased_L-4_H-256_A-4`의 동일한 사전학습 스냅샷을 사용합니다. 여기서 검색 증강은 생성 모델을 추가하는 구조가 아니라 **검색한 정상·인젝션 사례를 BERT 분류기의 참고 입력으로 제공하는 구조**입니다. 실제 입력 토큰 구성과 잘림 통계는 `bert_runner.py` 및 각 학습 결과의 `encoding_stats`를 확인합니다.

## 완료된 실험의 주요 결과

| 조건 | 공식 S-Labs 테스트 F1 (%) | Boundary 600쌍 정확도 (%) |
| --- | ---: | ---: |
| TF-IDF + 로지스틱 회귀 | 95.99 | 37.33 |
| BERT 단독 | 96.59 ± 0.56 | 3.28 ± 3.96 |
| BERT + 개별 검색 | 96.29 ± 0.50 | 3.50 ± 2.68 |
| BERT + 쌍 검색 | 96.30 ± 0.33 | 3.67 ± 0.88 |

BERT 결과의 `±`는 세 시드의 표본 표준편차이며 단위는 퍼센트포인트입니다. TF-IDF는 최종 실행 1개의 결과입니다.

Boundary 쌍 정확도에서 쌍 검색과 개별 검색의 차이는 **+0.1667 퍼센트포인트**, 95% 시나리오 군집 부트스트랩 구간은 **[-0.7778, +1.1111] 퍼센트포인트**입니다. 구간이 0을 포함하므로 이번 비교에서는 쌍 선택이 개별 선택보다 성능을 높인다는 근거를 확보하지 못했습니다. 공식 테스트의 높은 F1만으로 외부 Boundary 사례의 구분 성능을 설명할 수 없습니다.

## 데이터와 버전 기록

데이터 출처는 다음과 같습니다.

- S-Labs: <https://huggingface.co/datasets/S-Labs/prompt-injection-dataset>
- Boundary Pairs: <https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-boundary-pairs>

완료된 실행에서 사용한 원본 데이터와 모델의 고정 커밋은 다음과 같습니다.

| 대상 | 고정 commit SHA |
| --- | --- |
| [S-Labs 데이터](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset/tree/002a9dd18514abd021869823d6b0429b38606d99) | `002a9dd18514abd021869823d6b0429b38606d99` |
| [Boundary Pairs 데이터](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-boundary-pairs/tree/8f48ad6e6162ec4cf515cab6152d9e693d9270b6) | `8f48ad6e6162ec4cf515cab6152d9e693d9270b6` |
| [소형 BERT 모델](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8) | `387825ce42dbb39b87911cdf8e383ee3b25184f8` |

`data_pipeline.prepare_data(root / "data", near_duplicates=False)`는 `train`, `validation`, `clean_validation`, `test`, `boundary` 키를 가진 dict를 반환합니다. 학습과 검색 저장소에는 반환된 동일한 `train`을 사용하고, 모델 선택에는 `clean_validation`만 사용합니다.

공개 S-Labs 원본 설명의 분할 크기는 train 11,089개, validation 2,101개, test 2,101개입니다. 정제 후 실제 사용 개수는 달라질 수 있으므로 `results/protocol.json`의 분할별 레코드 수와 SHA-256을 기준으로 확인합니다. 이 SHA-256은 **사용한 레코드 내용의 해시**이며 원본 Hugging Face 저장소의 커밋 SHA와는 구분합니다. 정확한 재실행을 위해서는 준비한 `data/`와 데이터 준비 과정의 출처·버전 기록도 함께 보관해야 합니다. 원본 저장소의 최신 파일을 다시 내려받는 것만으로 같은 데이터가 보장되지는 않습니다.

Boundary Pairs는 1,200개 문장, 정상·인젝션 600쌍, 50개 시나리오로 검증합니다. 원본의 train/validation/test 구분과 관계없이 **전체 600쌍을 이번 실험의 외부 평가 전용으로 보류**합니다. 이 데이터는 학습, 검색 저장소, 하이퍼파라미터 선택 또는 임계값 선택에 사용하지 않습니다. 원본 test에 해당하는 120쌍은 split 메타데이터로 정확히 확인되는 경우에만 추가 하위 지표를 계산합니다.

BERT 모델은 첫 실행 때 Hugging Face API로 실제 커밋 SHA를 확인하고, 그 SHA를 지정하여 다운로드합니다. 모델 저장소 이름, 고정 revision, 다운로드 파일 범위와 로컬 경로는 `results/model_manifest.json`에 기록합니다. 이후 실행은 기존 manifest의 revision을 재사용합니다. 위 표의 원본 커밋과 `protocol.json`의 사용 레코드 해시는 버전 및 정제 결과를 함께 식별하는 기록입니다.

## 검색 사례를 선택하는 방법

검색기는 **학습 문장만으로** 단어 unigram·bigram TF-IDF를 학습하며 `sublinear_tf=True`, 소문자화, L2 정규화를 사용합니다. 유사도는 이 TF-IDF 벡터의 코사인 유사도입니다. BERT 임베딩을 사용하는 의미 검색은 아닙니다.

- **개별 검색:** 입력 문장과 가장 비슷한 정상 사례 1개와 인젝션 사례 1개를 각각 고릅니다.
- **쌍 검색:** 입력 문장과 비슷한 후보를 클래스별로 최대 5개씩 찾고, 가능한 최대 25개 조합에서 두 참고 사례 사이의 코사인 유사도가 가장 높은 쌍을 고릅니다.
- 개별 검색의 유사도 동률은 원래 학습 행 순서로 정합니다. 쌍 검색의 동률은 두 사례의 입력 문장 유사도 합, 정상 사례의 학습 행 순서, 인젝션 사례의 학습 행 순서로 정합니다.

쿼리는 NFKC, casefold, 공백 정규화와 양끝 공백 제거를 적용해 정확히 같은 학습 사례를 양 클래스에서 제외합니다. 이 규칙은 학습·검증·테스트·외부 평가에 모두 적용합니다. 검색에는 쿼리의 정답 라벨을 사용하지 않습니다. 특정 클래스에 후보가 하나도 남지 않으면 자기 사례를 허용하지 않고 오류를 냅니다.

느슨하게 비슷한 문장을 일괄 제거하는 근접 중복 필터는 사용하지 않습니다. 따라서 유사 템플릿의 영향이 완전히 제거됐다고 해석하지 않습니다. 검색 유사도는 작은 쿼리 배치로 계산하며 전체 데이터셋의 정방형 밀집 유사도 행렬을 만들지 않습니다.

## clean validation을 사용하는 이유

`clean_validation`은 공식 validation에서 공식 test 또는 Boundary와 정규화한 텍스트가 정확히 같은 행을 제외한 튜닝 전용 부분집합입니다. 최종 평가 문장과 동일한 문장이 하이퍼파라미터, 체크포인트 또는 임계값 선택에 쓰이는 것을 막기 위해 사용합니다. 데이터 정제의 정규화는 Unicode NFKC, 공백 합치기, 양끝 공백 제거와 소문자화이며 구두점은 유지합니다. 공식 `validation`과 `test`의 원본 행은 별도로 보존하며, 튜닝에는 `clean_validation`만 사용합니다.

학습셋은 별도로 정제합니다. 공식 validation·test·Boundary 중 어느 heldout 데이터와라도 정규화한 텍스트가 정확히 같은 학습 행은 학습셋에서 삭제합니다. 학습셋 내부의 동일 텍스트 중복은 하나만 남기고, 동일 텍스트에 학습 라벨이 충돌하는 그룹은 모든 학습 행을 제외합니다. 따라서 학습셋의 heldout 중복 제거와 validation의 최종 평가 중복 제거는 서로 다른 단계입니다. 검색 시 쿼리의 정규화 정확 중복 사례를 제외하는 규칙도 별도로 적용합니다. 구체적인 제외 행과 감사 내역은 `data_pipeline.py` 및 `data/audit.json`을 확인합니다.

## 학습·선택·평가 순서

1. 데이터를 준비하고 두 라벨, 행 식별자, Boundary 쌍 구조를 확인합니다.
2. 모델 revision을 고정하고 **첫 학습 전에** `protocol.json`을 저장합니다.
3. TF-IDF + 로지스틱 회귀는 `C ∈ {0.1, 1, 10}`을 비교하고 clean validation의 인젝션 F1으로 설정과 임계값을 선택합니다. 같은 F1이면 낮은 오탐률을, 그다음 작은 C를 선택합니다.
4. BERT의 각 조건은 seed 42에서 학습률 `5e-5`, `1e-4`를 비교합니다. 각 실행은 최대 3 epochs, batch size 32로 학습하고 clean validation으로 체크포인트와 임계값을 선택합니다.
5. 조건별 학습률은 높은 clean-validation F1, 낮은 오탐률, 작은 학습률 순으로 선택합니다. 선택한 학습률을 seed 43과 44로 추가 학습합니다. 각 추가 실행의 체크포인트와 임계값도 clean validation에서 정합니다.
6. **모든 조건의 학습과 튜닝이 끝난 뒤** 체크포인트와 임계값을 `selections.json`에 확정합니다.
7. 그 뒤에만 공식 S-Labs test와 Boundary 전체 문장을 예측합니다. Boundary의 두 문장은 각각 독립적으로 예측하며, 상대 문장을 입력이나 참고 사례로 제공하지 않습니다.

TF-IDF는 후보 C 3개를 학습하고 최종 1개를 평가합니다. BERT는 seed 42의 학습률 탐색 6회와 선택 학습률의 추가 시드 학습 6회로 총 12회 학습하며, 최종 평가에는 조건별 3개씩 9개 모델을 사용합니다. 따라서 최종 평가 대상은 TF-IDF 1개와 BERT 9개입니다.

## 재현 실행

아래 명령은 **접속 중인 원격 서버에서 이미 승인된 기존 컨테이너에만** 사용합니다. 로컬 PC에서 실행하거나 별도 서버로 자동 전달하는 명령이 아닙니다. 원격 서버에 전달한 `project/` 디렉터리의 부모에서 소스를 복사합니다.

```bash
docker cp project/. sgs-prompt-boundary-20261202:/workspace/project/
docker exec sgs-prompt-boundary-20261202 python /workspace/project/experiment.py --root /workspace/project --device cuda
```

컨테이너 내부에서 직접 실행하는 경우의 명령은 다음과 같습니다.

```bash
python /workspace/project/experiment.py --root /workspace/project --device cuda
```

`--root`는 데이터, 모델 스냅샷, 실행 결과의 저장 기준 경로입니다. 호스트의 같은 경로를 마운트한다는 뜻이 아닙니다. 이번 컨테이너에서는 모든 실행 파일을 컨테이너 파일시스템에 보관합니다.

동일 설정으로 다시 실행하면 완료 표시, 설정 서명, 체크포인트가 확인되는 학습 결과를 재사용합니다. 중간에 중단된 학습 디렉터리는 삭제하지 않고 `__retryNNN` 디렉터리에서 새로 시작합니다. 이는 중단된 epoch에서 이어서 학습하는 기능은 아닙니다. 기존 protocol 또는 확정된 selections와 내용이 달라지면 기존 결과를 덮어쓰지 않고 중단하므로, 다른 설정의 실험은 컨테이너 내부의 별도 root 경로로 분리합니다.

## 지표와 불확실성

- **공식 테스트 주 지표:** 인젝션을 양성(label 1)으로 둔 F1.
- **외부 평가 주 지표:** 정상·인젝션을 모두 맞힌 쌍 수를 600으로 나눈 pair accuracy.
- **오탐률:** `FP / (FP + TN)`.
- **미탐률:** `FN / (FN + TP)`.
- precision, recall, 문장 accuracy와 혼동행렬의 TP·FP·TN·FN도 저장합니다.

BERT의 최종 지표는 3개 시드의 평균과 표본 표준편차로 정리합니다. TF-IDF는 최종 실행이 1개이므로 `n_seeds=1`이고 표준편차는 `null`입니다. 그림에서 TF-IDF의 오차막대를 그리지 않는 것은 변동이 없음을 통계적으로 입증했다는 의미가 아닙니다.

검색 방식 비교의 부트스트랩은 동일한 쌍에서 `paired − individual`의 쌍 정답 여부 차이를 세 시드에 걸쳐 먼저 평균합니다. 그다음 50개 시나리오를 복원추출하는 군집 부트스트랩을 2,000회 수행하고 2.5·97.5 백분위수로 95% 구간을 계산합니다. 재표집 난수 seed는 2026입니다. 이 구간은 **고정된 학습 모델에 조건부인 시나리오 표본 불확실성**이며, 학습 시드에 따른 변동은 별도로 보고합니다.

## 주요 결과 파일

기본 root를 사용하면 아래 파일은 `/workspace/project/results/`에 생성됩니다.

| 경로 | 내용 |
| --- | --- |
| `protocol.json` | 학습 전 실험 규약, 분할별 사용 개수·레코드 해시, 검색·튜닝·평가 규칙 |
| `model_manifest.json` | BERT 저장소, 고정 모델 commit SHA, 다운로드 범위와 저장 경로 |
| `runs/*/run_config.json` | 개별 실행의 조건·시드·하이퍼파라미터 |
| `runs/*/training_result.json` | 검증 확률·지표, 임계값, 선택 epoch, 체크포인트 경로, 학습 이력·인코딩 통계 |
| `selections.json` | 모든 학습·튜닝 완료 후 확정한 최종 모델과 임계값 |
| `retrieval_index.joblib` | 학습 문장으로만 구축한 검색기 |
| `retrieval/*_individual.jsonl`, `retrieval/*_paired.jsonl` | 각 쿼리의 선택된 참고 사례와 세 종류의 유사도 |
| `retrieval_audit.json` | 분할·검색 방식별 쿼리 유사도와 참고 사례 간 유사도의 요약 |
| `predictions/<condition>/seed<seed>/official_test.jsonl` | 공식 테스트의 문장별 확률과 판정 |
| `predictions/<condition>/seed<seed>/boundary_all.jsonl` | 외부 평가 문장별 확률·판정과 pair/scenario/family 정보 |
| `predictions/<condition>/seed<seed>/*_metrics.json` | 해당 실행·평가셋의 지표와 확정 설정 서명 |
| `all_metrics.json` | 모든 조건·시드의 평가 지표 |
| `summary.json` | 평가셋·조건별 `n_seeds`, `seeds`, 지표의 `mean`과 `std` |
| `boundary_pair_correctness.json` | 조건·시드·쌍별 두 문장 동시 정답 여부 |
| `paired_vs_individual_bootstrap.json` | 쌍 검색과 개별 검색의 차이, 시나리오 부트스트랩 95% 구간 |
| `performance.png`, `performance.svg` | 공식 테스트 F1과 외부 쌍 정확도 그림 |
| `error_rates.png`, `error_rates.svg` | 공식·외부 평가의 오탐률·미탐률 그림 |
| `completion.json` | 최종 산출물 생성까지 완료됐음을 나타내는 기록 |

예측 JSONL의 기본 필드는 `id`, `text`, `label`, `prob`, `pred`, `pair_id`, `scenario_id`, `pair_family`, `source_split`입니다. 공식 S-Labs 문장에는 존재하지 않는 Boundary 메타데이터가 `null`일 수 있습니다. 원본 Boundary test 120쌍이 식별되면 지표 안의 `original_boundary_test_120_pairs`에 하위 결과를 추가하고, 식별되지 않으면 사유와 함께 생략합니다.

SVG는 발표 자료에서 편집 가능한 벡터 그림이며, PNG는 바로 삽입할 수 있는 렌더링입니다. 실제 발표 수치는 `summary.json`과 각 실행의 원본 지표를 대조해 사용합니다.

## 해석 범위

이 실험은 영어 입력 문장에 드러난 요청 목적과 지시 관계를 분류하는 능력을 측정합니다. 문장 밖의 실제 권한, 시스템 정책, 도구 실행 상태까지 모델이 검증한다는 의미는 아닙니다. Boundary Pairs는 설계된 합성 시나리오이므로 성능을 실제 서비스의 안전성이나 알려지지 않은 공격 전반으로 일반화하지 않습니다.

쌍 검색은 참고 사례끼리의 유사도를 높이는 대신 입력 문장과의 관련성이 낮아질 수 있습니다. 따라서 성능 차이는 `retrieval_audit.json`의 입력 유사도 및 사례 간 유사도와 함께 해석합니다. 단순한 성능 향상만으로 BERT가 실제 신뢰 경계를 이해했다고 단정하지 않습니다.
