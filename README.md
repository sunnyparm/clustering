# Korean Text Clustering with Sentence-BERT

한국어 문서 제목을 의미적으로 클러스터링하고 주제별로 분류하는 프로젝트입니다. Sentence-BERT, UMAP, HDBSCAN을 사용하여 문서들을 유사한 주제끼리 그룹화하고, 각 클러스터에 의미있는 주제명을 자동으로 생성합니다.

## 🌟 주요 기능

- **한국어 특화**: 한국어 Sentence-BERT 모델을 우선 사용
- **의미적 클러스터링**: 문서의 내용을 기반으로 유사한 주제끼리 그룹화
- **자동 주제명 생성**: TF-IDF를 사용하여 각 클러스터의 대표 키워드로 주제명 생성
- **SSL 문제 해결**: 기업 환경의 SSL 인증서 문제를 자동으로 우회
- **폴백 메커니즘**: 네트워크 문제 시 TF-IDF + SVD 방식으로 자동 전환
- **Excel 호환**: UTF-8 BOM 인코딩으로 Excel에서 한글이 깨지지 않음

## 📋 요구사항

- Python 3.7+
- 필요한 패키지들:
  ```bash
  pip install sentence-transformers umap-learn hdbscan pandas numpy scikit-learn
  ```

## 🚀 사용법

### 기본 실행
```bash
python 한국어클러스터링.py
```

### 실행 결과
- 콘솔에 각 클러스터의 요약 정보 출력
- `cluster_assignments_with_names.csv` 파일 생성 (Excel 호환)

## 📊 출력 형식

### CSV 파일 구조
| 컬럼명 | 설명 |
|--------|------|
| `title` | 원본 문서 제목 |
| `cluster` | 클러스터 ID (숫자) |
| `topic_name` | 자동 생성된 주제명 |

### 예시 출력
```
Cluster 0: 14 documents
Topic: 야근매식비/지출/9월
Top keywords: ['야근매식비', '지출', '9월', '9월 야근매식비', '지출결의서 9월']
Sample titles:
  - [지출결의서(기안참조)]9월 야근매식비 지출(0901)
  - [지출결의서(기안참조)] 9월 야근매식비 지출(0902)
```

## 🔧 알고리즘

### 1. 임베딩 생성
- **우선순위**: `snunlp/KR-SBERT-V40K-klueNLI-augSTS` (한국어 특화)
- **대체**: `jhgan/ko-sroberta-multitask` (한국어 RoBERTa)
- **폴백**: 다국어 모델들
- **최종**: TF-IDF + SVD

### 2. 차원 축소 (UMAP)
```python
reducer = umap.UMAP(
    n_neighbors=15,      # 지역적 이웃 크기
    n_components=5,      # 출력 차원
    metric='cosine',     # 거리 메트릭
    random_state=42     # 재현성
)
```

### 3. 클러스터링 (HDBSCAN)
```python
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=5,                    # 최소 클러스터 크기
    metric='euclidean',                    # 거리 메트릭
    cluster_selection_method='eom'         # 클러스터 선택 방법
)
```

### 4. 주제명 생성 (TF-IDF)
```python
vectorizer = TfidfVectorizer(
    max_df=0.8,           # 80% 이상 문서에서 무시
    min_df=1,             # 1개 미만 문서에서 무시
    ngram_range=(1, 2)    # 1-gram과 2-gram 사용
)
```

## ⚙️ 매개변수 조정

### 클러스터 세밀도 조정
```python
# 더 많은 클러스터 (세밀한 분류)
min_cluster_size=3

# 더 적은 클러스터 (큰 그룹으로 통합)
min_cluster_size=10
```

### UMAP 설정
```python
# 더 글로벌한 구조 (느리지만 정확)
n_neighbors=30

# 더 로컬한 구조 (빠르지만 세밀)
n_neighbors=5
```

## 🛠️ 문제 해결

### SSL 인증서 오류
프로젝트에 내장된 SSL 우회 기능이 자동으로 작동합니다:
```python
ssl._create_default_https_context = ssl._create_unverified_context
```

### 모델 다운로드 실패
자동으로 폴백 메커니즘이 작동하여 TF-IDF + SVD 방식으로 전환됩니다.

### Excel에서 한글 깨짐
UTF-8 BOM 인코딩이 자동으로 적용되어 Excel에서 정상 표시됩니다.

## 📁 프로젝트 구조

```
├── 한국어클러스터링.py          # 메인 스크립트
├── cluster_assignments_with_names_00.csv  # 출력 파일
├── .cursor/
│   └── rules/                    # Cursor Rules
│       ├── project-structure.mdc
│       ├── korean-text-processing.mdc
│       ├── clustering-algorithms.mdc
│       ├── csv-output-format.mdc
│       ├── error-handling.mdc
│       └── performance-optimization.mdc
└── README.md                     # 이 파일
```

## 🎯 사용 사례

- **문서 분류**: 대량의 한국어 문서를 주제별로 자동 분류
- **콘텐츠 분석**: 문서 집합의 주요 주제 파악
- **데이터 정리**: 유사한 문서들을 그룹화하여 정리
- **검색 최적화**: 주제별 문서 그룹화로 검색 성능 향상

## 📈 성능 최적화

### 메모리 사용량
- 대용량 데이터셋의 경우 배치 처리 권장
- UMAP 차원 수 조정으로 메모리 사용량 제어

### 처리 속도
- `min_cluster_size` 증가로 클러스터 수 감소 → 속도 향상
- UMAP `n_neighbors` 조정으로 계산 시간 제어

## 🤝 기여하기

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 🙏 감사의 말

- [Seoul National University](https://github.com/snunlp) - 한국어 Sentence-BERT 모델
- [Hugging Face](https://huggingface.co/) - 모델 호스팅
- [UMAP](https://umap-learn.readthedocs.io/) - 차원 축소
- [HDBSCAN](https://hdbscan.readthedocs.io/) - 클러스터링

## 📞 문의

프로젝트에 대한 질문이나 제안사항이 있으시면 이슈를 생성해 주세요.

---

**Made with ❤️ for Korean Text Processing**
