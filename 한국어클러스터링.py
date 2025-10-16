"""
Korean Text Clustering with Semantic Topic Labels
=================================================

This script clusters a list of Korean document titles using a pre‑trained
Sentence‑BERT model, dimensionality reduction (UMAP) and HDBSCAN.  It then
derives a human‑readable topic label for each cluster based on the most
representative keywords (via TF‑IDF) and assigns these labels to each
document.  The goal is to group documents not just by arbitrary cluster
numbers, but by common themes that reflect their content.  The results are
written to a CSV file containing the original title, numeric cluster
identifier and the descriptive cluster name.

Dependencies
------------
To run this script you will need the following Python packages:

* `sentence‑transformers` – for loading the SBERT model and computing
  sentence embeddings.  The script attempts to use
  `snunlp/KR‑SBERT‑V40K‑klueNLI‑augSTS`, a Korean‑specific Sentence‑BERT
  model maintained by Seoul National University.  If that fails due to
  connectivity issues, it falls back to other multilingual models, and
  ultimately to a TF‑IDF + SVD representation.
* `umap‑learn` – optional dimensionality reduction using UMAP.  HDBSCAN
  performs better on lower‑dimensional manifolds.  You can adjust the
  parameters or skip UMAP entirely by setting `n_components` equal to the
  original embedding dimensionality.
* `hdbscan` – for clustering the vectors.  HDBSCAN automatically
  determines the number of clusters and can identify noise points, which
  reduces the need to tune a fixed number of clusters【171261738968582†L43-L45】.
* `pandas`, `numpy` and `scikit‑learn` – for data handling and keyword
  extraction.

Install the required packages with:

```
pip install sentence-transformers umap-learn hdbscan pandas numpy scikit-learn
```

Usage
-----
Run the script with Python 3.7+:

```
python korean_clustering_sbert_with_names.py
```

It will print a summary of each cluster, including the number of documents,
the derived topic label, the top keywords and a few example titles.  It will
also save a file `cluster_assignments_with_names.csv` containing each title,
its cluster label and the human‑friendly cluster name.  The CSV is encoded
with UTF‑8 with BOM for compatibility with Excel.

Notes
-----
* Adjust the `min_cluster_size` parameter in `cluster_embeddings` to control
  the granularity of the clusters.  Smaller values produce more clusters,
  while larger values merge similar clusters.
* The function `generate_cluster_name` simply joins the top keywords with
  slashes.  You can modify this function to produce more natural Korean
  phrases if desired.
* In environments without internet connectivity the model download may fail.
  In that case the script will fall back to a TF‑IDF + SVD representation,
  which still enables clustering but without semantic embeddings.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import ssl
import os
import warnings

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "sentence-transformers is not installed. Please install it with\n"
        "pip install sentence-transformers"
    )

try:
    import umap
except ImportError:
    raise ImportError(
        "umap-learn is not installed. Please install it with\n"
        "pip install umap-learn"
    )

try:
    import hdbscan
except ImportError:
    raise ImportError(
        "hdbscan is not installed. Please install it with\n"
        "pip install hdbscan"
    )


def setup_ssl_fix():
    """SSL 인증서 문제를 해결하기 위한 설정"""
    # Ignore SSL warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='urllib3')

    # Disable SSL certificate verification
    ssl._create_default_https_context = ssl._create_unverified_context

    # Set environment variables to bypass certificate validation
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

    # Hugging Face Hub SSL settings (no‑op if library isn't installed)
    try:
        from huggingface_hub import HfApi  # noqa: F401
    except ImportError:
        pass


def load_titles() -> list:
    """Return a list of unique Korean document titles to be clustered.

    The titles are hard‑coded for this example.  Duplicate titles are
    removed and blank lines ignored.
    """
    raw_text = """
    2025년 발달장애인 실종예방을 위한 배회감지기 보급지원 사업 '행복GPS' 수요조사 협조 요청
[지출결의서(기안참조)] 2025년도 8월 4대보험 납부(부산센터운영)
[지출결의서(기안참조)] 2025년도 8월 4대보험 납부(부산주간활동)
[지출결의서(기안참조)] 2025년도 8월 4대보험 납부(부산긴급돌봄)
[지출결의서(기안참조)] 2025년도 8월 4대보험 납부(부산최중증)
[휴가신청서] 부산운영지원팀 박성우(2025.09.01.)
[지출기안문] (부산센터) 9월 사무실 임차관리비 지출 계획
[지출기안문] (부산센터) 최중증 발달장애인 통합돌봄 네트워크 확장 작업 지출
[지출기안문] (부산센터) 8월 시간외근무수당 지급 계획
부산센터 네트워크 확장 및 상담업무 보상휴가 시행 보고
청소년 발달장애인 방과후활동서비스 제공기관 선정심사위원회 위원 추천
[지출결의서(기안참조)] 최중증 통합돌봄 사무용가구 구입비 지출(부산센터)
[지출결의서(기안참조)] 부산센터 사무용품 지출(0827)
[지출결의서(기안참조)] (부산센터) 9월 사무실 임차관리비 지출
[지출결의서(기안참조)] (부산센터) 9월 사무실 전기요금 지출
[지출결의서 대량(기안참조)] 8월 시간외근무수당 지급(부산센터운영)
[지출결의서(기안참조)] 8월 시간외근무수당 지급(부산주간활동)
[지출결의서(기안참조)] 8월 시간외근무수당 지급(부산긴급돌봄)
[지출결의서(기안참조)] 8월 시간외근무수당 지급(부산최중증)
[지출기안문] 부산센터 2025년도 인사위원회 운영비 계획(9월)
[휴가신청서] 부산운영지원팀 김보민(2025.09.08.~09.09.)
부산센터 기업인터넷전화 및 레터링부가서비스 추가 가입
2025년 8월 부산발달장애인지원센터 실적보고서 제출
[지출기안문] (부산센터) 9월 정수기 및 공기청정기 렌탈료 지출 계획
부산센터 네트워크 확장 및 상담업무 보상휴가 시행 보고(수정)
부산광역시발달장애인지원센터 개인별지원팀(최중증), 권익옹호팀(육아휴직대체) 기간제 계약직 채용 결과보고
[지출기안문] 2025년 지역사회 발달장애 이해 교육 계획(안)
[지출기안문] (부산센터) 9월 야근매식비 지출 계획
2025년 지역사회 발달장애 이해 교육 안내 및 업무 협조 요청(1차)
[출장신청서]부산운영지원팀.박성우(20250909)
[지출결의서(기안참조)] (부산센터) 그린카 임차료 지출(0905)
[지출기안문] (부산센터) 9월 전자칠판 렌탈료 지출 계획
[지출기안문] (부산센터) 9월 업무용 복합기 렌탈료 지출 계획
[지출결의서(기안참조)] (부산센터) 9월 야근매식비 지출(0908_0909)
[지출결의서(기안참조)] (부산센터) 최중증 발달장애인 통합돌봄 네트워크 확장 작업 비용 지출
(부산센터) 2025년 발달장애인 실종예방을 위한 배회감지기 보급지원 사업 '행복GPS' 수요조사 제출
[지출기안문] (부산센터) 9월 시스템경비(보안) 서비스 사용료 지출 계획
[지출결의서(기안참조)] (부산센터) 9월 전자칠판 렌탈료 지출
[지출결의서(기안참조)] (부산센터) 우편료 지출(0905)
[지출결의서(기안참조)] (부산센터) 9월 업무용 복합기 렌탈료 지출
[지출결의서(기안참조)] 부산센터 사무용품(복사용지) 지출(0905)
[지출결의서(기안참조)] (부산센터) 9월 야근매식비 지출(0901)
[지출결의서(기안참조)] 2025년 부산센터 기간제 계약직 채용위원회 심사비 지출
[지출결의서(기안참조)] 2025년 부산센터 기간제 계약직 채용위원회 운영비 지출
[지출결의서(기안참조)] 최중증 발달장애인 사업 소프트웨어 구입대금 지급
[출장결과보고서]부산운영지원팀.박성우(20250912)
2025년도 부산광역시발달장애인지원센터 보조금 교부 신청(6차)
[지출기안문] 부산센터 발달장애인지원사업 종합공제 지출 계획
(부산센터) 2025년도 발달장애인지원 공공후견지원사업 추가경정예산 배정 요청
[지출기안문] (부산센터) 모바일카드 발급 비용 지출 계획
[지출결의서(기안참조)] 부산센터 발달장애인지원사업 종합공제 지출
[지출결의서(기안참조)] (부산센터) 9월 시스템경비(보안) 서비스 사용료 지출
[지출결의서(기안참조)] (부산센터) 9월 정수기 및 공기청정기 렌탈료 지출
(부산센터) 2025년도 3분기 물품취득신고서 제출
부산광역시발달장애인지원센터 8월 사전정보공개 및 정보공개목록 게시
(부산센터) 비로소 시스템 접근권한 신청서 제출_2509
부산광역시발달장애인지원센터 직원 임면사항 보고_250915
[지출결의서(기안참조)] 부산센터 사무용품 및 생활용품 지출(0915)
[지출기안문] 2025년 9월 급여 지급(부산센터)
[지출기안문] (부산센터) 9월 업무용휴대전화 및 무선인터넷 사용료 지출 계획
[지출결의서(기안참조)] 2025년 9월 급여 지급(부산센터운영)
[지출결의서(기안참조)] 2025년 9월 급여 지급(부산주간활동)
[지출결의서(기안참조)] 2025년 9월 급여 지급(부산긴급돌봄)
[지출결의서(기안참조)] 2025년 9월 급여 지급(부산최중증)
(부산센터) 비로소 시스템 접근권한 신청서 제출_2509(재상신)
[지출결의서(기안참조)] (부산센터) 9월 업무용휴대전화 및 무선인터넷 사용료 지출
[휴가신청서] 부산운영지원팀 김보민(2025.09.18.)_오후
[휴가신청서] 부산운영지원팀 김보민(2025.09.19.)
(부산센터) 2025년 제3차 사회공헌활동 관련 리스트 제출
[지출결의서(기안참조)] (부산센터) 9월 야근매식비 지출(0915_0918)
[보상휴가신청서] 부산운영지원팀 박성우(2025.9.22.)
[수입의뢰 및 결의서] 2025년도 부산주간활동 보조금 수입의뢰(4차)
[수입의뢰 및 결의서] 2025년도 부산광역시발달장애인지원센터 보조금 수입의뢰(4차)
[지출기안문] (부산센터) 9월 인터넷 및 업무용전화 사용요금 지출 계획
(부산센터) 2025년 하반기 개인정보파일 현황조사 결과 제출
(부산센터) 2025년 청렴 마일리지 운영 실적 및 청렴 클리닉 개선방안 시행 결과 제출
[출장신청서]부산운영지원팀.박성우(20250923)
[지출기안문] (부산센터) 2025년 주민세(사업소분) 납부
[지출결의서(기안참조)] (부산센터) 9월 인터넷 및 업무용전화 사용요금 지출
[지출결의서(기안참조)] (부산센터) 주차권 구입비 지출(0922)
[지출결의서(기안참조)] 부산센터 모바일카드 발급 비용 지출(0923)
[지출결의서(기안참조)] (부산센터) 최중증 발달장애인 통합돌봄 멀티탭 구입비 지출
[지출결의서(기안참조)] (부산센터) 2025년 주민세(사업소분) 지출
[출장결과보고서]부산운영지원팀.박성우(20250924)
[지출기안문] (부산센터) 2025년도 9월 4대보험 납부 계획
[보상휴가신청서] 부산운영지원팀 박성우(2025.9.29.)
[휴가신청서] 부산운영지원팀 박성우(2025.09.30.)
[출장신청서]부산운영지원팀.김보민(20250925)
[지출기안문] (부산센터) 2025년 경영평가성과급 지급
(부산센터) 2025년도 배회감지기 '행복GPS' 보급 관련 인수증 제출
[지출결의서(기안참조)] (부산센터) 9월 야근매식비 지출(0923)
[출장결과보고서]부산운영지원팀.김보민(20250929) 2025년 부산⸱제주센터 연합 직무중심 교육
[지출결의서 대량(기안참조)] 2025년 경영성과평가급 지급(부산센터운영)
[지출결의서(기안참조)] 2025년 경영성과평가급 지급(부산주간활동)
[지출결의서(기안참조)] 2025년 경영성과평가급 지급(부산긴급돌봄)
[교육결과] 2025년 부산·제주센터 연합 직무중심 교육
[지출결의서(기안참조)] 2025년 부산·제주센터 연합 직무중심 교육 강사료 지출
[지출기안문] 2025년 부산·제주센터 연합 직무중심 교육 강사 교통비 지급
2025년 부산·제주센터 연합 직무중심 교육 결과보고
[지출결의서(기안참조)] 2025년 부산·제주센터 연합 직무중심 교육 강사 교통비 지출
[지출결의서(기안참조)] 부산센터 명함 제작비 지출(0929)



    """
    # Split by newline and remove empty lines
    titles = [line.strip() for line in raw_text.strip().split('\n') if line.strip()]
    # Remove duplicates while preserving order
    seen = set()
    unique_titles = []
    for title in titles:
        if title not in seen:
            unique_titles.append(title)
            seen.add(title)
    return unique_titles


def embed_sentences_fallback(sentences):
    """Generate embeddings using TF‑IDF + SVD when SBERT is unavailable.

    In case of SSL errors or connectivity issues that prevent downloading
    pre‑trained models, this function vectorizes the sentences with
    TF‑IDF (including uni‑grams and bi‑grams) and reduces the dimensionality
    using Truncated SVD.  The result is a dense representation that can
    still be clustered even without semantic embeddings.
    """
    print("SSL 문제로 인해 사전 훈련된 모델을 사용할 수 없습니다.")
    print("TF-IDF 벡터화를 사용하여 대체 임베딩을 생성합니다...")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        stop_words=None  # no Korean stopword list provided
    )

    tfidf_matrix = vectorizer.fit_transform(sentences)

    # Reduce dimensionality with SVD
    svd = TruncatedSVD(n_components=100, random_state=42)
    embeddings = svd.fit_transform(tfidf_matrix)

    print(f"TF-IDF + SVD 임베딩 생성 완료: {embeddings.shape}")
    return embeddings


def embed_sentences(sentences):
    """Encode sentences into dense vectors using a Korean SBERT model.

    SBERT maps variable‑length sentences to fixed‑length embeddings
    capturing semantic similarity【592056074620219†L246-L249】.  The function attempts to
    load a sequence of models, prioritizing Korean models.  If all
    downloads fail (e.g., due to SSL issues), it falls back to
    `embed_sentences_fallback`.
    """
    # Apply SSL fix to handle certificate issues
    setup_ssl_fix()

    # Candidate models to try in order of preference
    model_options = [
        'snunlp/KR-SBERT-V40K-klueNLI-augSTS',
        'jhgan/ko-sroberta-multitask',
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        'sentence-transformers/all-MiniLM-L6-v2'
    ]

    model = None
    for model_name in model_options:
        try:
            print(f"Loading SBERT model: {model_name}…")
            model = SentenceTransformer(model_name)
            print(f"Successfully loaded model: {model_name}")
            break
        except Exception as e:
            print(f"Failed to load {model_name}: {str(e)}")
            continue

    if model is None:
        print("모든 사전 훈련된 모델 로딩에 실패했습니다.")
        print("대체 방법(TF-IDF + SVD)을 사용합니다...")
        return embed_sentences_fallback(sentences)

    print("Computing sentence embeddings…")
    embeddings = model.encode(sentences, show_progress_bar=True)
    return embeddings


def reduce_dimensions(embeddings, n_components=5, n_neighbors=15):
    """Project high‑dimensional embeddings into a lower‑dimensional space using UMAP.

    UMAP helps HDBSCAN find clusters by preserving local neighborhood
    structure in a reduced dimensionality manifold.
    """
    reducer = umap.UMAP(n_neighbors=n_neighbors, n_components=n_components,
                        metric='cosine', random_state=42)
    reduced = reducer.fit_transform(embeddings)
    return reduced


def cluster_embeddings(reduced_embeddings, min_cluster_size=5):
    """Cluster embeddings using HDBSCAN.

    HDBSCAN automatically determines the number of clusters and can
    identify noise points【171261738968582†L43-L45】.  Adjust `min_cluster_size` to control
    cluster granularity.
    """
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                               metric='euclidean',
                               cluster_selection_method='eom')
    labels = clusterer.fit_predict(reduced_embeddings)
    return labels


def extract_cluster_keywords(df, cluster_label, top_n=5):
    """Return top keywords for a given cluster using TF‑IDF within the cluster.

    Each cluster's documents are vectorized with TF‑IDF (1‑gram and 2‑gram).
    The mean TF‑IDF score for each term is computed and the top N terms
    returned as representative keywords.
    """
    docs = df[df['cluster'] == cluster_label]['title'].tolist()
    if not docs:
        return []
    vectorizer = TfidfVectorizer(max_df=0.8, min_df=1, ngram_range=(1, 2))
    X = vectorizer.fit_transform(docs)
    tfidf_means = np.asarray(X.mean(axis=0)).ravel()
    feature_names = vectorizer.get_feature_names_out()
    top_indices = tfidf_means.argsort()[::-1][:top_n]
    return [feature_names[i] for i in top_indices]


def generate_cluster_name(keywords, max_terms=3):
    """Generate a human‑readable name for a cluster based on its keywords.

    This simple function joins up to `max_terms` of the top keywords
    with a slash.  For example, ['주간활동서비스', '선정조사', '가정'] becomes
    '주간활동서비스 / 선정조사 / 가정'.  If no keywords are available (e.g.
    for the noise cluster labelled -1), it returns '잡음' to indicate
    unclassified documents.
    """
    if not keywords:
        return '잡음'
    selected = keywords[:max_terms]
    return ' / '.join(selected)


def main():
    # Apply SSL fix early
    setup_ssl_fix()

    titles = load_titles()
    print(f"Loaded {len(titles)} unique titles.")

    # Compute embeddings
    embeddings = embed_sentences(titles)

    # Reduce dimensionality
    reduced = reduce_dimensions(embeddings, n_components=5, n_neighbors=15)

    # Cluster embeddings
    labels = cluster_embeddings(reduced, min_cluster_size=5)

    # Create DataFrame with titles and cluster labels
    df = pd.DataFrame({'title': titles, 'cluster': labels})

    # Determine unique clusters
    unique_clusters = sorted(set(labels))

    # Generate descriptive names for each cluster
    cluster_names = {}
    for cluster_label in unique_clusters:
        # For noise cluster (-1), we still compute keywords but treat separately
        keywords = extract_cluster_keywords(df, cluster_label, top_n=5)
        name = generate_cluster_name(keywords, max_terms=3)
        cluster_names[cluster_label] = name

    # Map cluster labels to names
    df['cluster_name'] = df['cluster'].map(cluster_names)

    # Summarize clusters
    for cluster_label in unique_clusters:
        cluster_count = int((df['cluster'] == cluster_label).sum())
        keywords = extract_cluster_keywords(df, cluster_label, top_n=5)
        name = cluster_names.get(cluster_label, '잡음')
        sample_titles = df[df['cluster'] == cluster_label]['title'].head(3).tolist()
        print(f"\nCluster {cluster_label} ({name}): {cluster_count} documents\n"
              f"Top keywords: {keywords}\nSample titles:")
        for t in sample_titles:
            print(f"  - {t}")

    # Save cluster assignments to CSV with descriptive names and UTF‑8 BOM
    output_file = 'cluster_assignments_with_names_00.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\nCluster assignments with names saved to '{output_file}' (UTF-8 with BOM).")


if __name__ == '__main__':
    main()