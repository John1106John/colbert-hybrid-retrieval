"""
in_memory_rag.py — 記憶體內 RAG 檢索系統（獨立打包版）

流程：build_from_pages() → retrieve_context() / get_context_text()

無持久化索引：純 numpy dot product（避免 faiss-cpu + torch + numpy 2.x segfault）
設定檔：config/rag_config.yaml（與本檔同層）
向量快取：.rag_cache/（與本檔同層，自動建立）
"""

import hashlib
import json
import os
import re
import sys
import numpy as np
import yaml
from typing import List, Dict, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder

# ── 常數 ─────────────────────────────────────────────────────────────────────

EMBED_MODEL_NAME  = "BAAI/bge-m3"
RERANK_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# 本檔案所在目錄（打包後所有相對路徑都以此為基準）
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_chunk_config() -> tuple:
    """從 config/rag_config.yaml 讀取 chunk 設定；不存在時使用預設值。"""
    config_path = os.path.join(_BASE_DIR, "config", "rag_config.yaml")
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        chunking = cfg.get("chunking", {})
        return (
            int(chunking.get("chunk_size",   500)),
            int(chunking.get("chunk_overlap",  50)),
        )
    except Exception:
        return (500, 50)


CHUNK_SIZE, CHUNK_OVERLAP = _load_chunk_config()

# 向量快取目錄（與本檔同層）
_CACHE_DIR = os.path.join(_BASE_DIR, ".rag_cache")


def _content_hash(pages: List[str]) -> str:
    """依頁面內容 + chunk 設定產生 SHA-256 短雜湊（16 字元）。
    chunk_size 或 chunk_overlap 改變時，自動產生新 cache key，避免載入舊 chunks。
    """
    h = hashlib.sha256()
    h.update(f"cs={CHUNK_SIZE},co={CHUNK_OVERLAP}".encode())
    for p in pages:
        h.update(p.encode("utf-8"))
    return h.hexdigest()[:16]


def _load_cache(cache_key: str) -> Optional[Tuple[List[Dict], np.ndarray]]:
    chunks_path  = os.path.join(_CACHE_DIR, f"{cache_key}_chunks.json")
    vectors_path = os.path.join(_CACHE_DIR, f"{cache_key}_vectors.npy")
    if os.path.exists(chunks_path) and os.path.exists(vectors_path):
        with open(chunks_path, encoding="utf-8") as f:
            chunks = json.load(f)
        vectors = np.load(vectors_path)
        return chunks, vectors
    return None


def _save_cache(cache_key: str, chunks: List[Dict], vectors: np.ndarray) -> None:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    chunks_path  = os.path.join(_CACHE_DIR, f"{cache_key}_chunks.json")
    vectors_path = os.path.join(_CACHE_DIR, f"{cache_key}_vectors.npy")
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    np.save(vectors_path, vectors)


# Markdown 表格識別 pattern（以 `| ` 開頭的連續行，不切割）
_TABLE_PATTERN = re.compile(r'((?:\|[^\n]+\|\n?)+)', re.MULTILINE)


# ── 模型懶加載（同進程複用，避免重複下載）────────────────────────────────────

_embed_cache: Optional[SentenceTransformer] = None
_reranker_cache: Optional[CrossEncoder] = None
_bgem3_flag_cache = None  # BGEM3FlagModel，用於 ColBERT 精排


def _get_embed_model() -> SentenceTransformer:
    global _embed_cache
    if _embed_cache is None:
        print(f"[RAG] 載入 Embedding 模型：{EMBED_MODEL_NAME}", flush=True)
        _embed_cache = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_cache


def _get_reranker() -> CrossEncoder:
    global _reranker_cache
    if _reranker_cache is None:
        print(f"[RAG] 載入 CrossEncoder Reranker：{RERANK_MODEL_NAME}", flush=True)
        _reranker_cache = CrossEncoder(RERANK_MODEL_NAME)
    return _reranker_cache


def _get_bgem3_flag():
    """載入 BGEM3FlagModel，用於 ColBERT 精排。僅在 use_colbert=True 時呼叫。"""
    global _bgem3_flag_cache
    if _bgem3_flag_cache is None:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError:
            raise RuntimeError(
                "[RAG] ColBERT 需要安裝 FlagEmbedding：pip install FlagEmbedding>=1.2.0"
            )
        try:
            import torch
            use_fp16 = torch.cuda.is_available()
        except Exception:
            use_fp16 = False
        mode = "fp16（GPU）" if use_fp16 else "fp32（CPU）"
        print(f"[RAG] 載入 bge-m3 ColBERT 模型（FlagEmbedding，{mode}）", flush=True)
        _bgem3_flag_cache = BGEM3FlagModel(EMBED_MODEL_NAME, use_fp16=use_fp16)
    return _bgem3_flag_cache


# ── Chunking（保護 Markdown 表格完整性）──────────────────────────────────────

def _split_page_into_chunks(
    page_text: str,
    page_num: int,
    stock_code: str,
    company_name: str,
    splitter: RecursiveCharacterTextSplitter,
) -> List[Dict]:
    """
    將單頁文字拆成 chunks：
    - Markdown 表格段落 → 視為原子，不切割
    - 其餘文字 → RecursiveCharacterTextSplitter 切割
    """
    chunks = []
    segments = _TABLE_PATTERN.split(page_text)

    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue

        if _TABLE_PATTERN.fullmatch(segment):
            chunks.append({
                'content':      segment,
                'page_num':     page_num,
                'chunk_type':   'table',
                'stock_code':   stock_code,
                'company_name': company_name,
            })
        else:
            for sub in splitter.split_text(segment):
                sub = sub.strip()
                if sub:
                    chunks.append({
                        'content':      sub,
                        'page_num':     page_num,
                        'chunk_type':   'text',
                        'stock_code':   stock_code,
                        'company_name': company_name,
                    })

    return chunks


# ── 主類別 ────────────────────────────────────────────────────────────────────

class InMemoryRAG:
    """
    記憶體內 RAG，支援三種檢索模式：

        use_colbert=True   (推薦) bge-m3 Dense+Sparse+ColBERT 混合重排序
        use_reranker=True         CrossEncoder 重排序（精度最高，速度最慢）
        兩者皆 False               純 cosine 相似度（最快）

    use_reranker 優先於 use_colbert。

    使用方式：
        rag = InMemoryRAG("2330", "台積電")
        rag.build_from_pages(pages)       # pages: List[str]，每元素為一頁文字
        context = rag.get_context_text("碳排放目標")
        # 將 context 拼入 LLM prompt
    """

    def __init__(self, stock_code: str, company_name: str):
        self.stock_code   = stock_code
        self.company_name = company_name
        self._chunks: List[Dict] = []
        self._vectors: Optional[np.ndarray] = None  # shape (N, dim)，已 L2 歸一化

    def build_from_pages(
        self,
        pages: List[str],
        stock_code: Optional[str] = None,
        company_name: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> None:
        """
        建立向量索引。

        Args:
            pages: List[str]，每個元素為一頁的純文字內容
            stock_code, company_name: 覆寫建構子預設值（可選）
            force_rebuild: True 時忽略快取，強制重新向量化
        """
        sc = stock_code   or self.stock_code
        cn = company_name or self.company_name

        # ── 快取檢查 ──────────────────────────────────────────────────────────
        cache_key = _content_hash(pages)
        if not force_rebuild:
            cached = _load_cache(cache_key)
            if cached is not None:
                self._chunks, self._vectors = cached
                print(f"[RAG] 快取命中（{cache_key}）：{len(self._chunks)} chunks，跳過 encode", flush=True)
                _get_embed_model()  # 預熱，避免第一次 query 等待
                return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )

        # 1. Chunking
        all_chunks: List[Dict] = []
        for page_num, page_text in enumerate(pages, start=1):
            if not page_text.strip():
                continue
            all_chunks.extend(
                _split_page_into_chunks(page_text, page_num, sc, cn, splitter)
            )

        if not all_chunks:
            print("[RAG] 警告：未產生任何 chunk，請確認 pages 內容非空", flush=True)
            return

        n_text  = sum(1 for c in all_chunks if c['chunk_type'] == 'text')
        n_table = sum(1 for c in all_chunks if c['chunk_type'] == 'table')
        print(f"[RAG] Chunking 完成：{len(all_chunks)} chunks（文字:{n_text}，表格:{n_table}）", flush=True)

        # 2. 向量化（索引時不加查詢前綴）
        embed_model = _get_embed_model()
        texts = [c['content'] for c in all_chunks]
        vectors = embed_model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,  # L2 歸一化，dot product = cosine similarity
            show_progress_bar=True,
        ).astype(np.float32)

        self._chunks  = all_chunks
        self._vectors = vectors

        print(f"[RAG] 索引完成：{len(all_chunks)} 向量，維度 {vectors.shape[1]}", flush=True)

        # 3. 存快取
        try:
            _save_cache(cache_key, all_chunks, vectors)
            print(f"[RAG] 向量已快取（{cache_key}）", flush=True)
        except Exception as e:
            print(f"[RAG] 快取寫入失敗（{e}），繼續執行", flush=True)

    def retrieve_context(
        self,
        query: str,
        top_k: int = 15,
        top_n: int = 5,
        use_reranker: bool = False,
        use_colbert: bool = False,
    ) -> List[Dict]:
        """
        檢索相關段落，回傳 List[Dict]。

        每個 dict 包含：
            content      : str   — 段落文字
            page_num     : int   — 所在頁碼
            chunk_type   : str   — 'text' | 'table'
            rerank_score : float — 重排序分數（純 cosine 模式為 0.0）
            vector_score : float — cosine 相似度分數

        Args:
            query        : 查詢字串
            top_k        : Stage 1 召回候選數（use_reranker/use_colbert 時才有意義）
            top_n        : 最終回傳段落數
            use_reranker : 啟用 CrossEncoder 重排序（優先於 use_colbert）
            use_colbert  : 啟用 bge-m3 ColBERT 混合重排序
        """
        if self._vectors is None or not self._chunks:
            raise RuntimeError("請先呼叫 build_from_pages() 建立索引")

        embed_model = _get_embed_model()

        # 查詢向量（加 bge-m3 建議前綴）
        query_with_prefix = (
            "Represent this sentence for searching relevant passages: " + query
        )
        q_vec = embed_model.encode(
            [query_with_prefix],
            normalize_embeddings=True,
        ).astype(np.float32)  # shape (1, dim)

        # 純 numpy cosine 搜尋（向量已歸一化，dot product = cosine similarity）
        cos_scores = (self._vectors @ q_vec.T).squeeze()  # shape (N,)

        if use_reranker:
            # 兩階段：cosine Top-K → CrossEncoder → Top-N
            actual_k = min(top_k, len(self._chunks))
            top_indices = np.argsort(cos_scores)[::-1][:actual_k].tolist()
            scores = cos_scores[top_indices].tolist()

            candidates = [(self._chunks[i], scores[j]) for j, i in enumerate(top_indices)]
            pairs = [[query, c['content']] for c, _ in candidates]
            reranker = _get_reranker()
            rerank_scores = reranker.predict(pairs).tolist()

            combined = sorted(
                zip(rerank_scores, candidates),
                key=lambda x: x[0],
                reverse=True,
            )

            results = []
            for rerank_score, (chunk, vec_score) in combined[:top_n]:
                results.append({
                    'content':      chunk['content'],
                    'page_num':     chunk['page_num'],
                    'chunk_type':   chunk['chunk_type'],
                    'rerank_score': float(rerank_score),
                    'vector_score': float(vec_score),
                })

        elif use_colbert:
            # 兩階段：cosine Top-K → bge-m3 ColBERT 混合評分 → Top-N
            actual_k = min(top_k, len(self._chunks))
            top_indices = np.argsort(cos_scores)[::-1][:actual_k].tolist()
            vec_scores = cos_scores[top_indices].tolist()

            candidates = [self._chunks[i] for i in top_indices]
            pairs = [[query, c['content']] for c in candidates]

            bgem3 = _get_bgem3_flag()
            # weights_for_different_modes: [dense, sparse, colbert]
            scores_raw = bgem3.compute_score(
                pairs,
                batch_size=12,
                max_passage_length=512,
                weights_for_different_modes=[0.4, 0.2, 0.4],
            )
            # FlagEmbedding >=1.3 回傳 dict；舊版回傳 list
            if isinstance(scores_raw, dict):
                dense   = scores_raw.get("dense",   [0.0] * len(pairs))
                sparse  = scores_raw.get("sparse",  [0.0] * len(pairs))
                colbert = scores_raw.get("colbert", [0.0] * len(pairs))
                colbert_scores = [0.4*d + 0.2*s + 0.4*c
                                  for d, s, c in zip(dense, sparse, colbert)]
            else:
                colbert_scores = list(scores_raw)

            combined = sorted(
                zip(colbert_scores, candidates, vec_scores),
                key=lambda x: x[0],
                reverse=True,
            )

            results = []
            for colbert_score, chunk, vec_score in combined[:top_n]:
                results.append({
                    'content':      chunk['content'],
                    'page_num':     chunk['page_num'],
                    'chunk_type':   chunk['chunk_type'],
                    'rerank_score': float(colbert_score),
                    'vector_score': float(vec_score),
                })

        else:
            # 單階段：直接取 cosine Top-N（最快）
            actual_n = min(top_n, len(self._chunks))
            top_indices = np.argsort(cos_scores)[::-1][:actual_n].tolist()

            results = []
            for i in top_indices:
                results.append({
                    'content':      self._chunks[i]['content'],
                    'page_num':     self._chunks[i]['page_num'],
                    'chunk_type':   self._chunks[i]['chunk_type'],
                    'rerank_score': 0.0,
                    'vector_score': float(cos_scores[i]),
                })

        return results

    def get_context_text(
        self,
        query: str,
        top_k: int = 15,
        top_n: int = 5,
        use_reranker: bool = False,
        use_colbert: bool = False,
    ) -> str:
        """
        retrieve_context() 的便利封裝，回傳格式化字串，可直接拼入 LLM prompt。

        範例輸出：
            [頁碼 3 | 表格]
            | 指標 | 2022 | 2023 |
            ...

            [頁碼 5 | 文字]
            本公司持續推動低碳轉型...
        """
        results = self.retrieve_context(
            query, top_k=top_k, top_n=top_n,
            use_reranker=use_reranker, use_colbert=use_colbert,
        )
        if not results:
            return ""

        sections = []
        for r in results:
            label = '表格' if r['chunk_type'] == 'table' else '文字'
            header = f"[頁碼 {r['page_num']} | {label}]"
            sections.append(f"{header}\n{r['content']}")

        return "\n\n".join(sections)


# ── CLI 快速測試 ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    CLI 測試（純文字輸入）：
        python in_memory_rag.py

    或從 PDF 測試（需安裝 pdfplumber）：
        python in_memory_rag.py report.pdf "碳排放目標"
    """
    import yaml

    # 讀取 config
    cfg_path = os.path.join(_BASE_DIR, "config", "rag_config.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    retr = cfg.get("retrieval", {})

    if len(sys.argv) >= 3:
        # 從 PDF 讀取
        try:
            import pdfplumber
        except ImportError:
            print("請先安裝 pdfplumber：pip install pdfplumber")
            sys.exit(1)

        pdf_path = sys.argv[1]
        query    = sys.argv[2]
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, p in enumerate(pdf.pages, 1):
                text = p.extract_text() or ""
                if text.strip():
                    pages.append(text)
        print(f"[RAG] 共 {len(pages)} 頁")
    else:
        # 內建範例文字
        pages = [
            "本公司設定 2030 年碳排放強度較 2020 年基準年減少 30% 之中期目標，"
            "並承諾於 2050 年達成碳中和。",
            "再生能源使用比例：2022 年 12%，2023 年 18%，目標 2025 年達 30%。",
            "| 年度 | 範疇一 | 範疇二 | 合計 |\n"
            "| 2021 | 1,200 | 800 | 2,000 |\n"
            "| 2022 | 1,100 | 750 | 1,850 |\n"
            "| 2023 | 950  | 700 | 1,650 |",
        ]
        query = "公司的碳排放目標是什麼？"

    rag = InMemoryRAG("demo", "Demo Corp")
    rag.build_from_pages(pages)

    print(f"\n查詢：{query}")
    print("=" * 60)
    results = rag.retrieve_context(
        query,
        top_k=retr.get("top_k", 15),
        top_n=retr.get("top_n", 5),
        use_reranker=retr.get("use_reranker", False),
        use_colbert=retr.get("use_colbert", True),
    )
    for i, r in enumerate(results, 1):
        print(f"\n[Top {i}] rerank={r['rerank_score']:.4f} | 頁碼={r['page_num']} | {r['chunk_type']}")
        print("-" * 40)
        print(r['content'][:400])
