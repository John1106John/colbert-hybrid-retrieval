"""
example.py — ColBERT 混合檢索模組使用範例

執行：
    python example.py                        # 內建範例文字
    python example.py report.pdf "查詢字串"  # 從 PDF 讀取（需 pip install pdfplumber）
"""

import os
import sys
import yaml
from in_memory_rag import InMemoryRAG

# ── 讀取設定 ──────────────────────────────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_BASE_DIR, "config", "rag_config.yaml"), encoding="utf-8") as f:
    _cfg = yaml.safe_load(f)

CHUNK_CFG = _cfg["chunking"]
RETR_CFG  = _cfg["retrieval"]


# ── 範例 A：使用內建文字 ──────────────────────────────────────────────────────
def example_builtin():
    pages = [
        "本公司設定 2030 年碳排放強度較 2020 年基準年減少 30% 之中期目標，"
        "並承諾於 2050 年達成碳中和。同時推動供應鏈減排，要求主要供應商揭露碳排放數據。",

        "再生能源使用比例：2022 年 12%，2023 年 18%，目標 2025 年達 30%。"
        "已與台電簽訂綠電直購合約，預計每年採購 5,000 萬度再生電力。",

        "| 年度 | 範疇一(公噸CO2e) | 範疇二(公噸CO2e) | 合計 |\n"
        "| 2021 | 1,200 | 800 | 2,000 |\n"
        "| 2022 | 1,100 | 750 | 1,850 |\n"
        "| 2023 | 950   | 700 | 1,650 |",

        "水資源使用量 2023 年共 120 萬噸，較 2022 年減少 8%。"
        "廢棄物再利用率達 92%，有害廢棄物全數委託合法業者處理。",
    ]
    query = "公司的碳排放目標是什麼？"
    return pages, query


# ── 範例 B：從 PDF 讀取 ───────────────────────────────────────────────────────
def example_from_pdf(pdf_path: str) -> list[str]:
    try:
        import pdfplumber
    except ImportError:
        print("請先安裝 pdfplumber：pip install pdfplumber")
        sys.exit(1)

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)
    print(f"[範例] 讀取 PDF 共 {len(pages)} 頁")
    return pages


# ── 主程式 ────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) >= 3:
        pdf_path = sys.argv[1]
        query    = sys.argv[2]
        pages    = example_from_pdf(pdf_path)
        stock    = os.path.splitext(os.path.basename(pdf_path))[0]
    else:
        pages, query = example_builtin()
        stock = "demo"

    print(f"\n{'='*60}")
    print(f"查詢：{query}")
    print(f"模式：use_colbert={RETR_CFG['use_colbert']}  use_reranker={RETR_CFG['use_reranker']}")
    print(f"{'='*60}")

    # 建立 RAG 索引
    rag = InMemoryRAG(stock_code=stock, company_name="範例公司")
    rag.build_from_pages(pages)

    # 執行查詢
    results = rag.retrieve_context(
        query=query,
        top_k=RETR_CFG["top_k"],
        top_n=RETR_CFG["top_n"],
        use_reranker=RETR_CFG["use_reranker"],
        use_colbert=RETR_CFG["use_colbert"],
    )

    # 顯示結果
    print(f"\n檢索到 {len(results)} 個段落：\n")
    for i, r in enumerate(results, 1):
        label = "表格" if r["chunk_type"] == "table" else "文字"
        print(f"[Top {i}]  頁碼={r['page_num']}  類型={label}  "
              f"rerank_score={r['rerank_score']:.4f}  vector_score={r['vector_score']:.4f}")
        print("-" * 50)
        print(r["content"][:300])
        print()

    # 格式化 context（可直接拼入 LLM prompt）
    print("\n" + "="*60)
    print("格式化 context（可直接傳給 LLM）：")
    print("="*60)
    context = rag.get_context_text(
        query,
        top_k=RETR_CFG["top_k"],
        top_n=RETR_CFG["top_n"],
        use_reranker=RETR_CFG["use_reranker"],
        use_colbert=RETR_CFG["use_colbert"],
    )
    print(context)


if __name__ == "__main__":
    main()
