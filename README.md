# ColBERT 混合檢索模組 — 使用說明

一個**獨立的文件檢索引擎**:餵它一份文件（一頁一頁的純文字）和一個問題，它會回傳文件中**最相關的幾段文字**，可直接拼進你的 LLM prompt。

它只負責「檢索」（從文件裡找相關段落），**不呼叫任何 LLM、不產生答案**。回傳的純文字可交給 Gemini / OpenAI / Claude / 本地模型任意使用。

核心技術：`BAAI/bge-m3` 向量召回 + ColBERT 混合精排（Dense + Sparse + ColBERT 三路評分）。

---

## 1. 你需要複製哪些檔案

| 檔案 | 是否必須 | 用途 |
|---|---|---|
| `in_memory_rag.py` | ✅ 必須 | 引擎本體 |
| `config/rag_config.yaml` | ✅ 必須 | 參數設定（不改程式碼即可調行為） |
| `requirements.txt` | ✅ 建議 | 依賴清單 |
| `example.py` | 建議 | 可直接執行的範例（最可靠的用法參考） |
| `rag_proxy.py` | 視情況 | **只有「非 Python 專案」需要**（見第 6 節） |

> 最精簡：只要 `in_memory_rag.py` + `config/rag_config.yaml` 兩個檔即可運作。

---

## 2. 安裝依賴

```bash
pip install -r requirements.txt
```

`requirements.txt` 內容：

```
numpy>=1.24.0
pyyaml>=6.0
sentence-transformers>=3.0.0
langchain-text-splitters>=0.3.0
FlagEmbedding>=1.2.0          # ColBERT / CrossEncoder 精排需要
```

> **首次執行會自動下載模型**：`bge-m3` 約 2.2 GB（若用 CrossEncoder 模式再加 `bge-reranker-v2-m3` 約 2.3 GB），快取在 `~/.cache/huggingface/`。之後讀本地快取。
>
> 若不需要 ColBERT，只跑純向量搜尋（最快、精度較低），可不裝 `FlagEmbedding`。

---

## 3. 環境需求

- Python 3.10+
- 不需要 GPU（CPU 即可跑，ColBERT 模式每題約數秒）；有 GPU 會自動用 fp16 加速。

---

## 4. 最快上手（30 秒）

直接執行內建範例，確認環境沒問題：

```bash
python example.py
```

從 PDF 測試（需另裝 `pip install pdfplumber`）：

```bash
python example.py report.pdf "公司的碳排放目標是什麼？"
```

---

## 5. 整合方式 A — Python 專案直接 import（最簡單）

這是最常見的用法。注意 **`pages` 是「字串陣列」，每個元素是一頁的純文字**。

```python
from in_memory_rag import InMemoryRAG

# 1. 準備文件：List[str]，每個元素 = 一頁文字
pages = [
    "本公司設定 2030 年碳排放強度較 2020 年基準年減少 30% 之中期目標……",
    "再生能源使用比例：2022 年 12%，2023 年 18%，目標 2025 年達 30%……",
    "| 年度 | 範疇一 | 範疇二 |\n| 2022 | 1,100 | 750 |\n| 2023 | 950 | 700 |",
]

# 2. 建立索引（建構子只吃 stock_code 與 company_name 兩個參數，
#    皆為任意字串，僅用於快取命名與標記）
rag = InMemoryRAG(stock_code="myproject", company_name="MyCompany")

# 3. 向量化（首次約 30–60 秒，之後自動讀 .rag_cache/ 快取，毫秒級）
rag.build_from_pages(pages)

# 4a. 直接拿「排版好、可貼進 prompt」的字串
context = rag.get_context_text(
    query="公司的碳排放目標是什麼？",
    top_k=15,            # 第一階段召回候選數
    top_n=5,             # 最終回傳段落數
    use_colbert=True,    # 啟用 ColBERT 精排（推薦）
    use_reranker=False,  # 啟用 CrossEncoder 精排（更準更慢；優先於 colbert）
)
print(context)
# 輸出範例：
# [頁碼 3 | 表格]
# | 年度 | 範疇一 | 範疇二 |
# ...
#
# [頁碼 1 | 文字]
# 本公司設定 2030 年碳排放...

# 4b. 或拿結構化結果（自己決定怎麼用）
results = rag.retrieve_context(query="...", top_k=15, top_n=5, use_colbert=True)
for r in results:
    print(r["page_num"], r["chunk_type"], r["rerank_score"], r["vector_score"])
    print(r["content"])
```

### `retrieve_context()` 回傳格式

每個元素是一個 dict：

| key | 型別 | 說明 |
|---|---|---|
| `content` | str | 段落文字 |
| `page_num` | int | 所在頁碼（從 1 起） |
| `chunk_type` | str | `'text'` 或 `'table'` |
| `rerank_score` | float | 精排分數（純 cosine 模式為 0.0） |
| `vector_score` | float | cosine 相似度分數 |

### 搭配 LLM 的完整範例（以 Gemini 為例）

```python
from in_memory_rag import InMemoryRAG
import google.generativeai as genai

genai.configure(api_key="YOUR_API_KEY")

def rag_answer(pages, question):
    rag = InMemoryRAG(stock_code="demo", company_name="Demo")
    rag.build_from_pages(pages)
    context = rag.get_context_text(question, top_k=15, top_n=8, use_colbert=True)

    prompt = f"根據以下段落回答問題。\n\n【相關段落】\n{context}\n\n【問題】{question}"
    model = genai.GenerativeModel("gemini-2.0-flash")
    return model.generate_content(prompt).text
```

---

## 6. 整合方式 B — 非 Python 專案（走子進程）

如果主程式是 **Node.js 或其他非 Python 語言**，請用 `rag_proxy.py`。它在一個乾淨的 Python 子進程中載入模型，透過 stdin/stdout 用 JSON 通訊，避免 PyTorch 繼承外部 runtime 環境造成的記憶體錯誤（ACCESS_VIOLATION）。

### 通訊協議

每行送一個 JSON 指令：

```jsonc
// 1. 建索引
{"action": "build", "stock_code": "demo", "company_name": "Demo",
 "pages": ["第一頁文字", "第二頁文字"], "use_colbert": true, "use_reranker": false}

// 2. 查詢（可重複多次）
{"action": "query", "text": "碳排放目標", "top_k": 15, "top_n": 8,
 "use_colbert": true, "use_reranker": false}

// 3. 結束
{"action": "quit"}
```

回應中，**進度訊息直接輸出**（給你記 log）；**真正的資料**以 `##JSON##` 前綴標記：

```
##JSON##{"status": "ok", "chunks": 47}        ← build 成功
##JSON##{"status": "ok", "context": "..."}    ← query 成功，context 即可貼進 prompt
##JSON##{"status": "error", "message": "..."} ← 錯誤
```

### Node.js 呼叫範例

```js
const { spawn } = require("child_process");

const proxy = spawn("python", ["-u", "rag_proxy.py"], {
  env: {
    ...process.env,
    PYTHONUNBUFFERED: "1",
    OMP_NUM_THREADS: "1",
    MKL_NUM_THREADS: "1",
    TOKENIZERS_PARALLELISM: "false",
  },
});

proxy.stdin.write(JSON.stringify({
  action: "build", stock_code: "demo", company_name: "Demo",
  pages: myPages, use_colbert: true, use_reranker: false,
}) + "\n");

proxy.stdout.on("data", (chunk) => {
  for (const line of chunk.toString().split("\n")) {
    if (line.includes("##JSON##")) {
      const json = JSON.parse(line.replace(/.*##JSON##/, ""));
      console.log(json);   // { status: "ok", context: "..." } 等
    }
  }
});

// build 回應收到後，再送 query
// proxy.stdin.write(JSON.stringify({action:"query", text:"...", top_n:8, use_colbert:true}) + "\n");
```

---

## 7. 設定檔 `config/rag_config.yaml`

改這個檔即可調整行為，不需動程式碼。**注意：`chunk_size` / `chunk_overlap` 由設定檔讀取（非建構子參數）。**

```yaml
chunking:
  chunk_size: 500      # 每段最大字數（中文建議 300–500）
  chunk_overlap: 50    # 相鄰段落重疊字數
  page_overlap_chars: 50

retrieval:
  top_k: 15            # 第一階段召回候選數（999 = 全部送精排）
  top_n: 8             # 最終回傳段落數
  use_reranker: false  # CrossEncoder 精排（最準最慢；優先於 colbert）
  use_colbert: true    # ColBERT 混合精排（推薦）
  query_timeout: 120   # 單題 timeout（秒）
```

### 三種檢索模式

| 模式 | 設定 | 速度 | 精度 | 額外依賴 |
|---|---|---|---|---|
| 純 cosine | 兩者皆 `false` | 最快 | 普通 | 無 |
| **ColBERT** | `use_colbert: true` | 中 | 高 | FlagEmbedding |
| CrossEncoder | `use_reranker: true` | 最慢 | 最高 | FlagEmbedding（另載 reranker 模型） |

> 兩者同時 `true` 時，`use_reranker` 優先。中文文件建議用 **ColBERT**。

---

## 8. 常見問題

**Q：第一次 build 很慢？**
首次需向量化，CPU 約 30–60 秒。之後相同文件讀 `.rag_cache/` 快取，毫秒級。

**Q：怎麼強制重建快取？**
```python
rag.build_from_pages(pages, force_rebuild=True)
```
或刪掉模組同層的 `.rag_cache/` 資料夾。改了 `chunk_size`/`chunk_overlap` 會自動換 cache key，不需手動清。

**Q：支援哪些 LLM？**
全部。模組只回傳純文字段落，不綁定任何 LLM。

**Q：表格會被切爛嗎？**
不會。Markdown 表格（`| ... |` 連續行）會被當成原子，不切割。

**Q：`pages` 要傳什麼格式？**
**字串陣列** `List[str]`，每個元素是一頁的純文字。不是字典、也不需要頁碼欄位（頁碼由陣列順序自動產生）。

**Q：跑 ColBERT 時程式直接崩潰、exit code `-1073741819`（或 `3221225477` / ACCESS_VIOLATION）怎麼辦？**
這幾乎都是**環境問題，不是程式問題**。ColBERT 會載入 PyTorch，對 `torch` / `numpy` / `transformers` 的版本一致性與 native 函式庫（OpenMP/MKL DLL）很敏感。實測經驗：
1. **強烈建議用乾淨的虛擬環境**只裝本套件的 `requirements.txt`，不要和其他大型 ML 套件混裝在同一個全域 Python——版本衝突或殘破的 pip 安裝殘骸（site-packages 裡 `~` 開頭的資料夾）都會導致 import 階段就 segfault。
2. **主程式是 Node.js 等非 Python runtime 時，務必走 `rag_proxy.py`**（見第 6 節），它在乾淨子進程載入模型，正是為了避開這個崩潰。
3. 純 cosine 模式（不開 colbert/reranker）不載入 FlagEmbedding，環境敏感度最低，可作為退路。
```

---

## 內部運作（給想了解原理的人）

```
文件 (List[str])
   → 切段 chunking（表格保護）
   → bge-m3 向量化（L2 normalize）+ 快取
   → 階段一：numpy cosine 召回 Top-K
   → 階段二：ColBERT 混合精排 → Top-N
   → 回傳相關段落 / 排版字串
```

ColBERT 混合評分權重（寫死在程式中）：

```
final_score = 0.4 × dense  +  0.2 × sparse  +  0.4 × colbert
```
