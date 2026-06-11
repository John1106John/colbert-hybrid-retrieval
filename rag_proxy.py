"""
rag_proxy.py — RAG 隔離子進程代理（獨立打包版）

在完全隔離的進程中載入 PyTorch 模型（bge-m3 + bge-reranker），
避免繼承 Node.js / 其他 runtime 子進程環境造成的 ACCESS_VIOLATION。

由父進程透過 stdin/stdout JSON 通訊驅動。

stdin 協議（每行一個 JSON）：
  {"action": "build", "stock_code": "...", "company_name": "...", "pages": [...],
   "use_colbert": true, "use_reranker": false}
  {"action": "query", "text": "...", "top_k": 15, "top_n": 8,
   "use_colbert": true, "use_reranker": false}
  {"action": "quit"}

stdout 回應：
  一般輸出（進度訊息）直接 print → 父進程可記錄 log
  JSON 回應以 ##JSON## 前綴識別：
    ##JSON##{"status": "ok", "chunks": N}
    ##JSON##{"status": "ok", "context": "..."}
    ##JSON##{"status": "error", "message": "..."}
"""

import json
import sys
import os

# 加入本檔案目錄，使 import in_memory_rag 可用
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _reply(data: dict):
    """輸出 JSON 回應（##JSON## 前綴與進度訊息區隔）"""
    print("##JSON##" + json.dumps(data, ensure_ascii=False), flush=True)


def main():
    # PyTorch OMP thread pool 在子進程中第二次 predict() 可能 deadlock
    # 必須在 import torch 之前用 API 明確設定
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    from in_memory_rag import InMemoryRAG

    rag = None

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            _reply({"status": "error", "message": f"JSON parse error: {e}"})
            continue

        action = msg.get("action")

        if action == "build":
            try:
                rag = InMemoryRAG(msg["stock_code"], msg["company_name"])
                rag.build_from_pages(msg["pages"])
                # 預熱模型（在 build timeout 內完成，避免 query 時超時）
                if msg.get("use_reranker", False):
                    from in_memory_rag import _get_reranker
                    _get_reranker()
                    print("[RAG] CrossEncoder Reranker 預熱完成", flush=True)
                if msg.get("use_colbert", False):
                    from in_memory_rag import _get_bgem3_flag
                    _get_bgem3_flag()
                    print("[RAG] ColBERT (FlagEmbedding) 預熱完成", flush=True)
                _reply({"status": "ok", "chunks": len(rag._chunks)})
            except Exception as e:
                _reply({"status": "error", "message": str(e)})

        elif action == "query":
            try:
                if rag is None:
                    _reply({"status": "error", "message": "RAG not built yet, send build first"})
                    continue
                ctx = rag.get_context_text(
                    msg.get("text", ""),
                    top_k=msg.get("top_k", 15),
                    top_n=msg.get("top_n", 5),
                    use_reranker=msg.get("use_reranker", False),
                    use_colbert=msg.get("use_colbert", False),
                )
                _reply({"status": "ok", "context": ctx})
            except Exception as e:
                _reply({"status": "error", "message": str(e)})

        elif action == "quit":
            break

        else:
            _reply({"status": "error", "message": f"unknown action: {action}"})


if __name__ == "__main__":
    main()
