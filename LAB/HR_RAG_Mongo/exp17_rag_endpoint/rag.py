"""
Exp 17 - The RAG pipeline (used by app.py and chatbot.py)

  question
    -> 1. RETRIEVE      : embed question, Chroma returns the top-k chunk ids + scores
    -> 2. FETCH         : full text + citation info from MongoDB (system of record)
    -> 3. CHECK         : if even the best score is too low, refuse (no LLM call)
    -> 4. CONTEXT       : numbered sources  [1] (Leave and Time Off Policies, page 2) ...
    -> 5. GENERATE      : Gemini answers ONLY from the sources and cites them as [1], [2]
    -> 6. CITATIONS     : which sources the answer actually used
    -> 7. LOG           : save question, answer and chunk ids in MongoDB
"""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

from config import (CHAT_MODEL, CHROMA_COLLECTION, CHROMA_DIR, CHUNKS_COLLECTION,
                    CONVERSATIONS_COLLECTION, EMBED_MODEL, GEMINI_API_KEY, MIN_SCORE,
                    TOP_K, get_db)

NOT_FOUND = "I’m not sure based on current HR policies."
MAX_CONTEXT_CHARS = 4000          # keep the prompt small

# ---------------------------------------------------------------
# Load everything once (when the server starts)
# ---------------------------------------------------------------
if not GEMINI_API_KEY:
    raise SystemExit("GEMINI_API_KEY is empty. Add it to common/.env")
model = SentenceTransformer(EMBED_MODEL)
collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(CHROMA_COLLECTION)
db = get_db()
chunks_col = db[CHUNKS_COLLECTION]
conversations = db[CONVERSATIONS_COLLECTION]
llm = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = f"""You are an HR Support Assistant for ABC Inc.
Rules:
1. Answer ONLY using the numbered SOURCES given below. Do not use outside knowledge.
2. After every fact, cite its source number in square brackets, for example [1] or [2].
3. If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
4. Be clear and short (at most 5 sentences)."""


# ---------------------------------------------------------------
# Step 1 + 2: retrieve ids from Chroma, then the text from MongoDB
# ---------------------------------------------------------------
def retrieve(question, k=TOP_K):
    q_vec = model.encode(question, normalize_embeddings=True)
    res = collection.query(query_embeddings=[q_vec.tolist()], n_results=k)
    ids, distances = res["ids"][0], res["distances"][0]

    docs = {d["_id"]: d for d in chunks_col.find({"_id": {"$in": ids}})}
    retrieved = []
    for cid, dist in zip(ids, distances):            # keep Chroma's ranking order
        if cid in docs:
            d = docs[cid]
            retrieved.append({"chunk_id": cid, "score": round(1 - dist, 3), "title": d["title"],
                              "page": d["page"], "doc_id": d["doc_id"], "text": d["text"]})
    return retrieved


# ---------------------------------------------------------------
# Step 4: context construction - numbered, no duplicates, size limit
# ---------------------------------------------------------------
def build_context(retrieved):
    sources, seen, used_chars = [], set(), 0
    for r in retrieved:
        if r["text"] in seen:                          # skip exact duplicates
            continue
        if used_chars + len(r["text"]) > MAX_CONTEXT_CHARS:
            break
        seen.add(r["text"])
        used_chars += len(r["text"])
        sources.append(r)
    context = "\n\n".join(f"[{n}] ({s['title']}, page {s['page']})\n{s['text']}"
                          for n, s in enumerate(sources, start=1))
    return context, sources


# ---------------------------------------------------------------
# The full pipeline
# ---------------------------------------------------------------
def answer(question, k=TOP_K, session_id="default"):
    retrieved = retrieve(question, k)

    # Step 3: refuse when nothing is relevant enough (saves an LLM call, avoids guessing)
    if not retrieved or retrieved[0]["score"] < MIN_SCORE:
        reply, sources, citations, refused = NOT_FOUND, [], [], True
    else:
        context, sources = build_context(retrieved)
        # Step 5: grounded generation
        response = llm.models.generate_content(
            model=CHAT_MODEL,
            contents=f"SOURCES:\n{context}\n\nQUESTION: {question}",
            config=genai.types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
            ),
        )
        reply = (response.text or "").strip() or NOT_FOUND

        # Step 6: citations = the source numbers that appear in the answer, e.g. [1], [3]
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply) if 0 < int(n) <= len(sources)})
        citations = [{"n": n, "title": sources[n - 1]["title"], "page": sources[n - 1]["page"],
                      "chunk_id": sources[n - 1]["chunk_id"]} for n in used]
        refused = NOT_FOUND in reply

    # Step 7: log in MongoDB (memory + audit trail)
    conversations.insert_one({
        "session_id": session_id, "question": question, "answer": reply, "refused": refused,
        "chunk_ids": [r["chunk_id"] for r in retrieved], "scores": [r["score"] for r in retrieved],
        "citations": citations, "created_at": datetime.now(timezone.utc)})

    return {"question": question, "answer": reply, "refused": refused,
            "citations": citations, "retrieved": retrieved}
