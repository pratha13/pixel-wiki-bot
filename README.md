PIXEL-WIKI-BOT
Pixel-art chatbot with a talking robot that answers questions about any Wikipedia page using RAG (Gemini embeddings, FAISS and Gemini LLM).

A pixel-art chatbot that answers questions about any Wikipedia page. A little robot lives on the screen and "speaks" every answer in a speech bubble. Under the hood it is a complete RAG (Retrieval-Augmented Generation) pipeline.

Type a person or topic, load it, and ask anything: When was Steve Jobs born? Which companies did he found? How did he die?

Features
Works for any topic: a plain name ("Marie Curie") or a full Wikipedia URL. Load up to 3 topics at once with commas.
Talking pixel robot: a 32x32 sprite that blinks, bobs and moves its mouth while it types each answer.
Interactive pixels: pixels light up in colour wherever your mouse or finger goes, and the robot's own pixels change colour when you hover over it.
One-screen layout: no page scrolling, and it adapts to phones.
Quick buttons: ABOUT (short summary), BORN? and DEATH?, always visible.
Private per visitor: every visitor gets their own index, so people don't overwrite each other's topics.
Grounded answers: the bot answers only from the retrieved Wikipedia text and names its source.
How it works (the RAG flow)
Load document: fetch the Wikipedia page, strip citation markers, and split the text into overlapping 200-word chunks.
Generate embeddings: embed each chunk with the Gemini embedding model (gemini-embedding-001).
Store embeddings: keep the vectors in an in-memory FAISS index.
User sends a query: typed in the box or sent by a quick button.
Query embedding: the question is embedded with the same model.
Similarity search: FAISS returns the 5 closest chunks (cosine similarity).
Retrieved context: those chunks become the context.
Augment the query: the question and context are combined into one prompt.
Send to the LLM: the prompt goes to Gemini (gemini-3.5-flash-lite).
Generate the answer: the model replies in at most 3 short sentences, and the robot says it.
Tech stack
Backend: Python, Flask, Gunicorn
Retrieval: Gemini embeddings API, FAISS, NumPy
Scraping: Requests, BeautifulSoup
LLM: Gemini API
Frontend: plain HTML, CSS and JavaScript with canvas, all inside app.py (no build step)
