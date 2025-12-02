require('dotenv').config();
const express = require('express');
const multer = require('multer');
const { spawnSync } = require('child_process');
const fetch = require('node-fetch');
const fs = require('fs');
const path = require('path');
const { text } = require('stream/consumers');
const { InferenceClient } = require('@huggingface/inference');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const crypto = require('crypto');

const app = express();
app.use(express.json())
const upload = multer({ dest: 'uploads/'});

const HF_API_KEY = process.env.HF_API_KEY;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;

const hf = new InferenceClient(HF_API_KEY);
const genAi = new GoogleGenerativeAI(GEMINI_API_KEY);

const PY_SCRIPT = path.join(__dirname, 'embeddings_faiss.py');
const INDEX_DIR = path.join(__dirname, 'index_store');
if (!fs.existsSync(INDEX_DIR)) fs.mkdirSync(INDEX_DIR);

// Simple sentence-based semantic chunking
function semanticChunk(text, targetWords=150) {
  const sentences = text.split(/(?<=[.!?])\s+/);
  const chunks = []
  let cur = [];
  let curWords = 0;

  for (const s of sentences) {
    const w = s.split(/\s+/).length;
    if (curWords + w > targetWords && cur.length) {
      chunks.push(cur.join(' '));
      cur = [s];
      curWords = w;
    } else {
      cur.push(s);
      curWords += w;
    }
  }
  if (cur.length) chunks.push(cur.join(' '));
  return chunks;
}

async function embed(texts) {
  const embedding = await hf.featureExtraction({
    model: 'sentence-transformers/all-MiniLM-L6-v2',
    inputs: texts,
  });

  return embedding;
}

app.post('/index', upload.array('files'), async (req, res) => {
  try {
    const allChunks = [];

    // Add a context location.
    const context = req.get('context') || `ctx-${crypto.randomUUID().replace(/-/g, "").slice(0, 8)}`;

    for (const file of req.files) {
        const txt = fs.readFileSync(file.path, 'utf-8');
        const chunks = semanticChunk(txt, 200);

        chunks.forEach((c, i) =>
            allChunks.push({ text: c, metadata: { src: file.originalname, part: i, context } })
        );

        fs.unlinkSync(file.path);
    }

    // Embedding.
    const embedding = await embed(allChunks.map(c => c.text));
    allChunks.forEach((c, i) => (c.embedding = embedding[i]));   

    // Save to FAISS index via the python script.
    const index_file = path.join(INDEX_DIR, context, 'to_index.json');
    fs.writeFileSync(index_file, JSON.stringify({ chunks: allChunks }));

    // Call FAISS python script.
    const cp = spawnSync(
        'python',
        [PY_SCRIPT, 'index', index_file, INDEX_DIR],
        { encoding: 'utf-8' }
    );

    if (cp.status !== 0) return res.status(500).send({ error: cp.stderr });
    res.send({ ok: true, msg: cp.stdout.trim() });

  } catch (err) {
    res.status(500).send({ error: err.message });
  }
});


app.post('/query', async (req, res) => {
  try {
    const { q, k = 5, c = null } = req.body;
    if (!q) return res.status(400).send({ error: 'missing q' });

    // Embed the user query via HuggingFace API
    const [ queryEmbedding ] = await embed([q]);

    // Ask Python FAISS for top-k matches
    const cp = spawnSync(
      'python',
      [
        PY_SCRIPT,
        'query',
        JSON.stringify({ embedding: queryEmbedding, k, context: c }),
        INDEX_DIR
      ],
      { encoding: 'utf8' }
    );

    if (cp.status !== 0) return res.status(500).send(cp.stderr);

    const retrieved = JSON.parse(cp.stdout);

    const context = retrieved
      .map(r => `Source: ${r.metadata.src}#${r.metadata.part}\n${r.text}`)
      .join("\n\n---\n\n");

    const prompt =
      `Use the following context to answer the question.\n\n${context}\n\nQuestion: ${q}\nAnswer:`;

    const answer = await callGemini(prompt);
    res.send({ answer, retrieved });

  } catch (err) {
    res.status(500).send({ error: err.message });
  }
});


async function callGemini(prompt) {
  if (!GEMINI_API_KEY) throw new Error('GEMINI_API_KEY not set in .env');

  const model = genAi.getGenerativeModel({
    model: 'gemini-2.5-flash',
  })

  const result = await model.generateContent(prompt);
  return result.response.text();
}

app.listen(3000, () => console.log('Javascript RAG server running on http://localhost:3000'));
