# AI-Enhanced Mental Health Counselor Training Web Application

**Student:** Xiaoxi Gao  
**Course:** CSE 498 – AI in Healthcare and Robotics  
**Platform:** Streamlit  
**Server Environment:** Lehigh University MAGIC GPU Server  

## 1. Project Overview

This project extends the Mental Health Counselor Training Web Application developed in Lab 3.

The system provides an interactive environment in which counselor trainees can practice conversations with AI-simulated patients. The original Lab 3 functionality, including user authentication, simulated patients, conversation history, and automated session evaluation, is preserved.

Four additional AI-assisted training features were implemented:

1. AI-Assisted Response Suggestions
2. Conversational Emotion Analysis
3. Speech-to-Text Interaction
4. RAG-Based Knowledge Retrieval

The application is intended for educational and counselor-training purposes only. It is not a clinical diagnostic system and does not replace professional mental health care.

---

## 2. Implemented Features

### Feature 1 – AI-Assisted Response Suggestions

After each simulated patient response, the system generates three optional counseling responses:

- Empathetic Response
- Reflective Listening
- Open-Ended Question

The suggestions are generated with the Gemini API using the current conversation context.

The trainee may:

- select a suggested response,
- edit it before sending,
- ignore all suggestions, or
- regenerate a new set of suggestions.

The purpose of this feature is to support counseling-skills practice without automatically replacing the trainee's own decision-making.

---

### Feature 2 – Conversational Emotion Analysis

The system analyzes the simulated patient's latest message using a local DistilRoBERTa-based emotion classification model.

The interface displays:

- Primary emotion
- Secondary emotion signal
- Confidence scores
- Training cue

The model runs locally on the university GPU environment.

This feature is intended to help counselor trainees notice emotional signals in a conversation. The output is an automated text-emotion estimate and is not a clinical diagnosis.

---

### Feature 3 – Speech-to-Text Interaction

Counselor trainees can provide responses using voice input in two ways:

- Record Audio directly through the browser
- Upload an existing audio file

Speech is transcribed using `faster-whisper` with the `small.en` model.

The transcription pipeline uses CUDA when available.

The resulting transcript is displayed before sending. The trainee must explicitly select:

`Use Transcript as Response`

The transcript is then copied into the editable counselor response box, where it can be reviewed and corrected before being sent to the simulated patient.

Supported upload formats include:

- WAV
- MP3
- M4A
- MP4
- MPEG
- WebM

Browser microphone recording is accessed through an SSH local port-forwarding connection using `localhost`.

---

### Feature 4 – RAG-Based Knowledge Retrieval

The system includes a Retrieval-Augmented Generation (RAG) module that provides evidence-based counselor training guidance.

The RAG pipeline consists of:

1. Curated mental-health and counseling knowledge documents
2. Sentence Transformer embeddings
3. FAISS semantic similarity search
4. Similarity filtering
5. Gemini-based guidance generation
6. Source attribution in the interface

Embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

The retriever uses a minimum semantic similarity threshold of:

`0.35`

The knowledge base currently includes curated material derived from:

- National Institute of Mental Health (NIMH)
- World Health Organization (WHO)
- Substance Abuse and Mental Health Services Administration (SAMHSA)

Retrieved passages are shown together with:

- Source title
- Organization
- Similarity score
- Source URL

Gemini uses the retrieved evidence to generate concise counselor-training guidance.

The generated guidance is for educational support only.

---

## 3. System Architecture

The overall workflow is:

Simulated Patient  
→ Conversation Context  
→ Emotion Analysis  
→ AI Response Suggestions  
→ RAG Knowledge Retrieval  
→ Evidence-Based Guidance  
→ Counselor Text / Speech Input  
→ Simulated Patient Response

The system combines cloud-based Gemini generation with local GPU-based models for emotion analysis, speech transcription, and semantic retrieval.

---

## 4. Technologies

### Web Application

- Streamlit 1.65.0
- Python 3.12
- SQLite

### Generative AI

- Google Gemini API
- `google-genai==2.28.0`

The Gemini API key is stored as an environment variable and is not included in the submitted source code.

### Emotion Analysis

- Transformers
- DistilRoBERTa-based emotion classifier
- PyTorch
- CUDA

### Speech-to-Text

- faster-whisper 1.2.1
- Whisper `small.en`
- CUDA acceleration
- PyAV

### RAG

- sentence-transformers 6.3.0
- `all-MiniLM-L6-v2`
- FAISS CPU 1.16.0
- Gemini API

---

## 5. Hardware Environment

The project was developed and tested on the Lehigh University MAGIC GPU server.

The server provides NVIDIA GeForce RTX 2080 Ti GPUs.

The project virtual environment successfully detected CUDA.

Example tested PyTorch environment:

`PyTorch 2.15.0+cu132`

CUDA availability:

`True`

---

## 6. Project Structure

```text
mental_health_class_project/
├── app.py
├── auth.py
├── database.py
├── emotion_model.py
├── rag_model.py
├── speech_model.py
├── test_rag.py
├── requirements.txt
├── README.md
├── data/
├── knowledge_base/
└── screenshots/