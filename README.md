# 🚦 Algerian Traffic Law Chatbot

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.34+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A RAG-based chatbot for answering questions about Algerian traffic laws. Built with modern AI technologies and **100% free APIs**.

![Chatbot Demo](https://via.placeholder.com/800x400?text=Traffic+Law+Chatbot+Demo)

## ✨ Features

- 🤖 **AI-Powered**: Groq's Llama 3.3 70B for intelligent responses
- 🔍 **Semantic Search**: Jina AI embeddings with FAISS vector database
- 🌍 **Arabic Support**: Full RTL support for Arabic text
- 🎨 **Beautiful UI**: Modern Streamlit interface with dark theme
- 💰 **100% Free**: Uses only free-tier APIs

## �️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Chat Model** | Groq Llama 3.3 70B |
| **Embeddings** | Jina AI |
| **Vector DB** | FAISS |
| **UI Framework** | Streamlit |
| **PDF Processing** | PyMuPDF |

## � Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/traffic-law-chatbot.git
cd traffic-law-chatbot
```

### 2. Create virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your API keys
```

### 5. Add your PDF
Place your traffic law PDF in `data/raw/traffic_law.pdf`

## � Usage

### Step 1: Ingest PDF
```bash
python src/ingest.py
```

### Step 2: Run chatbot
```bash
streamlit run src/app.py
```

### Step 3: Open browser
```
http://localhost:8502
```

## 📁 Project Structure

```
traffic-law-chatbot/
├── 📂 data/
│   ├── 📂 raw/           # PDF documents
│   └── 📂 processed/     # Vector database
├── 📂 src/
│   ├── 📄 __init__.py    # Package init
│   ├── 📄 app.py         # Streamlit application
│   ├── 📄 config.py      # Configuration settings
│   ├── 📄 embeddings.py  # Jina AI embeddings
│   └── 📄 ingest.py      # PDF ingestion pipeline
├── 📄 .env.example       # Environment template
├── 📄 .gitignore         # Git ignore rules
├── 📄 LICENSE            # MIT License
├── 📄 README.md          # This file
└── 📄 requirements.txt   # Dependencies
```

## 🔑 API Keys

| Service | Free Tier | Get Key |
|---------|-----------|---------|
| **Groq** | 500K tokens/day | [console.groq.com](https://console.groq.com) |
| **Jina AI** | 1M tokens | [jina.ai](https://jina.ai) |

## 💡 Example Questions

```
ما هي شروط التجاوز الآمن؟
ما هي الحالات التي يُمنع فيها التجاوز؟
ماذا أفعل إذا تعطلت سيارتي في الطريق السريع؟
ما هي الأولويات عند تقاطع طرق بدون إشارات؟
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

Built with ❤️ using Python

---

⭐ Star this repo if you found it helpful!
