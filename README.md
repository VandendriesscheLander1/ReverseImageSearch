# 🔍 CLIP Reverse Image Search

A simple reverse image search engine built with **OpenAI's CLIP** model, **ChromaDB** for vector storage, and **Streamlit** for the frontend.

## 🚀 Features
- **Semantic Search:** Find images based on visual content similarity using CLIP.
- **Persistent Storage:** Uses ChromaDB to store image embeddings, so you only have to index the dataset once.
- **Incremental Indexing:** Automatically detects and indexes only new images added to your dataset folder.
- **User-friendly UI:** Easy-to-use Streamlit web interface for uploading queries and viewing results.

## 🛠️ Setup

### 1. Prerequisites
- Python 3.9+
- An NVIDIA GPU (Recommended for faster indexing, though CPU works)

### 2. Install Dependencies
```powershell
pip install torch torchvision transformers pillow streamlit chromadb tqdm
```

### 3. Get the Dataset
Download the COCO `val2017` dataset (or any folder of images):
```powershell
# Using PowerShell
Invoke-WebRequest http://images.cocodataset.org/zips/val2017.zip -OutFile val2017.zip
Expand-Archive val2017.zip -DestinationPath .
```

## 🎮 How to Run

1. Start the Streamlit app:
   ```powershell
   streamlit run image_search.py
   ```
2. **Index the images:** In the sidebar, set your dataset directory (default is `./val2017`) and click **"Index/Update Dataset"**.
3. **Search:** Once indexing is complete, upload any image (`.jpg`, `.png`, `.jpeg`) to find the most similar matches in your dataset.

## 📂 Project Structure
- `image_search.py`: Core logic for CLIP embedding, ChromaDB management, and Streamlit UI.
- `chroma_db/`: Directory where embeddings are persistently stored.
- `val2017/`: (Created after unzipping) Your source image dataset.

