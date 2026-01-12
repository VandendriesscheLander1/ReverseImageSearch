import os
import glob
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
import streamlit as st
import chromadb

# --- CONFIGURATION ---
COCO_IMG_DIR = "./val2017" 
MODEL_ID = "openai/clip-vit-base-patch32"
BATCH_SIZE = 32
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "image_embeddings"

class ImageSearchEngine:
    def __init__(self, model_id, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        st.sidebar.info(f"Using Device: **{self.device.upper()}**")
        print(f"Loading CLIP model ({model_id}) on {self.device}...")
        
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model.eval()
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    def load_and_index_dataset(self, image_folder):
        """
        Loads all images from the folder, checks if they are in Chroma, and embeds new ones.
        """
        # Get all jpg images
        all_image_paths = glob.glob(os.path.join(image_folder, "*.jpg"))
        if not all_image_paths:
             all_image_paths += glob.glob(os.path.join(image_folder, "*.jpeg"))

        if not all_image_paths:
            print(f"Warning: No images found in {image_folder}.")
            return

        print(f"Found {len(all_image_paths)} images in folder.")
        all_image_abs_paths = [os.path.abspath(p) for p in all_image_paths]
        
        
        existing_ids = set(self.collection.get(include=[])["ids"]) # Get all IDs currently in the DB
        
        paths_to_embed = [p for p in all_image_abs_paths if p not in existing_ids]
        
        print(f"Images already indexed: {len(existing_ids)}")
        print(f"Images to embed: {len(paths_to_embed)}")

        if not paths_to_embed:
            print("All images are already indexed!")
            return

        # Process new images in batches
        progress_bar = tqdm(range(0, len(paths_to_embed), BATCH_SIZE))
        for i in progress_bar:
            batch_paths = paths_to_embed[i : i + BATCH_SIZE]
            
            images = []
            valid_paths = []
            
            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    images.append(img)
                    valid_paths.append(path)
                except Exception as e:
                    print(f"Skipping corrupt image {path}: {e}")

            if not images:
                continue

            # Preprocess and embed
            inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.get_image_features(**inputs)
            
            # Normalize
            outputs = outputs / outputs.norm(p=2, dim=-1, keepdim=True)
            outputs = outputs.cpu().numpy().tolist() # Convert to list for Chroma

            # Add to Chroma
            self.collection.add(
                embeddings=outputs,
                documents=valid_paths, # We store the path as the "document" text for easy retrieval
                ids=valid_paths        # Use path as ID to prevent duplicates
            )
            
        print("Indexing complete.")

    def find_similar(self, query_image, top_k=5):
        """
        Takes a single image, computes its embedding, and queries ChromaDB.
        """
        # Load query image if it's a path
        if isinstance(query_image, str):
            try:
                query_img = Image.open(query_image).convert("RGB")
            except Exception as e:
                print(f"Could not load query image: {e}")
                return []
        else:
            query_img = query_image.convert("RGB")

        # Get embedding for query
        inputs = self.processor(images=query_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            query_emb = self.model.get_image_features(**inputs)
            query_emb = query_emb / query_emb.norm(p=2, dim=-1, keepdim=True)
            query_emb = query_emb.cpu().numpy().tolist()

        # Query Chroma
        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=top_k
        )
        
        # Format results
        # Chroma returns lists of lists (one list per query). We only have 1 query.
        # results["ids"][0], results["distances"][0], etc.
        # Note: Chroma returns DISsimilarity (distance) by default for L2, 
        # but if we normalized, dot product is cosine similarity. 
        # By default chroma uses L2. Cosine distance = 1 - Cosine Similarity.
        # We can configure the collection to use cosine if we want, but L2 on normalized vectors is monotonic to cosine.
        # L2 = 2 - 2*cos_sim for unit vectors. So smallest L2 is highest similarity.
        
        formatted_results = []
        if results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            distances = results["distances"][0] # Smaller is better
            
            for path, dist in zip(ids, distances):
                # Convert L2 distance back to approx similarity score for display if desired, 
                # or just display distance (lower is better)
                score = 1 - (dist / 2) # Crude approximation if we assume L2 on unit sphere
                formatted_results.append({
                    "path": path,
                    "score": score
                })
        
        return formatted_results

# --- STREAMLIT APP ---
def main():
    st.set_page_config(page_title="Reverse Image Search", layout="wide")
    st.title("Reverse Image Search with CLIP & ChromaDB ")
    st.markdown("Upload an image to find similar images in the COCO dataset.")

    # Sidebar configuration
    st.sidebar.header("Configuration")
    dataset_dir = st.sidebar.text_input("Dataset Directory", COCO_IMG_DIR)
    
    # Initialize Engine (Cached)
    @st.cache_resource(show_spinner="Loading Model and Connecting to DB...")
    def get_engine():
        return ImageSearchEngine(MODEL_ID)

    engine = get_engine()

    # Indexing button (so we don't auto-index on every reload unexpectedly, or we can check status)
    if st.sidebar.button("Index/Update Dataset"):
        if os.path.exists(dataset_dir):
            with st.spinner("Indexing... this might take a while for new images"):
                engine.load_and_index_dataset(dataset_dir)
            st.success("Indexing finished!")
        else:
            st.error(f"Directory {dataset_dir} not found.")

    # Show Collection Stats
    try:
        count = engine.collection.count()
        st.sidebar.info(f"Images in Database: {count}")
    except:
        st.sidebar.warning("Could not connect to database.")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 2])
        
        image = Image.open(uploaded_file)
        
        with col1:
            st.image(image, caption='Query Image', width=300)
        
        with col2:
            st.write("### Search Results")
            # Only search if we have data
            if engine.collection.count() > 0:
                with st.spinner("Searching..."):
                    matches = engine.find_similar(image, top_k=5)
                
                if matches:
                    cols = st.columns(len(matches))
                    for i, match in enumerate(matches):
                        with cols[i]:
                            st.image(match['path'], caption=f"Score: {match['score']:.4f}", width=200)
                            st.caption(os.path.basename(match['path']))
                else:
                    st.write("No matches found.")
            else:
                st.warning("Database is empty. Please index the dataset (Sidebar) first.")

if __name__ == "__main__":
    main()
