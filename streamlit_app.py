import streamlit as st
import torch
import numpy as np
import os
import json
from PIL import Image
from io import BytesIO
import cv2
import time
import re 

# --- Pengecekan Ketersediaan Library ---
try:
    from piq import fsim
    FSIM_AVAILABLE = True
except ImportError:
    # <<< PENTING: FSIM (Feature Similarity Index) adalah metrik kualitas visual lanjutan.
    FSIM_AVAILABLE = False
    fsim = None

try:
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    SKIMAGE_AVAILABLE = True
except Exception:
    # <<< PENTING: psnr dan ssim dari skimage lebih handal, namun ada fallback jika gagal.
    SKIMAGE_AVAILABLE = False
    psnr = None
    ssim = None

try:
    import clip as clip_pkg 
    CLIP_AVAILABLE = True
    CLIP_PKG = clip_pkg
except Exception:
    # <<< PENTING: Library utama untuk embedding teks-gambar.
    CLIP_AVAILABLE = False
    CLIP_PKG = None

try:
    import faiss
    FAISS_AVAILABLE = True
    FAISS_PKG = faiss
except Exception:
    # <<< PENTING: Library utama untuk pencarian nearest neighbor berkecepatan tinggi.
    FAISS_AVAILABLE = False
    FAISS_PKG = None
# --- Akhir Pengecekan Library ---

# --- Konfigurasi Path Indeks dan Dataset ---
INDEX_DIR = "."
FAISS_INDEX_FILENAME = 'clip_faiss_index.bin' # Indeks FAISS berisi vektor gambar
METADATA_FILENAME = 'clip_image_metadata.json' # Metadata berisi path dan original_key

FAISS_INDEX_PATH = os.path.join(INDEX_DIR, FAISS_INDEX_FILENAME)
METADATA_PATH = os.path.join(INDEX_DIR, METADATA_FILENAME)

# --- PENGATURAN PATH ROOT DATASET (WAJIB DILIHAT) ---
# DATASET_ROOT_PATH adalah folder yang berisi folder 'Dataset'
try:
    DATASET_ROOT_PATH = os.path.abspath(os.path.dirname(__file__))
except NameError:
    DATASET_ROOT_PATH = os.path.abspath(".")
# <<< PENTING: Path ini HARUS BENAR agar dapat menemukan gambar Original (Ground Truth).
# --- AKHIR PENGATURAN PATH ROOT DATASET ---

ORIGINAL_CATEGORIES = [
    'Person_Hobbies',
    'Person_SocialInteractions',
    'Person_Work',
    'Person_Vehicle',
    'Person_Sports'
]
EMBEDDING_DIM = 512 # Dimensi vektor embedding CLIP (ViT-B/32)
# --- Akhir Konfigurasi Path ---

@st.cache_resource
def load_clip_and_faiss():
    """Memuat model CLIP dan indeks Faiss hanya sekali."""
    status_messages = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # <<< PENTING: Hanya dijalankan sekali saat aplikasi pertama kali dimuat (efisiensi).
    
    try:
        if not CLIP_AVAILABLE:
            status_messages.append(("error", "Library `clip` tidak ditemukan."))
            return None, None, None, device, []
        model, preprocess = CLIP_PKG.load("ViT-B/32", device=device) # Model yang digunakan
        status_messages.append(("success", f"Model CLIP (ViT-B/32) dimuat pada perangkat: {device}"))

        if not FAISS_AVAILABLE:
            status_messages.append(("error", "Library `faiss` tidak ditemukan."))
            return None, None, None, device, []
        if not os.path.exists(FAISS_INDEX_PATH):
            status_messages.append(("error", f"File indeks Faiss tidak ditemukan di: {FAISS_INDEX_PATH}"))
            return None, None, None, device, []

        index = FAISS_PKG.read_index(FAISS_INDEX_PATH) # Memuat indeks (vektor gambar)
        status_messages.append(("success", f"Indeks Faiss berhasil dimuat dengan total {index.ntotal} embeddings."))

        if not os.path.exists(METADATA_PATH):
            status_messages.append(("error", f"File metadata tidak ditemukan di: {METADATA_PATH}"))
            return None, None, None, device, []

        with open(METADATA_PATH, 'r') as f:
            metadata = json.load(f) # Memuat mapping indeks ke informasi file
        status_messages.append(("success", f"Metadata berhasil dimuat dengan total {len(metadata)} entri."))

        for status, msg in status_messages:
            if status == "success": st.sidebar.success(msg)
            elif status == "error": st.sidebar.error(msg)
            elif status == "warning": st.sidebar.warning(msg)
        
        return model, preprocess, index, device, metadata

    except Exception as e:
        st.sidebar.error(f"Gagal memuat sumber daya: {e}")
        return None, None, None, "cpu", []

# --- Fungsi Pembantu ---

@st.cache_data
def get_original_key(base_filename):
    """
    Mengambil ID numerik unik dari nama file (Original Key).
    """
    # <<< PENTING: Logika ini MENGHAPUS MARKER DEGRADASI dari nama file untuk mendapatkan GT Key.
    name_without_ext, ext = os.path.splitext(base_filename)
    ext = ext.lower()

    if name_without_ext.startswith('COCO_train2014_'):
        name_without_ext = name_without_ext.replace('COCO_train2014_', '')

    # Marker yang harus dihapus (misalnya: _gaussian, _jpeg_low, _density0.5)
    degradation_markers_and_suffixes = [
        '_gaussian', '_poisson', '_salt_pepper', '_motion', '_airydisk', '_resize', '_jpeg',
        '_low', '_medium', '_high', r'_density\d+\.?\d*'
    ]

    cleaned_name = name_without_ext
    for marker in degradation_markers_and_suffixes:
        cleaned_name = re.sub(f'{marker}$', '', cleaned_name, flags=re.IGNORECASE)
    
    match_numeric_id = re.search(r'(\d{6,})$', cleaned_name)
    if match_numeric_id:
        cleaned_name = match_numeric_id.group(1)
    else:
        cleaned_name = re.sub(r'[^0-9]+$', '', cleaned_name)

    match = re.search(r'(\d+)$', cleaned_name)
    if match:
        final_original_id = match.group(1)
    else:
        final_original_id = cleaned_name

    if not ext:
        ext = '.jpg'
    
    return final_original_id + ext
    # <<< PENTING: Hasilnya adalah nama file Original/Ground Truth.

@st.cache_data
def construct_original_image_path(original_key):
    """
    Mencari path lengkap gambar original berdasarkan original_key di folder kategori.
    """
    if not original_key: return None

    name_no_ext, ext = os.path.splitext(original_key)
    candidate_keys = [original_key]
    common_exts = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    for common_ext in common_exts:
        candidate_keys.append(name_no_ext + common_ext)
    
    candidate_keys = list(set([k for k in candidate_keys if k.lower().startswith(name_no_ext.lower())]))


    # Iterasi kategori dan semua kandidat kunci
    for category in ORIGINAL_CATEGORIES:
        for key in candidate_keys:
            # Path yang dicari: DATASET_ROOT_PATH / Dataset / Dataset_Original / Category / OriginalKey.jpg
            path = os.path.join(DATASET_ROOT_PATH, 'Dataset', 'Dataset_Original', category, key)
            if os.path.exists(path):
                return path
    # <<< PENTING: Memastikan path ke gambar Original yang ditemukan oleh CLIP itu valid.

    return None

def compute_ssim_fallback(img1_gray, img2_gray):
    """Lightweight SSIM implementation for 2D grayscale uint8 images (fallback)."""
    try:
        img1 = img1_gray.astype(np.float64)
        img2 = img2_gray.astype(np.float64)
        C1 = (0.01 * 255) ** 2; C2 = (0.03 * 255) ** 2
        kernel = (11, 11); sigma = 1.5
        mu1 = cv2.GaussianBlur(img1, kernel, sigma)
        mu2 = cv2.GaussianBlur(img2, kernel, sigma)
        mu1_sq = mu1 * mu1; mu2_sq = mu2 * mu2; mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.GaussianBlur(img1 * img1, kernel, sigma) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2 * img2, kernel, sigma) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1 * img2, kernel, sigma) - mu1_mu2
        numerator1 = 2 * mu1_mu2 + C1
        numerator2 = 2 * sigma12 + C2
        denominator1 = mu1_sq + mu2_sq + C1
        denominator2 = sigma1_sq + sigma2_sq + C2
        ssim_map = (numerator1 * numerator2) / (denominator1 * denominator2)
        return float(np.mean(ssim_map))
    except Exception: return np.nan

# --- FUNGSI METRIK KUALITAS ---
def calculate_quality_metrics(original_path, degraded_source):
    """
    Menghitung PSNR, SSIM, dan FSIM antara gambar original (path) dan degraded (PIL Image object).
    """
    # <<< PENTING: Gambar Original (hasil retrieval) dibandingkan dengan Gambar Kueri Degradasi.
    if not os.path.exists(original_path):
        return np.nan, np.nan, np.nan

    img_orig_bgr = cv2.imread(original_path)
    if img_orig_bgr is None:
        return np.nan, np.nan, np.nan

    if isinstance(degraded_source, Image.Image):
        img_degr_rgb_np = np.array(degraded_source.convert("RGB"))
        img_degr_bgr = cv2.cvtColor(img_degr_rgb_np, cv2.COLOR_RGB2BGR)
    else:
        return np.nan, np.nan, np.nan
            
    if img_degr_bgr is None:
        return np.nan, np.nan, np.nan

    if img_orig_bgr.shape != img_degr_bgr.shape:
        try: 
            # Resize gambar kueri agar sesuai ukuran gambar original
            img_degr_bgr = cv2.resize(img_degr_bgr, (img_orig_bgr.shape[1], img_orig_bgr.shape[0]))
        except Exception: 
            return np.nan, np.nan, np.nan

    img_orig = cv2.cvtColor(img_orig_bgr, cv2.COLOR_BGR2RGB)
    img_degr = cv2.cvtColor(img_degr_bgr, cv2.COLOR_RGB2BGR)
    img_orig_gray = cv2.cvtColor(img_orig, cv2.COLOR_RGB2GRAY)
    img_degr_gray = cv2.cvtColor(img_degr, cv2.COLOR_RGB2GRAY)

    # Hitung Metrik
    psnr_val = np.nan
    try:
        if SKIMAGE_AVAILABLE and psnr is not None:
            psnr_val = psnr(img_orig, img_degr, data_range=255)
        else:
            psnr_val = float(cv2.PSNR(img_orig_bgr, img_degr_bgr)) 
    except Exception: psnr_val = np.nan

    ssim_val = np.nan
    try:
        if SKIMAGE_AVAILABLE and ssim is not None:
            ssim_val, _ = ssim(img_orig_gray, img_degr_gray, data_range=255, full=True)
        else:
            ssim_val = compute_ssim_fallback(img_orig_gray, img_degr_gray)
    except Exception: ssim_val = np.nan

    fsim_val = np.nan
    if FSIM_AVAILABLE:
        try:
            img_orig_tensor = torch.from_numpy(img_orig).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            img_degr_tensor = torch.from_numpy(img_degr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            fsim_val = fsim(img_orig_tensor.to('cpu'), img_degr_tensor.to('cpu'), reduction='none').item()
        except Exception: fsim_val = np.nan

    # <<< PENTING: Metrik ini menguji *robustness* CLIP terhadap degradasi.
    return psnr_val, ssim_val, fsim_val
# --- AKHIR FUNGSI METRIK KUALITAS ---

def _compute_similarity_from_faiss_score(score, index):
    """Mengkonversi skor Faiss (jarak L2) menjadi similarity (0..1)."""
    # <<< PENTING: Faiss menggunakan jarak L2, harus dikonversi ke Similarity [0..1].
    try:
        D = float(score)
        # 1.0 - (D / 2.0) adalah konversi umum L2 (range 0-2) ke Similarity (range 0-1)
        return 1.0 - (D / 2.0) 
    except Exception:
        return float(score)

# --- FUNGSI RETRIEVAL UTAMA ---

def run_text_retrieval(query_text, k_top_results, max_search_results, model, preprocess, index, device, metadata):
    """Logika pencarian Teks-ke-Gambar. MENGHITUNG RATA-RATA KEMIRIPAN."""
    if not index: return [], 0.0
    try:
        # Encoder Teks CLIP
        text_input = CLIP_PKG.tokenize([query_text]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_input)

        query_embedding = text_features.cpu().numpy().flatten().astype('float32')
        query_embedding = query_embedding / np.linalg.norm(query_embedding) # Normalisasi embedding
        query_embedding = np.expand_dims(query_embedding, axis=0)
    except Exception as e:
        st.error(f"Gagal memproses kueri teks: {e}")
        return [], 0.0

    # Pencarian Faiss
    D_extended, I_extended = index.search(query_embedding, max_search_results)
    results = []; unique_original_keys = set()
    
    for score, idx in zip(D_extended[0], I_extended[0]):
        if idx < 0: continue
        result_in_index = metadata[idx]
        original_key = result_in_index.get('original_key')
        if not original_key: continue

        similarity = _compute_similarity_from_faiss_score(score, index)
        original_image_path = construct_original_image_path(original_key)
        if not original_image_path: continue

        if original_key not in unique_original_keys:
            # <<< PENTING: Memastikan setiap *Original Key* hanya muncul sekali di Top K.
            if len(unique_original_keys) < k_top_results:
                unique_original_keys.add(original_key)
                
                psnr_val, ssim_val, fsim_val = (np.nan, np.nan, np.nan) # Metrik tidak dihitung di sini

                results.append({
                    'original_key': original_key,
                    'similarity': similarity,
                    'path': original_image_path,
                    'psnr': psnr_val,
                    'ssim': ssim_val,
                    'fsim': fsim_val,
                    'is_gt': False 
                })
            else:
                pass

    results_sorted = sorted(results, key=lambda r: float(r.get('similarity', 0.0)), reverse=True)
    for i, r in enumerate(results_sorted, start=1): r['rank'] = i

    average_semantic_similarity = float(np.mean([r['similarity'] for r in results_sorted])) if results_sorted else 0.0
    # <<< PENTING: Sim. Rata-rata adalah metrik kinerja retrieval untuk kueri teks.

    return results_sorted, average_semantic_similarity

def run_image_retrieval(uploaded_file, query_img_pil, k_top_results, max_search_results, model, preprocess, index, device, metadata):
    """
    Logika pencarian Gambar-ke-Gambar.
    """
    if not index: return [], 0.0

    # 1. Ekstraksi Embedding Kueri
    try:
        # Encoder Gambar CLIP
        image_input = preprocess(query_img_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            image_features = model.encode_image(image_input)

        query_embedding = image_features.cpu().numpy().flatten().astype('float32')
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        query_embedding = np.expand_dims(query_embedding, axis=0)

    except Exception as e:
        st.error(f"Gagal memproses gambar kueri: {e}")
        return [], 0.0

    # 2. Tentukan Ground Truth (GT) Original Key
    gt_original_key = get_original_key(uploaded_file.name)
    # <<< PENTING: GT Key ini digunakan untuk memvalidasi Rank 1 (GT Match).

    # 3. Cari di Indeks Faiss
    D_extended, I_extended = index.search(query_embedding, max_search_results)
    results = []; unique_original_keys = set()

    for score, idx in zip(D_extended[0], I_extended[0]):
        if idx < 0: continue
        
        # *** TIDAK ADA FILTER Exact Match di sini (mempertahankan Rank 1) ***
        
        result_in_index = metadata[idx]
        original_key = result_in_index.get('original_key')

        similarity = _compute_similarity_from_faiss_score(score, index)
        original_image_path = construct_original_image_path(original_key)
        
        if not original_image_path: 
            continue 
        
        if original_key not in unique_original_keys:
            if len(unique_original_keys) < k_top_results:
                unique_original_keys.add(original_key)
                
                # Hitung metrik Kualitas vs GAMBAR KUERI (query_img_pil)
                # <<< PENTING: Panggilan fungsi metrik di sini (hanya untuk G-ke-G).
                psnr_val, ssim_val, fsim_val = calculate_quality_metrics(original_image_path, query_img_pil)
                
                is_gt = (original_key == gt_original_key) # Tentukan apakah ini GT Match

                results.append({
                    'rank': len(unique_original_keys),
                    'original_key': original_key,
                    'similarity': similarity,
                    'path': original_image_path,
                    'psnr': psnr_val,
                    'ssim': ssim_val,
                    'fsim': fsim_val,
                    'is_gt': is_gt,
                    'gt_original_key': gt_original_key 
                })
            else:
                pass

    average_semantic_similarity = float(np.mean([r['similarity'] for r in results])) if results else 0.0
    return results, average_semantic_similarity
    # <<< PENTING: Jika is_gt=True, berarti CLIP berhasil menemukan Original Key yang benar.

# Helper: initialize separate session_state entries
if 'last_text_results' not in st.session_state: st.session_state['last_text_results'] = []
if 'last_text_query_info' not in st.session_state: st.session_state['last_text_query_info'] = {}
if 'last_image_results' not in st.session_state: st.session_state['last_image_results'] = []
if 'last_image_query_info' not in st.session_state: st.session_state['last_image_query_info'] = {}

def get_activity_category(original_key):
    """Return the category folder name for an original image key, or 'Unknown'."""
    try:
        full_path = construct_original_image_path(original_key)
        if full_path:
            parts = full_path.split(os.path.sep)
            if 'Dataset_Original' in parts:
                idx = parts.index('Dataset_Original')
                if idx + 1 < len(parts):
                    category = parts[idx + 1]
                    if category in ORIGINAL_CATEGORIES:
                        return category
    except Exception: 
        pass
    
    return "Unknown"

# --- FUNGSI DISPLAY UTAMA ---
def display_results(results, title="Hasil Retrieval Teratas", is_image_query=False):
    """Tampilkan results dalam grid 5 kolom dengan detail di expander (MODIFIED)."""
    st.subheader(title)
    if not results:
        st.info("Tidak ada hasil untuk ditampilkan. Cek apakah file Original Key dapat ditemukan di folder Dataset_Original/[Category]/.")
        return

    try:
        sorted_results = sorted(results, key=lambda r: float(r.get('similarity', 0.0)), reverse=True)
    except Exception:
        sorted_results = results

    for i, r in enumerate(sorted_results[:30], start=1): r['rank'] = i

    to_show = sorted_results[:30]
    
    # MODIFIKASI: Mengubah per_row dari 6 menjadi 5
    per_row = 5 
    rows = (len(to_show) + per_row - 1) // per_row
    
    gt_key = to_show[0].get('gt_original_key') if is_image_query and to_show else None
    
    for r in range(rows):
        cols = st.columns(per_row)
        start = r * per_row
        end = start + per_row
        for i, item in enumerate(to_show[start:end]):
            col = cols[i]
            with col:
                path = item.get('path')
                category = get_activity_category(item.get('original_key', ''))
                
                # Status GT
                gt_status = ""
                if is_image_query and item.get('is_gt'):
                    gt_status = f"" # Tanda visual jika hasil sesuai GT
                
                # Informasi utama yang ditampilkan langsung
                st.markdown(f"**Rank {item.get('rank', '?')}** {gt_status}")
                st.markdown(f"**Sim:** `{item.get('similarity', 0.0):.4f}`")
                
                # Tampilkan gambar
                try:
                    if path and os.path.exists(path):
                        img = Image.open(path)
                        st.image(img, use_container_width=True)
                    else:
                        st.text(f"Gambar Original Gagal Ditemukan")
                except Exception:
                    st.text("Error memuat gambar")

                # Detail tersembunyi di dalam expander
                with st.expander("Detail & Metrik Kualitas"):
                    if 'original_key' in item:
                        st.markdown(f"**Original Key:** `{item['original_key']}`")
                        
                        st.markdown(f"**Kategori Aktivitas:** `{category}`")
                    
                    if is_image_query:
                        psnr_v = item.get('psnr'); ssim_v = item.get('ssim'); fsim_v = item.get('fsim')
                        
                        # --- Logic yang memastikan N/A tetap ditampilkan ---
                        psnr_str = f"`{psnr_v:.2f}`" if isinstance(psnr_v, (int,float)) and not np.isnan(psnr_v) else "`N/A`"
                        ssim_str = f"`{ssim_v:.4f}`" if isinstance(ssim_v, (int,float)) and not np.isnan(ssim_v) else "`N/A`"
                        fsim_str = f"`{fsim_v:.4f}`" if isinstance(fsim_v, (int,float)) and not np.isnan(fsim_v) else "`N/A`"
                        
                        st.markdown(f"- **PSNR**: {psnr_str}")
                        st.markdown(f"- **SSIM**: {ssim_str}")
                        st.markdown(f"- **FSIM**: {fsim_str}")
                        # <<< PENTING: Tempat metrik kualitas ditampilkan dan divalidasi.
                        
                        # Peringatan tambahan hanya jika semua N/A
                        if np.isnan(psnr_v) and np.isnan(ssim_v) and np.isnan(fsim_v):
                            st.error("Metrik N/A: Cek path DATASET_ROOT_PATH Anda.")
                            
# --- AKHIR FUNGSI DISPLAY UTAMA ---


# --- PAGE RENDER FUNCTIONS ---
def render_home():
    st.header("Home —  CBIR CLIP 🖼️")
    tab1, tab2, tab3 = st.tabs(["Latar Belakang", "Fitur Utama", "Status Device"])
    with tab1:
        st.markdown(
        "Sistem ini menyediakan pencarian gambar berbasis konten (Content-Based Image Retrieval) menggunakan model CLIP.\n\n"
        "Tujuan sistem ini adalah untuk memfasilitasi pencarian gambar yang relevan berdasarkan deskripsi teks atau contoh gambar. "
    )
    st.caption("Mulai: Pilih 'Search & Results' di sidebar untuk melakukan pencarian.")

    with tab2:
        st.markdown("**Fitur yang Tersedia:**")
        st.markdown("- **Pencarian Teks-ke-Gambar**")
        st.markdown("- **Pencarian Gambar-ke-Gambar** (Dioptimasi untuk menguji pemahaman CLIP terhadap gambar **Degradasi**)")
        st.markdown("- **Metrik Kualitas Visual** (PSNR/SSIM/FSIM) yang dihitung antara **Hasil Original** dan **Gambar Kueri Unggahan**.")
    with tab3:
        st.subheader("Status Device yang Dimuat")
        st.info("Lihat sidebar untuk detail lengkap status pemuatan model dan indeks.")
        if st.session_state.get('resources_ready', False):
            st.success("Semua sumber daya (CLIP, FAISS, Metadata) berhasil dimuat dan siap digunakan.")
        else:
            st.error("Ada komponen yang belum dimuat atau error saat pemuatan. Harap periksa pesan error di sidebar.")

def render_search_page(model, preprocess, index, device, metadata, resources_ready, k_results, max_search):
    st.header("Search & Results 🔎")
    if not resources_ready:
        st.error("Model atau indeks belum dimuat — tidak dapat melakukan pencarian.")
        return
    tab_text, tab_image = st.tabs(["Teks-ke-Gambar", "Gambar-ke-Gambar"])

    with tab_text:
        st.subheader("Masukkan Deskripsi Teks")
        text_query = st.text_input("Deskripsi:", max_chars=200, key="text_query_input", placeholder="Contoh: Seorang chef bekerja di restoran")
        
        col_search_t, col_info_t = st.columns([1, 3])
        with col_search_t:
            if st.button("Cari (Teks)"):
                if text_query:
                    start_time = time.time()
                    with st.spinner("Mencari di indeks Faiss..."):
                        results, avg_sim = run_text_retrieval(text_query, k_results, max_search, model, preprocess, index, device, metadata)
                    end_time = time.time()
                    elapsed_time = end_time - start_time
                    st.session_state['last_text_results'] = results
                    st.session_state['last_text_query_info'] = {"type": "text", "query": text_query, "avg_sim": avg_sim, "time": elapsed_time}
                    st.success(f"Ditemukan {len(results)} hasil original unik.")
        
        st.markdown("---")
        text_info = st.session_state.get('last_text_query_info', {})
        if text_info and st.session_state['last_text_results']:
            st.info(
                f"**Kueri Teks:** `{text_info['query']}` | "
                f"**Waktu Pencarian:** `{text_info.get('time', 0.0):.4f} detik` | "
                f"**Sim. Rata-rata Top:** `{text_info.get('avg_sim', 0.0):.4f}`"
            )
            display_results(st.session_state['last_text_results'], title="Hasil Terbaik (Teks)", is_image_query=False)
        else:
            st.info("Hasil pencarian teks akan tampil di sini.")

    with tab_image:
        st.subheader("Unggah Gambar Kueri")
        uploaded_file = st.file_uploader("Unggah gambar:", type=['jpg', 'jpeg', 'png'], key="upload_search")
        
        if uploaded_file is not None:
            col_img_prev, col_img_btn = st.columns([1, 3])
            try:
                query_img_pil = Image.open(uploaded_file)
            except Exception as e:
                st.error(f"Gagal memuat file gambar: {e}")
                query_img_pil = None
            
            if query_img_pil is not None:
                with col_img_prev:
                    st.image(query_img_pil, caption="Gambar kueri", width=200)

                with col_img_btn:
                    st.markdown("")
                    st.markdown("")
                    if st.button("Cari (Gambar)"):
                        start_time = time.time()
                        with st.spinner("Mencari di indeks Faiss dan menghitung metrik..."):
                            results, avg_sim = run_image_retrieval(uploaded_file, query_img_pil, k_results, max_search, model, preprocess, index, device, metadata)
                        end_time = time.time()
                        elapsed_time = end_time - start_time
                        st.session_state['last_image_results'] = results
                        st.session_state['last_image_query_info'] = {"type": "image", "query": getattr(uploaded_file, "name", "uploaded_image"), "avg_sim": avg_sim, "time": elapsed_time}
                        st.success(f"Ditemukan {len(results)} hasil original unik.")
        
        st.markdown("---")
        image_info = st.session_state.get('last_image_query_info', {})
        if image_info and st.session_state['last_image_results']:
            gt_key = st.session_state['last_image_results'][0].get('gt_original_key', 'N/A')
            st.info(
                f"**Kueri Gambar:** `{image_info['query']}` | "
                f"**Waktu Pencarian:** `{image_info.get('time', 0.0):.4f} detik`"
            )
            display_results(st.session_state['last_image_results'], title="Hasil Terbaik (Gambar)", is_image_query=True)
        elif uploaded_file is not None:
            st.info("Tekan tombol 'Cari (Gambar)' untuk melihat hasilnya.")

def render_about():
    st.header("About — Latar Belakang & Model 💭")
    tab_model, tab_dataset, tab_dev = st.tabs(["Teknologi Model", "Struktur Data", "Informasi Pengembang"])
    with tab_model:
        st.subheader("CLIP (Contrastive Language-Image Pretraining)")
        st.markdown("- **Tujuan Utama:** Menghasilkan representasi *embedding* yang sama (vektor 512 dimensi) untuk teks dan gambar yang memiliki makna semantik serupa.")
        st.markdown("- **Arsitektur:** Model ini terdiri dari dua komponen utama: **Image Encoder** dan **Text Encoder**, yang dilatih secara *kontrasif* pada miliaran pasangan teks-gambar.")
        st.markdown("- **Fungsi:** Memungkinkan perbandingan langsung (misalnya, menggunakan *cosine similarity*) antara vektor kueri teks dan vektor gambar di dalam indeks FAISS.")
        st.markdown("---")
        st.subheader("FAISS (Facebook AI Similarity Search)")
        st.markdown("- **Fungsi:** Bertugas untuk menyimpan embedding dari seluruh database dan melakukan proses pencarian vektor yang mirip dan relevan. ")
        st.markdown("- **Mekanisme:** Melakukan pencarian **K-Nearest Neighbors (KNN)** yang sangat cepat pada miliaran vektor gambar, jauh lebih cepat daripada pencarian database tradisional.")

    with tab_dataset:
        st.subheader("Struktur Dataset")
        st.markdown("Dataset diorganisir berdasarkan kategori aktivitas manusia.")
        st.markdown(f"- Kategori tersebut terdiri dari: **{', '.join(ORIGINAL_CATEGORIES)}**.")
        st.markdown("---")
        st.subheader("Metrik Kualitas Visual")
        st.markdown("Metrik ini digunakan untuk menguji seberapa baik CLIP mempertahankan 'identitas' gambar meskipun telah mengalami **degradasi**.")
        st.markdown("- **PSNR (Peak Signal-to-Noise Ratio):** Mengukur rasio puncak daya sinyal terhadap daya *noise* yang mendistorsi fidelitasnya. Nilai **lebih tinggi** menunjukkan gambar hasil lebih mirip dengan gambar asli (sedikit *noise*/degradasi).")
        st.markdown("- **SSIM (Structural Similarity Index):** Mengukur kemiripan struktur, kontras, dan kecerahan antara dua gambar. Nilai **mendekati 1** menunjukkan kemiripan struktural yang tinggi.")
        st.markdown("- **FSIM (Feature Similarity Index):** Mengukur kemiripan berdasarkan fitur informasi fase (Phase Congruency) yang diyakini lebih sesuai dengan persepsi visual manusia. Nilai **mendekati 1** menunjukkan kemiripan visual yang tinggi.")
        st.markdown("- **Perhitungan Metrik:** Nilai metrik dihitung antara **Gambar Original yang Ditemukan** (Hasil Retrieval) dengan **Gambar Kueri Unggahan User** (Gambar Degradasi) untuk memvalidasi pemetaan Ground Truth.")
    with tab_dev:
        st.subheader("Kontak & Informasi Pengembang")
        st.markdown("Nama: Kelly Christella Gywen")
        st.markdown("NIM: 5352220207")
        st.markdown("Kontak: [kelly.christella19@gmail.com]")

def render_help():
    st.header("Help — Panduan Penggunaan 🧐")
    col_config, col_search = st.columns(2)
    with col_config:
        st.subheader("1. Konfigurasi Awal (Sidebar)")
        st.warning("Pastikan status pemuatan model di sidebar berwarna hijau (SUCCESS).")
    with col_search:
        st.subheader("2. Prosedur Pencarian")
        with st.expander("A. Teks-ke-Gambar"):
            st.markdown("1. Masuk ke tab **Teks-ke-Gambar**.")
            st.markdown("2. Masukkan deskripsi teks (misalnya, *'Seorang chef bekerja di restoran'*).")
            st.markdown("3. Tekan tombol **Cari (Teks)**.")
            
        with st.expander("B. Gambar-ke-Gambar"):
            st.markdown("1. Unggah gambar terdegradasi (blur, noise) yang berasal dari dataset.")
            st.markdown("2. Tekan tombol **Cari (Gambar)**.")
            
    st.markdown("---")
    st.subheader("3. Membaca Hasil")
    st.markdown("- **Similarity (Sim.)**: Nilai [0..1] — semakin tinggi semakin relevan.")
    st.markdown("- **PSNR/SSIM/FSIM:** Nilai ini dihitung antara **Gambar Original Hasil Retrieval** dan **Gambar Kueri Unggahan User**.")

    st.markdown("---")
    st.subheader("4. Spesifikasi Device")
    st.markdown("""
    - Processor: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (3.00 GHz)
    - Memory: 12 GB
    - Storage: 512 GB SSD
    - System Type: 64-bit operating system, x64-based processor
    """)

# --- MAIN APP FLOW ---
st.set_page_config(layout="wide", page_title="CLIP CBIR dengan Streamlit")
st.title("CLIP Content-Based Image Retrieval (CBIR)")

# Sidebar for Configuration & Status
with st.sidebar:

    page = st.radio("Navigation", ["Home", "Search & Results", "About", "Help"])
 
    st.markdown("---")
    st.subheader("Status & Pemuatan Model")
    
    model, preprocess, index, device, metadata = load_clip_and_faiss()
    resources_ready = bool(model is not None and preprocess is not None and index is not None)
    
    st.session_state['resources_ready'] = resources_ready

    st.subheader("Pengaturan Retrieval")
    k_results = st.slider("Jumlah Gambar Original", 1, 50, 10) # Top K hasil yang ditampilkan
    max_search = st.slider("Max Hasil Faiss yang Dicari", 100, 1000, 200, step=50) # Jumlah vektor terdekat yang dicari Faiss
    # <<< PENTING: Pengaturan ini memengaruhi kecepatan dan akurasi pencarian Faiss.
 
    st.markdown("---")
    st.markdown(
        """
        **Model Info:** CLIP (ViT-B/32)
        """
    )


# Page dispatcher
if page == "Home":
    render_home()
elif page == "Search & Results":
    render_search_page(model, preprocess, index, device, metadata, resources_ready, k_results, max_search)
elif page == "About":
    render_about()
elif page == "Help":
    render_help()
else:
    st.info("Pilih modul dari sidebar.")