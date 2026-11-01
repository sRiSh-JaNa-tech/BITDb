import os
import sys
import numpy as np

# Resolve model paths relative to THIS file
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, '..'))
_MODEL_PATH = os.path.abspath(os.path.join(_PROJECT_ROOT, 'models', 'local_minilm'))
_OV_MODEL_PATH = os.path.abspath(os.path.join(_PROJECT_ROOT, 'models', 'openvino_minilm'))

_HAS_LOCAL_MINILM = os.path.isdir(_MODEL_PATH) and os.path.isfile(os.path.join(_MODEL_PATH, "config.json"))
_MODEL_NAME_OR_PATH = _MODEL_PATH if _HAS_LOCAL_MINILM else "sentence-transformers/all-MiniLM-L6-v2"

backend_type = "cpu"
ov_model = None
ov_tokenizer = None
st_model = None

def _detect_nvidia_hardware() -> bool:
    """Check if NVIDIA GPU hardware or drivers are present on the host."""
    import shutil
    if shutil.which("nvidia-smi") is not None:
        return True
    if os.name == "nt":
        for p in [
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ]:
            if os.path.isfile(p):
                return True
    return False

def _warn_nvidia_no_cuda(torch_ver: str):
    print(f"[vendor.py] NOTICE: NVIDIA GPU detected on machine, but installed PyTorch ({torch_ver}) is CPU-only.", flush=True)
    print(f"[vendor.py]         To enable NVIDIA CUDA acceleration, run in your environment:", flush=True)
    print(f"[vendor.py]         pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu121", flush=True)

def _try_init_cuda(preferred_device: str = None) -> bool:
    global backend_type, st_model
    try:
        import torch
        if not torch.cuda.is_available():
            if _detect_nvidia_hardware():
                _warn_nvidia_no_cuda(getattr(torch, "__version__", "unknown"))
            return False
        
        target_dev = "cuda"
        dev_idx = 0
        if preferred_device:
            pref = preferred_device.strip().lower()
            digits = "".join([c for c in pref if c.isdigit()])
            if digits:
                idx = int(digits)
                if idx < torch.cuda.device_count():
                    target_dev = f"cuda:{idx}"
                    dev_idx = idx

        from sentence_transformers import SentenceTransformer
        gpu_name = torch.cuda.get_device_name(dev_idx)
        st_model = SentenceTransformer(_MODEL_NAME_OR_PATH, device=target_dev, local_files_only=_HAS_LOCAL_MINILM)
        st_model.eval()
        for param in st_model.parameters():
            param.requires_grad = False
        backend_type = "cuda" if target_dev == "cuda" else target_dev
        print(f"[vendor.py] Hardware Acceleration: NVIDIA CUDA {target_dev} ({gpu_name}) active.", flush=True)
        return True
    except Exception as e:
        if os.environ.get("BITDB_DEBUG"):
            print(f"[vendor.py] DEBUG: CUDA initialization failed: {e}", flush=True)
        return False

def _enumerate_openvino_gpus(core):
    """
    Enumerate all available GPU devices in OpenVINO with their attributes:
    Returns list of dicts:
    [
        {
            "id": "GPU.1",
            "name": "Intel(R) Arc(TM) A770 Graphics (dGPU)",
            "is_discrete": True,
            "is_integrated": False,
            "aliases": {"gpu1", "gpu.1", "dgpu", "discrete"}
        }, ...
    ]
    Sorted so that Discrete GPUs (dGPU) come first, followed by Integrated GPUs (iGPU).
    """
    gpu_dev_ids = []
    
    # 1. Check devices in core.available_devices
    for dev in core.available_devices:
        if dev.startswith("GPU"):
            gpu_dev_ids.append(dev)
            
    # 2. Check sub-devices via AVAILABLE_DEVICES property on "GPU"
    try:
        sub_ids = core.get_property("GPU", "AVAILABLE_DEVICES")
        for sub in sub_ids:
            cand = f"GPU.{sub}"
            if cand not in gpu_dev_ids:
                gpu_dev_ids.append(cand)
    except Exception:
        pass
        
    # If sub-devices like GPU.0 or GPU.1 exist, drop bare "GPU" to avoid duplicates
    if any("." in d for d in gpu_dev_ids) and "GPU" in gpu_dev_ids:
        gpu_dev_ids.remove("GPU")
        
    # If no specific GPU found yet, fall back to "GPU" if supported
    if not gpu_dev_ids and "GPU" in core.available_devices:
        gpu_dev_ids.append("GPU")
        
    devices_info = []
    for dev_id in gpu_dev_ids:
        try:
            name = core.get_property(dev_id, "FULL_DEVICE_NAME")
        except Exception:
            name = dev_id
            
        try:
            raw_type = str(core.get_property(dev_id, "DEVICE_TYPE")).upper()
        except Exception:
            raw_type = ""
            
        name_upper = name.upper()
        is_discrete = ("DISCRETE" in raw_type) or ("DGPU" in name_upper) or ("ARC" in name_upper)
        is_integrated = ("INTEGRATED" in raw_type) or ("IGPU" in name_upper)
        
        # Build normalized aliases for matching (e.g. 'gpu0', 'gpu.0', 'igpu', 'gpu1', 'gpu.1', 'dgpu')
        aliases = {
            dev_id.lower(),
            dev_id.replace(".", "").lower(),
            dev_id.replace(":", "").lower(),
        }
        if is_discrete:
            aliases.add("dgpu")
            aliases.add("discrete")
        if is_integrated:
            aliases.add("igpu")
            aliases.add("integrated")
            
        devices_info.append({
            "id": dev_id,
            "name": name,
            "is_discrete": is_discrete,
            "is_integrated": is_integrated,
            "aliases": aliases,
        })
        
    # Sort priority: Discrete GPUs (dGPU) first, then Integrated GPUs (iGPU)
    devices_info.sort(key=lambda d: (not d["is_discrete"], d["id"]))
    return devices_info

def _try_init_openvino(preferred_device: str = None) -> bool:
    global backend_type, ov_model, ov_tokenizer
    try:
        if not os.path.exists(_OV_MODEL_PATH):
            return False
        import openvino as ov
        core = ov.Core()
        
        # If requesting CPU explicitly
        if preferred_device and preferred_device.strip().upper() == "CPU":
            if "CPU" not in core.available_devices:
                return False
            from transformers import AutoTokenizer
            from optimum.intel.openvino import OVModelForFeatureExtraction
            ov_tokenizer = AutoTokenizer.from_pretrained(_OV_MODEL_PATH, local_files_only=True)
            ov_model = OVModelForFeatureExtraction.from_pretrained(_OV_MODEL_PATH, export=False, device="CPU")
            backend_type = "openvino_cpu"
            cpu_name = core.get_property("CPU", "FULL_DEVICE_NAME")
            print(f"[vendor.py] Hardware Acceleration: OpenVINO CPU ({cpu_name}) active.", flush=True)
            return True
            
        gpus = _enumerate_openvino_gpus(core)
        if not gpus:
            return False
            
        # Reorder candidates based on preferred_device if provided
        candidate_order = list(gpus)
        if preferred_device:
            pref = preferred_device.strip().lower()
            matched = []
            unmatched = []
            for g in gpus:
                if (pref in g["aliases"]) or (pref == g["id"].lower()) or (pref == g["name"].lower()) or (pref in g["id"].lower()):
                    matched.append(g)
                else:
                    unmatched.append(g)
            if matched:
                candidate_order = matched + unmatched
                
        from transformers import AutoTokenizer
        from optimum.intel.openvino import OVModelForFeatureExtraction
        
        # Try candidates in order (dGPU first, then iGPU fallback)
        for target_gpu in candidate_order:
            dev_id = target_gpu["id"]
            dev_name = target_gpu["name"]
            tier = "dGPU" if target_gpu["is_discrete"] else ("iGPU" if target_gpu["is_integrated"] else "GPU")
            try:
                ov_tokenizer = AutoTokenizer.from_pretrained(_OV_MODEL_PATH, local_files_only=True)
                ov_model = OVModelForFeatureExtraction.from_pretrained(_OV_MODEL_PATH, export=False, device=dev_id)
                backend_type = f"openvino_{dev_id.lower()}"
                print(f"[vendor.py] Hardware Acceleration: OpenVINO {dev_id} ({dev_name}) [{tier}] active.", flush=True)
                return True
            except Exception as e_dev:
                if os.environ.get("BITDB_DEBUG"):
                    print(f"[vendor.py] DEBUG: Failed to initialize OpenVINO on {dev_id}: {e_dev}", flush=True)
                continue
                
        return False
    except Exception as e:
        if os.environ.get("BITDB_DEBUG"):
            print(f"[vendor.py] DEBUG: OpenVINO initialization failed: {e}", flush=True)
        return False

def _try_init_mps() -> bool:
    global backend_type, st_model
    try:
        import torch
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            from sentence_transformers import SentenceTransformer
            st_model = SentenceTransformer(_MODEL_NAME_OR_PATH, device="mps", local_files_only=_HAS_LOCAL_MINILM)
            st_model.eval()
            for param in st_model.parameters():
                param.requires_grad = False
            backend_type = "mps"
            print(f"[vendor.py] Hardware Acceleration: Apple Silicon MPS active.", flush=True)
            return True
    except Exception:
        pass
    return False

def _init_cpu():
    global backend_type, st_model
    import torch
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(_MODEL_NAME_OR_PATH, device="cpu", local_files_only=_HAS_LOCAL_MINILM)
    st_model.eval()
    for param in st_model.parameters():
        param.requires_grad = False
    backend_type = "cpu"
    print(f"[vendor.py] Hardware Acceleration: Running on CPU (Weights Frozen, Eval Mode).", flush=True)

# Determine hardware accelerator: check override first, then priority chain
forced_device = os.environ.get("BITDB_DEVICE", "").strip().lower()

if forced_device in ("cuda", "nvidia"):
    if not _try_init_cuda():
        print(f"[vendor.py] WARNING: BITDB_DEVICE={forced_device} requested, but CUDA unavailable. Falling back...", flush=True)
        if not _try_init_openvino():
            _init_cpu()
elif forced_device in ("dgpu", "discrete"):
    # Try discrete CUDA GPU first, then OpenVINO discrete GPU (e.g. Intel Arc dGPU)
    if not _try_init_cuda(preferred_device="dgpu"):
        if not _try_init_openvino(preferred_device="dgpu"):
            _init_cpu()
elif forced_device in ("igpu", "integrated"):
    # Target integrated GPU
    if not _try_init_openvino(preferred_device="igpu"):
        _init_cpu()
elif forced_device.startswith("gpu") or forced_device.startswith("cuda:"):
    # Specific GPU target like 'gpu0', 'gpu1', 'gpu.0', 'gpu.1', 'cuda:0', 'cuda:1'
    if forced_device.startswith("cuda:"):
        if not _try_init_cuda(preferred_device=forced_device):
            _init_cpu()
    else:
        # e.g. gpu0, gpu1, gpu.0, gpu.1
        # Try OpenVINO first (e.g. GPU.0 / GPU.1)
        if not _try_init_openvino(preferred_device=forced_device):
            if not _try_init_cuda(preferred_device=forced_device):
                _init_cpu()
elif forced_device in ("openvino", "openvino_gpu"):
    if not _try_init_openvino():
        print(f"[vendor.py] WARNING: BITDB_DEVICE={forced_device} requested, but OpenVINO GPU unavailable. Falling back...", flush=True)
        if not _try_init_cuda():
            _init_cpu()
elif forced_device in ("openvino_cpu",):
    if not _try_init_openvino(preferred_device="CPU"):
        _init_cpu()
elif forced_device == "cpu":
    _init_cpu()
else:
    # Auto-detection priority:
    # 1. NVIDIA CUDA Discrete GPU (highest performance)
    # 2. Intel OpenVINO GPU (prioritizes dGPU over iGPU automatically)
    # 3. Apple Silicon MPS
    # 4. CPU Fallback
    if not _try_init_cuda():
        if not _try_init_openvino():
            if not _try_init_mps():
                _init_cpu()

# ─────────────────────────────────────────────────────────────────────
# Embedding functions
# ─────────────────────────────────────────────────────────────────────

def _encode_batch_np(sentences: list) -> np.ndarray:
    if not sentences:
        return np.zeros((0, 384), dtype=np.int8)
    
    if backend_type.startswith("openvino") and ov_model is not None:
        inputs = ov_tokenizer(sentences, padding=True, truncation=True, max_length=512, return_tensors="np")
        outputs = ov_model(**inputs)
        last_hidden = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        
        mask = np.expand_dims(attention_mask, -1).astype(np.float32)
        sum_embeddings = np.sum(last_hidden * mask, axis=1)
        sum_mask = np.clip(mask.sum(axis=1), 1e-9, None)
        mean_embeddings = sum_embeddings / sum_mask
        
        norms = np.linalg.norm(mean_embeddings, ord=2, axis=1, keepdims=True)
        normalized = mean_embeddings / np.clip(norms, 1e-12, None)
        return np.clip(normalized * 127.0, -128, 127).astype(np.int8)
    else:
        emb = st_model.encode(sentences, normalize_embeddings=True)
        return np.clip(emb * 127.0, -128, 127).astype(np.int8)

def embed_chunks(sentences: list) -> list:
    if not sentences:
        return []
    embeddings = _encode_batch_np(sentences)
    return embeddings.tolist()

# ─────────────────────────────────────────────────────────────────────
# Option 2: Tokenizer-Native Windowing & Cross-Page Buffering
# ─────────────────────────────────────────────────────────────────────

_carry_over_buffer = ""
_current_doc_pages = 0
_current_page_idx = 0
_fast_tokenizer = None

def reset_document_chunker(total_pages: int = 0):
    global _carry_over_buffer, _current_doc_pages, _current_page_idx
    _carry_over_buffer = ""
    _current_doc_pages = total_pages
    _current_page_idx = 0

def _get_fast_tokenizer():
    global _fast_tokenizer
    if _fast_tokenizer is not None:
        return _fast_tokenizer

    # Priority 1: Direct Rust Tokenizer from tokenizer.json (sub-millisecond speed)
    tok_json_candidates = [
        os.path.join(_OV_MODEL_PATH, "tokenizer.json"),
        os.path.join(_MODEL_PATH, "tokenizer.json"),
    ]
    for p in tok_json_candidates:
        if os.path.isfile(p):
            try:
                from tokenizers import Tokenizer
                t = Tokenizer.from_file(p)
                t.no_truncation()
                _fast_tokenizer = t
                return _fast_tokenizer
            except Exception:
                pass

    # Priority 2: In-memory tokenizer from OpenVINO or SentenceTransformer
    if ov_tokenizer is not None:
        _fast_tokenizer = ov_tokenizer
        return _fast_tokenizer
    if st_model is not None and hasattr(st_model, "tokenizer"):
        _fast_tokenizer = st_model.tokenizer
        return _fast_tokenizer

    # Priority 3: Fallback to transformers AutoTokenizer
    from transformers import AutoTokenizer
    _fast_tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME_OR_PATH, local_files_only=_HAS_LOCAL_MINILM)
    return _fast_tokenizer

def _chunk_text_to_offsets(text: str, window_tokens: int = 96, stride_tokens: int = 64) -> list:
    """
    Option 2: Tokenizer-Native Windowing (Rust compiled subword sliding window).
    Non-greedy, model-exact token partitions with cross-page carry-over.
    """
    global _carry_over_buffer, _current_page_idx, _current_doc_pages
    _current_page_idx += 1
    is_last_page = (_current_doc_pages > 0 and _current_page_idx >= _current_doc_pages)

    # Cross-page continuous buffering: prepend carry-over from previous page
    if _carry_over_buffer:
        full_text = _carry_over_buffer + " " + text
        _carry_over_buffer = ""
    else:
        full_text = text

    full_text = full_text.strip()
    if not full_text:
        return []

    tokenizer = _get_fast_tokenizer()

    # Fast path: Native Rust Tokenizer instance
    if hasattr(tokenizer, "encode") and hasattr(tokenizer, "no_truncation"):
        enc = tokenizer.encode(full_text)
        n_tokens = len(enc.ids)
        if n_tokens < 20:
            if not is_last_page:
                _carry_over_buffer = full_text
            elif len(full_text) >= 40:
                return [(full_text, 0, len(full_text.encode('utf-8')))]
            return []

        chunks = []
        i = 0
        while i < n_tokens:
            w_end = min(i + window_tokens, n_tokens)
            w_len = w_end - i

            # If remaining tail tokens at page end are too short, carry over to next page
            if w_len < 35 and not is_last_page and i > 0:
                v_offs = [(s, e) for s, e in enc.offsets[i:w_end] if not (s == 0 and e == 0)]
                if v_offs:
                    _carry_over_buffer = full_text[v_offs[0][0]:v_offs[-1][1]].strip()
                break

            v_offs = [(s, e) for s, e in enc.offsets[i:w_end] if not (s == 0 and e == 0)]
            if v_offs:
                chunk = full_text[v_offs[0][0]:v_offs[-1][1]].strip()
                if len(chunk) >= 50:
                    byte_len = len(chunk.encode('utf-8'))
                    chunks.append((chunk, 0, byte_len))
            if w_end >= n_tokens:
                break
            i += stride_tokens
        return chunks
    else:
        # Fallback for HuggingFace PreTrainedTokenizerFast
        out = tokenizer(
            full_text,
            max_length=window_tokens,
            stride=window_tokens - stride_tokens,
            truncation=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False
        )
        chunks = []
        for ids, offsets in zip(out.input_ids, out.offset_mapping):
            valid_offsets = [(s, e) for s, e in offsets if not (s == 0 and e == 0)]
            if valid_offsets:
                chunk = full_text[valid_offsets[0][0]:valid_offsets[-1][1]].strip()
                if len(chunk) >= 50:
                    chunks.append((chunk, 0, len(chunk.encode('utf-8'))))
        return chunks

def chunk_text_with_offsets(text: str) -> list:
    """
    Chunks raw text into Rust-tokenized subword windows with cross-page carry-over.
    """
    if not text or not text.strip():
        return []
    # Pluggable Academic Dataset Adapter (Removable / Toggleable)
    if os.environ.get("BITDB_DATASET_ADAPTER", "1") != "0":
        try:
            from dataset_adapter import AcademicDatasetAdapter
            return AcademicDatasetAdapter.chunk_text_with_offsets(text)
        except ImportError:
            pass
    return _chunk_text_to_offsets(text)

# ─────────────────────────────────────────────────────────────────────
# PDF extraction — Prototype-3 addition
# ─────────────────────────────────────────────────────────────────────

def pdf_to_text_pages(filepath: str) -> list:
    """
    Extracts text from a PDF file page by page and initializes
    cross-page document buffering state.
    """
    try:
        from pdf_extractor import pdf_to_text_pages as _extract
        pages = _extract(filepath)
        reset_document_chunker(len(pages))
        return pages
    except ImportError as e:
        print(f"[vendor.py] ERROR: pdf_extractor not available: {e}")
        return []
    except Exception as e:
        print(f"[vendor.py] ERROR in pdf_to_text_pages: {e}")
        return []
