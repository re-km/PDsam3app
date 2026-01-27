import streamlit as st
import os
import subprocess
from PIL import Image
import time
import json
from sam3_processor import SAM3Handler

# Page config
st.set_page_config(
    page_title="SAM3 Mask Generator",
    page_icon="🎭",
    layout="wide"
)

# Cache file for session persistence
CACHE_FILE = os.path.join(os.getcwd(), ".mask_cache.json")

def save_cache(input_dir, output_dir, processed_files):
    """処理結果のパスをキャッシュに保存"""
    cache_data = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "processed_files": processed_files  # List of {"filename": ..., "mask_path": ...}
    }
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Cache save error: {e}")

def load_cache():
    """キャッシュから処理結果を復元"""
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Cache load error: {e}")
        return None

def load_images_from_cache(cache_data):
    """キャッシュからPIL画像オブジェクトを復元"""
    images = []
    if not cache_data:
        return images
    
    input_dir = cache_data["input_dir"]
    output_dir = cache_data["output_dir"]
    
    for item in cache_data.get("processed_files", []):
        try:
            original_path = os.path.join(input_dir, item["filename"])
            mask_path = os.path.join(output_dir, item["mask_filename"])
            
            if os.path.exists(original_path) and os.path.exists(mask_path):
                # ファイルハンドルを即座に解放するため .copy() を使用
                with Image.open(original_path) as orig_img:
                    original_copy = orig_img.copy()
                with Image.open(mask_path) as mask_img:
                    mask_copy = mask_img.copy()
                images.append({
                    "filename": item["filename"],
                    "mask_filename": item["mask_filename"],
                    "original": original_copy,
                    "mask": mask_copy,
                    "mask_path": mask_path
                })
        except Exception as e:
            print(f"Error loading {item['filename']}: {e}")
    
    return images

# Initialize session state
if 'processed_images' not in st.session_state:
    st.session_state.processed_images = []
if 'edit_mode' not in st.session_state:
    st.session_state.edit_mode = False
if 'selected_image_idx' not in st.session_state:
    st.session_state.selected_image_idx = None

@st.cache_resource
def get_sam3_handler():
    """Initialize and cache the SAM3 handler."""
    return SAM3Handler()

def main():
    st.title("🎭 SAM3 Photogrammetry Mask Generator")
    
    # Sidebar
    st.sidebar.header("Settings")
    
    # Input/Output directories
    input_dir = st.sidebar.text_input("Input Directory", value=os.getcwd())
    output_dir = st.sidebar.text_input("Output Directory", value=os.path.join(os.getcwd(), "masks"))
    
    # Prompts
    st.sidebar.subheader("Detection Targets")
    prompts = []
    
    # People detection
    st.sidebar.markdown("**人物検出**")
    if st.sidebar.checkbox("Person", value=False):
        prompts.append("person")
    if st.sidebar.checkbox("Human (マネキン回避)", value=True):
        prompts.append("human")
    if st.sidebar.checkbox("Hand (素手検出)", value=True, help="服から露出した手を直接検出します"):
        prompts.append("hand")
    if st.sidebar.checkbox("Arm (腕検出)", value=False, help="腕全体を検出します"):
        prompts.append("arm")
    if st.sidebar.checkbox("Hair (髪の毛)", value=True, help="髪の毛を検出します"):
        prompts.append("hair")
    if st.sidebar.checkbox("Foot (足/靴)", value=True, help="足先・靴を検出します"):
        prompts.append("foot")
    if st.sidebar.checkbox("Leg (脚)", value=False, help="脚全体を検出します"):
        prompts.append("leg")
    if st.sidebar.checkbox("Face (顔)", value=True, help="顔を検出します"):
        prompts.append("face")
    if st.sidebar.checkbox("Head (頭)", value=True, help="頭部全体を検出します"):
        prompts.append("head")
    
    # Accessories (to include belongings in person mask)
    st.sidebar.markdown("**持ち物・アクセサリー**")
    if st.sidebar.checkbox("Backpack (リュック)", value=True):
        prompts.append("backpack")
    if st.sidebar.checkbox("Shoulder Strap (肩紐)", value=True, help="バックパックの肩紐を検出します"):
        prompts.append("shoulder strap")
    if st.sidebar.checkbox("Chest Strap (チェストストラップ)", value=True, help="胸部のバンドを検出します"):
        prompts.append("chest strap")
    if st.sidebar.checkbox("Bag (バッグ)", value=True):
        prompts.append("bag")
    if st.sidebar.checkbox("Camera (カメラ)", value=False):
        prompts.append("camera")
    if st.sidebar.checkbox("Umbrella (傘)", value=False):
        prompts.append("umbrella")
    if st.sidebar.checkbox("Suitcase (スーツケース)", value=True):
        prompts.append("suitcase")
    if st.sidebar.checkbox("Smartphone (スマートフォン)", value=True):
        prompts.append("smartphone")
    
    # Vehicles
    st.sidebar.markdown("**車両**")
    if st.sidebar.checkbox("Car", value=True):
        prompts.append("car")
    if st.sidebar.checkbox("Vehicle", value=False):
        prompts.append("vehicle")
    if st.sidebar.checkbox("Bicycle (自転車)", value=False):
        prompts.append("bicycle")
    if st.sidebar.checkbox("Motorcycle (バイク)", value=False):
        prompts.append("motorcycle")
        
    custom_prompt = st.sidebar.text_input("Custom Prompt (comma separated)")
    if custom_prompt:
        prompts.extend([p.strip() for p in custom_prompt.split(",")])
    
    # Mask post-processing settings
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 マスク後処理")
    st.sidebar.caption("手や隙間が除外される問題を改善します")
    
    fill_holes = st.sidebar.checkbox("穴埋め処理を有効化", value=True)
    use_convex_hull = st.sidebar.checkbox(
        "凸包処理を有効化", 
        value=False,
        help="検出された人体を凸多角形で囲みます。腕を伸ばしていても手先まで含まれます。"
    )
    fill_bounding_box = st.sidebar.checkbox(
        "成分接続（実験的）",
        value=False,
        help="⚠️ 実験的機能：近接する検出成分間を線で接続します。不自然な線が生成される場合があります。"
    )
    
    if fill_holes:
        closing_iterations = st.sidebar.slider(
            "クロージング強度", 
            min_value=0, max_value=20, value=8,
            help="マスク間の隙間を埋める強度。大きいほど隙間を埋めます。"
        )
        dilation_iterations = st.sidebar.slider(
            "膨張強度", 
            min_value=0, max_value=10, value=3,
            help="マスクを外側に広げる強度。手先などを含めるのに有効です。"
        )
        vertical_closing = st.sidebar.slider(
            "垂直クロージング（肩紐用）",
            min_value=0, max_value=50, value=20,
            help="垂直方向の隙間を優先的に埋めます。肩紐やストラップの欠損補完に効果的です。"
        )
    else:
        closing_iterations = 0
        dilation_iterations = 0
        vertical_closing = 0
        
    # Process button
    process_btn = st.sidebar.button("Start Processing", type="primary")
    
    # Main content
    if process_btn:
        if not os.path.exists(input_dir):
            st.error(f"Input directory not found: {input_dir}")
            return
            
        if not prompts:
            st.error("Please select at least one detection target.")
            return
            
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get images
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        if not image_files:
            st.warning("No images found in the input directory.")
            return
            
        # Initialize model
        with st.spinner("Initializing SAM3 model... (This may take a while first time)"):
            try:
                handler = get_sam3_handler()
            except Exception as e:
                st.error(f"Failed to initialize SAM3: {e}")
                st.info("Make sure you have accepted the license on Hugging Face and logged in with `huggingface-cli login`.")
                return

        # Process images
        progress_bar = st.progress(0)
        status_text = st.empty()
        preview_container = st.container()
        
        st.session_state.processed_images = []
        
        for i, filename in enumerate(image_files):
            status_text.text(f"Processing {i+1}/{len(image_files)}: {filename}")
            
            image_path = os.path.join(input_dir, filename)
            
            # Process
            result = handler.process_image(
                image_path, prompts,
                fill_holes=fill_holes,
                closing_iterations=closing_iterations,
                dilation_iterations=dilation_iterations,
                use_convex_hull=use_convex_hull,
                fill_bounding_box=fill_bounding_box,
                vertical_closing=vertical_closing
            )
            
            if result:
                # Save mask
                mask_filename = os.path.splitext(filename)[0] + "_mask.png"
                mask_path = os.path.join(output_dir, mask_filename)
                handler.save_mask(result["mask"], mask_path)
                
                # Update session state for preview
                st.session_state.processed_images.append({
                    "filename": filename,
                    "mask_filename": mask_filename,
                    "original": result["original"],
                    "mask": result["mask"],
                    "mask_path": mask_path
                })
                
                # Show latest result immediately
                with preview_container:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(result["original"], caption=f"Original: {filename}")
                    with col2:
                        st.image(result["mask"], caption="Generated Mask")
            
            progress_bar.progress((i + 1) / len(image_files))
            
        status_text.text("Processing complete!")
        st.success(f"Successfully processed {len(image_files)} images. Masks saved to {output_dir}")
        
        # Save cache for session recovery
        cache_files = [{"filename": img["filename"], "mask_filename": img["mask_filename"]} 
                       for img in st.session_state.processed_images]
        save_cache(input_dir, output_dir, cache_files)

    # Restore from cache button (when session data is lost)
    if not st.session_state.processed_images and not process_btn:
        cache_data = load_cache()
        if cache_data:
            st.info(f"前回の処理結果が見つかりました（{len(cache_data.get('processed_files', []))} 件）")
            col_restore1, col_restore2 = st.columns([1, 3])
            with col_restore1:
                if st.button("🔄 前回の結果を復元", type="primary"):
                    st.session_state.processed_images = load_images_from_cache(cache_data)
                    st.rerun()
            with col_restore2:
                st.caption(f"入力: {cache_data.get('input_dir', 'N/A')}")
                st.caption(f"出力: {cache_data.get('output_dir', 'N/A')}")

    # Show gallery of processed images if available
    if st.session_state.processed_images and not process_btn:
        st.subheader("Last Run Results")
        
        # Gallery display settings
        col_settings1, col_settings2, col_settings3 = st.columns(3)
        with col_settings1:
            items_per_page = st.selectbox(
                "1ページの表示数", 
                options=[5, 10, 20, 50, 100],
                index=1,  # default: 10
                key="items_per_page"
            )
        with col_settings2:
            thumbnail_size = st.selectbox(
                "サムネイルサイズ",
                options=["小 (150px)", "中 (300px)", "大 (500px)", "フル"],
                index=1,  # default: 中
                key="thumbnail_size"
            )
        with col_settings3:
            grid_columns = st.selectbox(
                "列数",
                options=[1, 2, 3, 4],
                index=0,  # default: 1 (元画像とマスクを横並び)
                key="grid_columns"
            )
        
        # Parse thumbnail width
        thumb_width_map = {"小 (150px)": 150, "中 (300px)": 300, "大 (500px)": 500, "フル": None}
        thumb_width = thumb_width_map.get(thumbnail_size)
        
        total_items = len(st.session_state.processed_images)
        total_pages = (total_items - 1) // items_per_page + 1
        
        st.caption(f"全 {total_items} 件")
        
        if total_pages > 1:
            page = st.slider("ページ", 1, total_pages, 1)
        else:
            page = 1
            
        start_idx = (page - 1) * items_per_page
        end_idx = min(start_idx + items_per_page, total_items)
        
        # Display images
        if grid_columns == 1:
            # Original layout: 2 columns (original + mask side by side) + edit button
            for idx, item in enumerate(st.session_state.processed_images[start_idx:end_idx]):
                actual_idx = start_idx + idx
                col1, col2, col3 = st.columns([2, 2, 0.5])
                with col1:
                    st.image(item["original"], caption=f"Original: {item['filename']}", width=thumb_width)
                with col2:
                    st.image(item["mask"], caption="Mask", width=thumb_width)
                with col3:
                    st.write("")  # Spacer
                    mask_path = item.get("mask_path", "")
                    if mask_path and os.path.exists(mask_path):
                        # Open in external editor button
                        if st.button("✏️ 編集", key=f"edit_{actual_idx}", help="ペイントで開く"):
                            subprocess.Popen(['mspaint', mask_path])
                        # Reload button
                        if st.button("🔄", key=f"reload_{actual_idx}", help="編集済みマスクを再読み込み"):
                            # ファイルハンドルを即座に解放するため with + .copy() を使用
                            with Image.open(mask_path) as mask_img:
                                st.session_state.processed_images[actual_idx]["mask"] = mask_img.copy()
                            st.rerun()
                st.divider()
        else:
            # Grid layout
            items = st.session_state.processed_images[start_idx:end_idx]
            for row_start in range(0, len(items), grid_columns):
                cols = st.columns(grid_columns)
                for col_idx, col in enumerate(cols):
                    item_idx = row_start + col_idx
                    actual_idx = start_idx + item_idx
                    if item_idx < len(items):
                        item = items[item_idx]
                        with col:
                            st.image(item["original"], caption=item['filename'], width=thumb_width)
                            st.image(item["mask"], caption="Mask", width=thumb_width)
                            # Edit buttons for grid layout
                            mask_path = item.get("mask_path", "")
                            if mask_path and os.path.exists(mask_path):
                                btn_col1, btn_col2 = st.columns(2)
                                with btn_col1:
                                    if st.button("✏️ 編集", key=f"grid_edit_{actual_idx}", help="ペイントで開く"):
                                        subprocess.Popen(['mspaint', mask_path])
                                with btn_col2:
                                    if st.button("🔄 再読込", key=f"grid_reload_{actual_idx}", help="編集済みマスクを再読み込み"):
                                        # ファイルハンドルを即座に解放するため with + .copy() を使用
                                        with Image.open(mask_path) as mask_img:
                                            st.session_state.processed_images[actual_idx]["mask"] = mask_img.copy()
                                        st.rerun()
                            st.divider()

if __name__ == "__main__":
    main()
