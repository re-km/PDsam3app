import torch
from PIL import Image
import numpy as np
import os
from scipy.ndimage import binary_closing, binary_fill_holes, binary_dilation, label
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

class SAM3Handler:
    def __init__(self):
        """Initialize SAM3 model and processor."""
        print("Initializing SAM3 model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        try:
            self.model = build_sam3_image_model()
            self.model.to(self.device)
            self.processor = Sam3Processor(self.model)
            print("SAM3 model initialized successfully.")
        except Exception as e:
            print(f"Error initializing SAM3 model: {e}")
            raise e

    def fill_mask_holes(self, mask, closing_iterations=5, dilation_iterations=3, fill_holes=True,
                         vertical_closing=0):
        """
        マスクの穴を塗りつぶし、エッジを滑らかにする
        
        Args:
            mask: Boolean numpy array of the mask
            closing_iterations: クロージング処理の反復回数（大きいほど隙間を埋める）
            dilation_iterations: 膨張処理の反復回数（マスクを広げる）
            fill_holes: 内部の穴を完全に塗りつぶすかどうか
            vertical_closing: 垂直方向クロージングの強度（肩紐などの垂直な隙間を埋める）
            
        Returns:
            Processed boolean mask
        """
        # 垂直方向のクロージング処理（肩紐用）
        if vertical_closing > 0:
            # 垂直方向に長い構造要素を作成
            vertical_kernel = np.ones((vertical_closing * 2 + 1, 3), dtype=bool)
            mask = binary_closing(mask, structure=vertical_kernel, iterations=1)
        
        if closing_iterations > 0:
            # クロージング処理（隙間を埋める）
            mask = binary_closing(mask, iterations=closing_iterations)
        
        if dilation_iterations > 0:
            # 膨張処理（マスクを少し広げて手先などを含める）
            mask = binary_dilation(mask, iterations=dilation_iterations)
        
        if fill_holes:
            # 内部の穴を塗りつぶす
            mask = binary_fill_holes(mask)
        
        return mask

    def connect_nearby_components(self, mask, max_gap=80, line_thickness=25):
        """
        近接する連結成分間を太い線で結ぶ
        人体とバックパックの間の肩紐やチェストストラップの欠損を補う
        
        Args:
            mask: Boolean numpy array of the mask
            max_gap: 成分間の最大距離（ピクセル）。これ以上離れていると接続しない
            line_thickness: 接続線の太さ（ピクセル）
            
        Returns:
            Mask with nearby components connected by thick lines
        """
        from scipy.ndimage import distance_transform_edt
        from skimage.draw import line as draw_line, disk
        
        labeled_mask, num_features = label(mask)
        
        if num_features <= 1:
            return mask
        
        result_mask = mask.copy()
        
        # 各成分の輪郭点（境界点）を取得
        component_boundaries = {}
        for i in range(1, num_features + 1):
            component = labeled_mask == i
            # 境界点を抽出（成分内で、隣接するピクセルが成分外のもの）
            from scipy.ndimage import binary_erosion
            eroded = binary_erosion(component)
            boundary = component & ~eroded
            boundary_points = np.argwhere(boundary)
            if len(boundary_points) > 0:
                component_boundaries[i] = boundary_points
        
        # 各成分ペア間の最短距離を計算し、近いものを接続
        component_ids = list(component_boundaries.keys())
        for idx1, id1 in enumerate(component_ids):
            for id2 in component_ids[idx1+1:]:
                points1 = component_boundaries[id1]
                points2 = component_boundaries[id2]
                
                # サンプリングして計算量を削減（大きな成分の場合）
                sample_size = min(500, len(points1), len(points2))
                if len(points1) > sample_size:
                    indices1 = np.random.choice(len(points1), sample_size, replace=False)
                    points1_sampled = points1[indices1]
                else:
                    points1_sampled = points1
                    
                if len(points2) > sample_size:
                    indices2 = np.random.choice(len(points2), sample_size, replace=False)
                    points2_sampled = points2[indices2]
                else:
                    points2_sampled = points2
                
                # 最短距離ペアを見つける
                min_dist = float('inf')
                best_pair = None
                
                for p1 in points1_sampled:
                    dists = np.sqrt(np.sum((points2_sampled - p1) ** 2, axis=1))
                    min_idx = np.argmin(dists)
                    if dists[min_idx] < min_dist:
                        min_dist = dists[min_idx]
                        best_pair = (p1, points2_sampled[min_idx])
                
                # 距離が閾値以内なら接続
                if min_dist <= max_gap and best_pair is not None:
                    p1, p2 = best_pair
                    
                    # 太い線を描画
                    rr, cc = draw_line(p1[0], p1[1], p2[0], p2[1])
                    
                    # 線上の各点に円（太さ）を追加
                    for r, c in zip(rr, cc):
                        rr_disk, cc_disk = disk((r, c), line_thickness // 2, shape=mask.shape)
                        result_mask[rr_disk, cc_disk] = True
        
        return result_mask

    def apply_convex_hull(self, mask):
        """
        各検出オブジェクトに凸包を適用する
        検出された人体を凸多角形で囲むことで、素手部分も含まれるようになる
        
        Args:
            mask: Boolean numpy array of the mask
            
        Returns:
            Mask with convex hull applied to each connected component
        """
        # ラベリングで連結成分を分離
        labeled_mask, num_features = label(mask)
        result_mask = np.zeros_like(mask, dtype=bool)
        
        for i in range(1, num_features + 1):
            # 各連結成分の座標を取得
            component = labeled_mask == i
            points = np.argwhere(component)
            
            if len(points) < 3:
                # 3点未満は凸包を作成できないのでそのまま追加
                result_mask |= component
                continue
            
            try:
                # 凸包を計算
                hull = ConvexHull(points)
                hull_points = points[hull.vertices]
                
                # 凸包を塗りつぶす
                rr, cc = polygon(hull_points[:, 0], hull_points[:, 1], mask.shape)
                result_mask[rr, cc] = True
            except Exception as e:
                # 凸包計算に失敗した場合は元のマスクを使用
                print(f"Convex hull calculation failed for component {i}: {e}")
                result_mask |= component
        
        return result_mask

    def process_image(self, image_path, prompts, invert_mask=True, 
                      fill_holes=True, closing_iterations=5, dilation_iterations=3,
                      use_convex_hull=False, fill_bounding_box=False, vertical_closing=0):
        """
        Process an image with SAM3 using text prompts.
        
        Args:
            image_path (str): Path to the image file.
            prompts (list): List of text prompts (e.g., ["person", "car"]).
            invert_mask (bool): If True, invert mask so detected objects are BLACK (masked out)
                               and background is WHITE (kept). Default True for photogrammetry.
            fill_holes (bool): If True, apply morphological operations to fill holes in mask.
            closing_iterations (int): Number of closing iterations (fills gaps between mask regions).
            dilation_iterations (int): Number of dilation iterations (expands mask to include edges like hands).
            use_convex_hull (bool): If True, apply convex hull to each detected object to include hands.
            fill_bounding_box (bool): If True, fill gaps between nearby components (e.g., person and backpack).
            vertical_closing (int): Strength of vertical closing (for connecting straps vertically).
            
        Returns:
            dict: Dictionary containing original image, combined mask, and individual masks.
        """
        try:
            # ファイルハンドルを確実に解放するため、画像をコピーしてからファイルを閉じる
            with Image.open(image_path) as img_file:
                image = img_file.convert("RGB").copy()
            inference_state = self.processor.set_image(image)
            
            all_masks = []
            
            for prompt in prompts:
                if not prompt.strip():
                    continue
                    
                print(f"Processing prompt: {prompt}")
                output = self.processor.set_text_prompt(state=inference_state, prompt=prompt)
                print(f"Finished inference for prompt: {prompt}")
                
                # Debug inspection of the output object
                if output is None:
                    print("Output is None")
                    continue
                    
                if "masks" not in output:
                    print("'masks' key missing in output")
                    continue

                masks = output["masks"]
                if masks is None:
                    print("masks is None")
                    continue
                
                # SAM3 returns masks with shape [N, 1, H, W] where N is the number of detected objects
                # If N=0, no objects were detected for this prompt
                print(f"Original mask shape: {masks.shape}, dtype: {masks.dtype}")
                
                if masks.shape[0] == 0:
                    print(f"No objects detected for prompt '{prompt}', skipping.")
                    continue
                        
                masks_np = masks.cpu().numpy()
                print(f"Converted mask shape: {masks_np.shape}")

                # Ensure we handle [N, 1, H, W] by squeezing the channel dimension
                if masks_np.ndim == 4 and masks_np.shape[1] == 1:
                    masks_np = masks_np.squeeze(1)  # Now [N, H, W]
                    print(f"Nach squeeze shape: {masks_np.shape}")

                # Combine all instances for this prompt
                if masks_np.ndim == 3:
                    combined_prompt_mask = np.any(masks_np, axis=0)  # [H, W]
                elif masks_np.ndim == 2:
                    combined_prompt_mask = masks_np
                else:
                    print(f"Unexpected mask shape after processing: {masks_np.shape}")
                    continue
                    
                print(f"Combined mask shape for prompt '{prompt}': {combined_prompt_mask.shape}")
                all_masks.append(combined_prompt_mask)
            
            if not all_masks:
                print("No masks generated for any prompt. Generating white (all-keep) mask.")
                # 検出対象がない場合は、全面白（255）のマスクを生成
                # 白 = すべて保持、マスクアウトする対象なし
                white_mask = np.ones((image.height, image.width), dtype=np.uint8) * 255
                return {
                    "original": image,
                    "mask": Image.fromarray(white_mask),
                    "binary_mask": np.ones((image.height, image.width), dtype=bool),
                    "no_detection": True  # 検出なしフラグ
                }
            
            # Combine masks from all prompts
            final_mask = np.any(all_masks, axis=0)
            print(f"Final mask shape: {final_mask.shape}")
            
            # Ensure final mask is 2D
            if final_mask.ndim > 2:
                final_mask = final_mask.squeeze()
            
            # Apply convex hull if enabled (do this before hole filling for better results)
            if use_convex_hull:
                print("Applying convex hull to detected objects")
                final_mask = self.apply_convex_hull(final_mask)
                print("Convex hull complete")
            
            # Apply component connection if enabled (connects person and backpack with thick lines)
            if fill_bounding_box:
                print("Applying component connection to link nearby objects")
                final_mask = self.connect_nearby_components(final_mask)
                print("Component connection complete")
            
            # Apply hole filling if enabled
            if fill_holes:
                print(f"Applying hole filling (closing={closing_iterations}, dilation={dilation_iterations}, vertical={vertical_closing})")
                final_mask = self.fill_mask_holes(
                    final_mask, 
                    closing_iterations=closing_iterations,
                    dilation_iterations=dilation_iterations,
                    fill_holes=True,
                    vertical_closing=vertical_closing
                )
                print("Hole filling complete")
            
            # Invert mask for photogrammetry use:
            # - White (255) = areas to KEEP (background, landscape)
            # - Black (0) = areas to MASK OUT (people, cars, etc.)
            if invert_mask:
                final_mask = ~final_mask  # Invert boolean mask
                print("Mask inverted: detected objects are now BLACK, background is WHITE")

            return {
                "original": image,
                "mask": Image.fromarray((final_mask * 255).astype(np.uint8)),
                "binary_mask": final_mask
            }
            
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def save_mask(self, mask_image, output_path):
        """Save the mask image."""
        mask_image.save(output_path)
