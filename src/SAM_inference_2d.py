import os
import nibabel as nib
import torch
from segment_anything import sam_model_registry
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F
from monai.losses import DiceLoss

PATH_FINETUNED_SAM = "models/stacked/samft_stacked7.pth"
PATH_INFERENCE_DATA = "data/inference"
PATIENT_RECORD_FOLDER_PREFIX = 'BraTS20_Training_'
MAIN_DEVICE = None
MAIN_SAM = None
MAIN_LOSS_FUNCTION = None


def normalize(img):
    """
    Normalize a NumPy array image to [0,255] and convert to uint8.
    """
    img = (img - np.min(img)) / (np.max(img) - np.min(img)) * 255.0
    return img.astype(np.uint8)


def extract_data(path_patient_record_folder):
    image_types = ['flair.nii', 'seg.nii', 't1.nii', 't1ce.nii', 't2.nii']
    images_3d = dict()
    for nii_file in os.listdir(path_patient_record_folder):
        images_3d[nii_file.split('_')[-1]] = nib.load(os.path.join(path_patient_record_folder, nii_file)).get_fdata()

    flair = normalize(images_3d[image_types[0]])
    t1ce = normalize(images_3d[image_types[3]])
    t2 = normalize(images_3d[image_types[4]])
    mask = images_3d[image_types[1]]

    result_images = []
    result_masks = []
    for i in range(flair.shape[2]):
        # Stack modalities to form a 3-channel image.
        stacked_img_of_one_slice = np.stack([flair[:, :, i], t1ce[:, :, i], t2[:, :, i]], axis=-1)
        result_images.append(stacked_img_of_one_slice)

        mask_slice = (mask[:, :, i] > 0).astype(np.uint8) * 255
        result_masks.append(mask_slice)

    return result_images, result_masks


def get_testing_data():
    result_images = []
    result_masks = []

    for entry in os.listdir(PATH_INFERENCE_DATA):
        if entry.startswith(PATIENT_RECORD_FOLDER_PREFIX):
            current_patient_images, current_patient_masks = extract_data(os.path.join(PATH_INFERENCE_DATA, entry))
            result_images.extend(current_patient_images)
            result_masks.extend(current_patient_masks)

    assert len(result_images) == len(result_masks), "Mismatch in image/mask count in brain tumor dataset!"
    return result_images, result_masks


def get_bounding_box(ground_truth_map):
    H, W = ground_truth_map.shape
    y_indices, x_indices = np.where(ground_truth_map > 0)

    if x_indices.size == 0 or y_indices.size == 0:
        # Handle the empty mask case (here we return a default bbox covering the entire image)
        return [0, 0, W, H]

    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    # add perturbation to bounding box coordinates
    x_min = max(0, x_min - np.random.randint(0, 20))
    x_max = min(W, x_max + np.random.randint(0, 20))
    y_min = max(0, y_min - np.random.randint(0, 20))
    y_max = min(H, y_max + np.random.randint(0, 20))

    bbox = [x_min, y_min, x_max, y_max]
    return bbox


def preprocess_input_image(test_images, test_masks, idx):
    image_np = test_images[idx]
    mask_np = test_masks[idx]

    # Normalize image to [0,1] float.
    image_np = image_np.astype(np.float32) / 255.0

    # Process mask (H,W): thresholding to create a binary mask.
    mask_bin = (mask_np > 127).astype(np.uint8)

    # Get bounding box from the mask.
    bbox = get_bounding_box(mask_bin)

    # Convert arrays to torch tensors.
    image_t = torch.from_numpy(image_np).permute(2, 0, 1)  # (3, H, W)
    mask_t = torch.from_numpy(mask_bin)  # (H, W)
    bbox_t = torch.tensor(bbox, dtype=torch.float32)  # (4,)

    return image_t, mask_t, bbox_t


def inference(img, gt_mask, bbox):
    # Run the forward pass through the model without tracking gradients.
    with torch.no_grad():
        image_tensor = img.unsqueeze(0).to(MAIN_DEVICE)  # (1, 3, H, W)
        gt_mask_tensor = gt_mask.unsqueeze(0).to(MAIN_DEVICE)  # (B, H, W) = (1, H, W)
        bbox_tensor = bbox.unsqueeze(0).to(MAIN_DEVICE)  # (1, 4)

        # =========== scale image to target size for SAM =============================================
        # Get original dimensions (H, W)
        original_h, original_w = image_tensor.shape[2], image_tensor.shape[3]
        target_size = (1024, 1024)

        # Resize images to the target size
        image_tensor = F.interpolate(image_tensor, size=target_size, mode='bilinear', align_corners=False)

        # Compute scale factors based on the original and target sizes
        scale_x = target_size[1] / original_w  # width scaling
        scale_y = target_size[0] / original_h  # height scaling

        # Adjust bounding boxes ([x1, y1, x2, y2]) accordingly
        bbox_tensor[:, 0] *= scale_x
        bbox_tensor[:, 2] *= scale_x
        bbox_tensor[:, 1] *= scale_y
        bbox_tensor[:, 3] *= scale_y
        # =============================================================================================

        # Encode the test image
        image_embedding = MAIN_SAM.image_encoder(image_tensor)

        # Encode the prompt (bounding box)
        sparse_embeddings, dense_embeddings = MAIN_SAM.prompt_encoder(
            points=None,
            boxes=bbox_tensor,
            masks=None
        )

        # Decode the mask from the embeddings
        low_res_mask, iou_pred = MAIN_SAM.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=MAIN_SAM.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False
        )

        # Upsample the predicted mask to the original image size
        pred_mask_tensor = MAIN_SAM.postprocess_masks(
            low_res_mask,
            input_size=target_size,
            original_size=target_size
        )  # shape: (1, 1, H, W)

        # Optionally compute loss for evaluation
        gt_mask_tensor = gt_mask_tensor.unsqueeze(1).float()  # (B,1,H,W) = (1,1,H,W)
        gt_mask_tensor = F.interpolate(gt_mask_tensor, size=target_size, mode='nearest')

        loss = MAIN_LOSS_FUNCTION(pred_mask_tensor, gt_mask_tensor)
        print(f'Loss per image: {loss.item()}')

        return pred_mask_tensor.squeeze(0).squeeze(0).cpu().numpy()  # (H,W)

 
def plot_and_compare(image, mask_t, mask_pred):
     # If image is a torch tensor with shape (3, H, W), convert to (H, W, 3)
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()
 
    plt.figure(figsize=(12, 6))
 
    plt.subplot(1, 3, 1)
    plt.title("Test Image")
    plt.imshow(image)
    plt.axis("off")
 
    plt.subplot(1, 3, 2)
    plt.title("Ground-truth Mask")
    plt.imshow(mask_t, cmap='gray')
    plt.axis("off")
 
    plt.subplot(1, 3, 3)
    plt.title("Predicted Mask")
    plt.imshow(mask_pred)
    plt.axis("off")
 
    plt.show()
 
 
def detect_tumor_2d(device, sam, dice_loss_fn):
    global MAIN_DEVICE, MAIN_SAM, MAIN_LOSS_FUNCTION
    MAIN_DEVICE = device
    MAIN_SAM = sam
    MAIN_LOSS_FUNCTION = dice_loss_fn
 
    test_images, test_masks = get_testing_data()
    slice_num = 80
    test_image, test_gt_mask, test_bbox = preprocess_input_image(test_images, test_masks, slice_num)
    predicted_mask = inference(test_image, test_gt_mask, test_bbox)
    plot_and_compare(test_image, test_gt_mask, predicted_mask)