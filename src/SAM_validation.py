import os
import nibabel as nib
import torch
from segment_anything import sam_model_registry
import numpy as np
import torch.nn.functional as F
from monai.losses import DiceLoss
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import wandb



MODEL = "samft_stacked7.pth"
PATH_FINETUNED_SAM = f"models/stacked/{MODEL}"
PATH_INFERENCE_DATA = "data/inference"
PATIENT_RECORD_FOLDER_PREFIX = 'BraTS20_Training_'
BATCH_SIZE = 5


# ---------------- Evaluation Dataset ----------------
class EvalDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks
        assert len(self.images) == len(self.masks), "Mismatch in image/mask count!"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_np = self.images[idx]
        mask_np = self.masks[idx]
        # Normalize image to [0, 1]
        image_np = image_np.astype(np.float32) / 255.0
        # Binarize mask
        mask_bin = (mask_np > 127).astype(np.uint8)

        bbox = get_bounding_box(mask_bin)

        image_t = torch.from_numpy(image_np).permute(2, 0, 1)  # (3, H, W)
        mask_t = torch.from_numpy(mask_bin)  # (H, W)
        bbox_t = torch.tensor(bbox, dtype=torch.float32)  # (4,)
        return image_t, mask_t, bbox_t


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


def get_testing_data(path_patient_record):
    current_patient_images, current_patient_masks = extract_data(path_patient_record)
    assert len(current_patient_images) == len(
        current_patient_masks), "Mismatch in image/mask count in brain tumor dataset!"
    return current_patient_images, current_patient_masks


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


def inference_batch(batch_data, target_size=(1024, 1024)):
    images_t, masks_t, bboxes_t = batch_data
    images_t = images_t.to(device)  # shape (B, 3, H, W)
    masks_t = masks_t.to(device)
    bboxes_t = bboxes_t.to(device)

    # =========== scale image to target size for SAM =============================================
    # Get original dimensions (H, W)
    original_h, original_w = images_t.shape[2], images_t.shape[3]

    # Resize images to the target size
    images_t = F.interpolate(images_t, size=target_size, mode='bilinear', align_corners=False)

    # Compute scale factors based on the original and target sizes
    scale_x = target_size[1] / original_w  # width scaling
    scale_y = target_size[0] / original_h  # height scaling

    # Adjust bounding boxes ([x1, y1, x2, y2]) accordingly
    bboxes_t[:, 0] *= scale_x
    bboxes_t[:, 2] *= scale_x
    bboxes_t[:, 1] *= scale_y
    bboxes_t[:, 3] *= scale_y
    # =============================================================================================

    batch_size = images_t.shape[0]
    masks_pred_list = []
    iou_pred_list = []

    for i in range(batch_size):
        image = images_t[i].unsqueeze(0)  # (1,3,H,W)
        bbox = bboxes_t[i].unsqueeze(0)  # (1,4)

        # Encode image
        image_embedding = sam.image_encoder(image)

        # Encode prompt
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=None,
            boxes=bbox,
            masks=None
        )

        # Decode mask
        low_res_mask, iou_pred = sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False
        )

        # Upsample prediction to input size
        up_mask = sam.postprocess_masks(
            low_res_mask,
            input_size=target_size,
            original_size=target_size
        )[:, 0, :, :]  # shape (1,H,W)

        masks_pred_list.append(up_mask)
        iou_pred_list.append(iou_pred)

    # Stack predicted masks
    masks_pred = torch.cat(masks_pred_list, dim=0).unsqueeze(1)  # (B,1,H,W)

    # Resize ground truth masks to 1024x1024 so shapes match.
    masks_t = masks_t.unsqueeze(1).float()  # (B,1,H,W)
    masks_t = F.interpolate(masks_t, size=target_size, mode='nearest')

    loss = dice_loss_fn(masks_pred, masks_t)
    return masks_pred, loss.item()


def detect_tumor(images, gt_masks, patient_record_name):
    dataset = EvalDataset(images, gt_masks)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_pred_masks = []
    total_loss = 0.0
    num_steps = 0

    with torch.no_grad():
        loop = tqdm(dataloader, desc=f"{patient_record_name}")
        for batch_idx, batch_data in enumerate(loop):
            pred_mask_tensor, loss_per_batch = inference_batch(batch_data)
            total_loss += loss_per_batch
            num_steps += 1
            loop.set_postfix(loss=loss_per_batch)
            run.log({"batch_loss": loss_per_batch, "num_steps": num_steps})

            # Remove singleton channel and convert to numpy array per slice
            pred_masks = pred_mask_tensor.squeeze(1).cpu().numpy()
            all_pred_masks.extend(list(pred_masks))

    avg_loss = total_loss / num_steps
    print(f'Average loss: {avg_loss}')
    run.log({"avg_loss_per_patient_record": avg_loss})
    return avg_loss


def main():
    model_total_loss = 0.0
    num_patients = 0
    for entry in os.listdir(PATH_INFERENCE_DATA):
        if entry.startswith(PATIENT_RECORD_FOLDER_PREFIX):
            test_images, test_masks = get_testing_data(os.path.join(PATH_INFERENCE_DATA, entry))
            avg_loss_per_patient = detect_tumor(test_images, test_masks, entry)
            model_total_loss += avg_loss_per_patient
            num_patients += 1

    model_avg_loss = model_total_loss / num_patients
    print(f'Model {PATH_FINETUNED_SAM} - Validation loss: {model_avg_loss}')


if __name__ == '__main__':
    # --------------- Set up SAM model (fine-tuned) ---------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'Running on device: {device}')
    sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b_01ec64.pth")
    sam.to(device)
    sam.load_state_dict(torch.load(PATH_FINETUNED_SAM, map_location=device)['model_state_dict'])
    dice_loss_fn = DiceLoss(sigmoid=True)
    sam.eval()

    run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="vynguyenaitran-simon-fraser-university",
        # Set the wandb project where this run will be logged.
        project="project340",
        id=MODEL,
        # Track hyperparameters and run metadata.
        config={
            "dataset": "inference 301-330",
            "model": MODEL,
        },
    )

    main()

    run.finish()
