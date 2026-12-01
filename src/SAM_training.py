import os
import time
import nibabel as nib
import numpy as np
import torch.nn.functional as F
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from segment_anything import sam_model_registry
from monai.losses import DiceLoss
import wandb
import sys

PATH_TRAIN_DATA = 'data/train'
PATIENT_RECORD_FOLDER_PREFIX = 'BraTS20_Training_'
PATH_FINETUNED_SAM = "models/stacked/"

if sys.argv[1] == '--epochs':
    NUM_EPOCHS = int(sys.argv[2])
else:
    NUM_EPOCHS = 10

print(NUM_EPOCHS)

class BrainTumorDataset(Dataset):
    def __init__(self, images, masks):
        self.image_list = images
        self.mask_list = masks
        assert len(self.image_list) == len(self.mask_list), "Mismatch in image/mask count in brain tumor dataset!"

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_np = self.image_list[idx]
        mask_np = self.mask_list[idx]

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


def normalize(img):
    """
    Normalize a NumPy array image to [0,255] and convert to uint8.
    """
    img = (img - np.min(img)) / (np.max(img) - np.min(img)) * 255.0
    return img.astype(np.uint8)


def extract_data(path_patient_record_folder):
    result_images = []
    result_masks = []

    print(f'loading data for: {path_patient_record_folder}')
    image_types = ['flair.nii', 'seg.nii', 't1.nii', 't1ce.nii', 't2.nii']
    images_3d = dict()
    for nii_file in os.listdir(path_patient_record_folder):
        images_3d[nii_file.split('_')[-1]] = nib.load(os.path.join(path_patient_record_folder, nii_file)).get_fdata()

    try:
        flair = normalize(images_3d[image_types[0]])
        t1ce = normalize(images_3d[image_types[3]])
        t2 = normalize(images_3d[image_types[4]])
        mask = images_3d[image_types[1]]
    except Exception as e:
        print(e)
        return result_images, result_masks

    for i in range(flair.shape[2]):
        # Stack modalities to form a 3-channel image.
        stacked_img_of_one_slice = np.stack([flair[:, :, i], t1ce[:, :, i], t2[:, :, i]], axis=-1)
        result_images.append(stacked_img_of_one_slice)

        mask_slice = (mask[:, :, i] > 0).astype(np.uint8) * 255
        result_masks.append(mask_slice)

    return result_images, result_masks


def get_training_data():
    result_images = []
    result_masks = []

    for entry in os.listdir(PATH_TRAIN_DATA):
        if entry.startswith(PATIENT_RECORD_FOLDER_PREFIX):
            current_patient_images, current_patient_masks = extract_data(os.path.join(PATH_TRAIN_DATA, entry))
            result_images.extend(current_patient_images)
            result_masks.extend(current_patient_masks)

    return result_images, result_masks


def train():
    # Freeze the image encoder parameters.
    for param in sam.image_encoder.parameters():
        param.requires_grad = False

    epochs = NUM_EPOCHS
    for epoch in range(epochs):
        epoch_loss = 0.0
        num_steps = 0

        loop = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch_idx, batch_data in enumerate(loop):
            images_t, masks_t, bboxes_t = batch_data
            images_t = images_t.to(device)  # shape (B, 3, H, W)
            masks_t = masks_t.to(device)
            bboxes_t = bboxes_t.to(device)

            # =========== scale image to target size for SAM =============================================
            # Get original dimensions (H, W)
            original_h, original_w = images_t.shape[2], images_t.shape[3]
            target_size = (1024, 1024)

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
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            num_steps += 1
            loop.set_postfix(loss=loss.item())
            run.log({"batch_loss": loss.item(), "num_steps": num_steps, "total_epoch_loss": epoch_loss})

        avg_loss = epoch_loss / max(num_steps, 1)
        print(f"Epoch {epoch + 1}/{epochs} - Avg Dice Loss: {avg_loss:.4f}")
        run.log({"epoch": epoch+1, "avg_epoch_loss": avg_loss})

        # save model checkpoint after every epoch:
        checkpoint_name = f'samft_stacked{epoch+1}.pth'
        checkpoint_path = os.path.join(PATH_FINETUNED_SAM, checkpoint_name)
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': sam.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, checkpoint_path)
        print(f"Model checkpoint saved to: {checkpoint_path}")


if __name__ == '__main__':
    start_time = time.time()

    # -------- Prepare Data -------------------------------------------
    print('Preparing training data...')
    train_images, train_masks = get_training_data()
    dataset = BrainTumorDataset(train_images, train_masks)
    dataloader = DataLoader(dataset, batch_size=5, shuffle=True)
    print('All data loaded into the dataset!')

    # ------- Set Up SAM Base Model -----------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'Running on device: {device}')
    sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b_01ec64.pth")
    sam.to(device)
    optimizer = optim.Adam(sam.parameters(), lr=1e-5)
    dice_loss_fn = DiceLoss(sigmoid=True)
    sam.train()  # Set SAM to training mode
    print('SAM base model is set up.')

    # ---------- Start Training ---------------------------------------
    run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="vynguyenaitran-simon-fraser-university",
        # Set the wandb project where this run will be logged.
        project="project340-training",
        id="training_phase",
        # Track hyperparameters and run metadata.
        config={
            "dataset": "data/train BraTS:001-300",
        },
    )

    print('Training started...')
    train()

    run.finish()

    total_time = time.time() - start_time
    print(f'Total training time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)')
