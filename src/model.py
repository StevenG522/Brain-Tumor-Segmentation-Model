import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory, url_for
import SAM_inference_2d
import SAM_inference_3d
import os
import torch
from segment_anything import sam_model_registry
from monai.losses import DiceLoss
import uuid
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt
import torch.nn.functional as F
import trimesh

UPLOAD_FOLDER = 'uploads'
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
MODEL = "samft_stacked7.pth"
PATH_FINETUNED_SAM = f"models/stacked/{MODEL}"
PATH_INFERENCE_DATA = "uploads"
PATIENT_RECORD_FOLDER_PREFIX = 'BraTS20_Training_'


def get_testing_data(folder):
    result_images = []
    result_masks = []

    for entry in os.listdir(PATH_INFERENCE_DATA):
        if entry.startswith(folder):
            current_patient_images, current_patient_masks = SAM_inference_2d.extract_data(os.path.join(PATH_INFERENCE_DATA, entry))
            result_images.extend(current_patient_images)
            result_masks.extend(current_patient_masks)

    assert len(result_images) == len(result_masks), "Mismatch in image/mask count in brain tumor dataset!"
    return result_images, result_masks


def inference(img, gt_mask, bbox):
    # Run the forward pass through the model without tracking gradients.
    with torch.no_grad():
        image_tensor = img.unsqueeze(0).to(device)  # (1, 3, H, W)
        gt_mask_tensor = gt_mask.unsqueeze(0).to(device)  # (B, H, W) = (1, H, W)
        bbox_tensor = bbox.unsqueeze(0).to(device)  # (1, 4)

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
        image_embedding = sam.image_encoder(image_tensor)

        # Encode the prompt (bounding box)
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=None,
            boxes=bbox_tensor,
            masks=None
        )

        # Decode the mask from the embeddings
        low_res_mask, iou_pred = sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False
        )

        # Upsample the predicted mask to the original image size
        pred_mask_tensor = sam.postprocess_masks(
            low_res_mask,
            input_size=target_size,
            original_size=target_size
        )  # shape: (1, 1, H, W)

        # Optionally compute loss for evaluation
        gt_mask_tensor = gt_mask_tensor.unsqueeze(1).float()  # (B,1,H,W) = (1,1,H,W)
        gt_mask_tensor = F.interpolate(gt_mask_tensor, size=target_size, mode='nearest')

        loss = dice_loss_fn(pred_mask_tensor, gt_mask_tensor)
        print(f'Loss per image: {loss.item()}')

        return pred_mask_tensor.squeeze(0).squeeze(0).cpu().numpy()  # (H,W)


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)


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

    return plt.gcf()


def detect_tumor_3d(images, gt_masks, patient_record_name):
    dataset = SAM_inference_3d.EvalDataset(images, gt_masks)
    dataloader = SAM_inference_3d.DataLoader(dataset, batch_size=SAM_inference_3d.BATCH_SIZE, shuffle=False)

    all_pred_masks = []
    total_loss = 0.0
    num_steps = 0

    with torch.no_grad():
        loop = SAM_inference_3d.tqdm(dataloader, desc=f"{patient_record_name}")
        for batch_idx, batch_data in enumerate(loop):
            pred_mask_tensor, loss_per_batch = SAM_inference_3d.inference_batch(batch_data)
            total_loss += loss_per_batch
            num_steps += 1
            loop.set_postfix(loss=loss_per_batch)
            pred_masks = pred_mask_tensor.squeeze(1).cpu().numpy()
            all_pred_masks.extend(pred_masks)

        mask_3d = np.stack(all_pred_masks, axis=0)

    avg_loss = total_loss / num_steps
    print(f'Average loss: {avg_loss}')
    return avg_loss, mask_3d


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/model', methods=['POST', 'GET'])
def model():



    global device, sam, dice_loss_fn, test_images, test_masks
    files = request.files.getlist("files")
    use_3d = request.form.get("use_3d")

    if use_3d == "False":
        print("false")
        return
    print("true")
    first_file = files[0].filename
    folder_name = os.path.dirname(first_file)
    saved_files = []
    for file in files:
        if file.filename:
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            file.save(file_path)
            saved_files.append(file.filename)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'Running on device: {device}')

    hf_repo = "ivytran/samft_stacked_e6"
    base_ckpt_path = hf_hub_download(repo_id=hf_repo, filename="sam_vit_b_01ec64.pth")
    finetuned_ckpt_path = hf_hub_download(repo_id=hf_repo, filename="samft_stacked6.pth")

    # ------------------ Load Base SAM and Fine-Tuned Weights ------------------
    sam = sam_model_registry["vit_b"](checkpoint=base_ckpt_path)
    sam.to(device)
    sam.load_state_dict(torch.load(finetuned_ckpt_path, map_location=device)['model_state_dict'])
    sam.eval()
    print("Model loaded and ready for inference.")
    dice_loss_fn = DiceLoss(sigmoid=True)

    test_images, test_masks = get_testing_data(folder_name)

    slice_num = 80
    test_image, test_gt_mask, test_bbox = SAM_inference_2d.preprocess_input_image(test_images, test_masks, slice_num)

    predicted_mask = inference(test_image, test_gt_mask, test_bbox)
    img = plot_and_compare(test_image, test_gt_mask, predicted_mask)

    filename = f"result_img_{uuid.uuid4().hex}.png"
    img_path = os.path.join("img", filename)
    img.savefig(img_path)
    image_url = url_for('uploaded_file', filename=filename)

    #-----3D-----

    mesh = trimesh.voxel.ops.matrix_to_marching_cubes(test_masks)
    gt_file =  f"gt_mask_{uuid.uuid4().hex}.obj"
    mesh.export(os.path.join("img", gt_file))
    gt_url = url_for('uploaded_file', filename=gt_file)

    if use_3d == "False":
        return jsonify({"image_url": image_url, "gt_url": gt_url})

    SAM_inference_3d.MAIN_SAM = sam
    SAM_inference_3d.MAIN_DEVICE = device
    SAM_inference_3d.MAIN_LOSS_FUNCTION = dice_loss_fn

    test_images, gt_masks = SAM_inference_3d.get_testing_data(os.path.join(UPLOAD_FOLDER, folder_name))
    avg_loss_per_patient, predicted_mask  = detect_tumor_3d(test_images, gt_masks, folder_name)

    mesh = trimesh.voxel.ops.matrix_to_marching_cubes(predicted_mask, (4.0,1.0,1.0), 0.5) #  mask, spacing, threshold
    pred_file =  f"pred_mask_{uuid.uuid4().hex}.obj"
    mesh.export(os.path.join("img", pred_file))
    pred_url = url_for('uploaded_file', filename=pred_file)


    return jsonify({"image_url": image_url, "gt_url": gt_url, "pred_url": pred_url})


@app.route('/img/<filename>')
def uploaded_file(filename):
    return send_from_directory("img", filename)


if __name__ == "__main__":
    app.run(debug=True)