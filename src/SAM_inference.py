import torch
from segment_anything import sam_model_registry
from monai.losses import DiceLoss
from huggingface_hub import hf_hub_download
from SAM_inference_3d import detect_tumor_3d
from SAM_inference_2d import detect_tumor_2d


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'Running on device: {device}')

    # ------------------ Download checkpoints from Hugging Face ------------------
    hf_repo = "ivytran/samft_stacked_e6"
    base_ckpt_path = hf_hub_download(repo_id=hf_repo, filename="sam_vit_b_01ec64.pth")
    print("Success: Base checkpoint downloaded from Hugging Face.")
    finetuned_ckpt_path = hf_hub_download(repo_id=hf_repo, filename="samft_stacked6.pth")
    print("Success: Finetuned checkpoint downloaded from Hugging Face.")

    # ------------------ Load Base SAM and Fine-Tuned Weights ------------------
    sam = sam_model_registry["vit_b"](checkpoint=base_ckpt_path)
    sam.to(device)
    sam.load_state_dict(torch.load(finetuned_ckpt_path, map_location=device)['model_state_dict'])
    sam.eval()
    print("Model loaded and ready for inference.")
    dice_loss_fn = DiceLoss(sigmoid=True)

    # ------------------ We can choose 2D or 3D ------------------
    process_2d = True
    if process_2d:
        detect_tumor_2d(device, sam, dice_loss_fn)
    else:
        detect_tumor_3d(device, sam, dice_loss_fn)


