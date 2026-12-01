import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

PATH_TRAIN_DATA = 'data/train'
PATIENT_RECORD_FOLDER_PREFIX = 'BraTS20_Training_'
STRING_MRI_TYPE_STACKED = 'stacked'
STRING_MRI_TYPE_FLAIR = 'flair'
STRING_MRI_TYPE_T1CE = 't1ce'
STRING_MRI_TYPE_T2 = 't2'


def normalize(img):
    """
    Normalize a NumPy array image to [0,255] and convert to uint8.
    """
    img = (img - np.min(img)) / (np.max(img) - np.min(img)) * 255.0
    return img.astype(np.uint8)


def extract_data(path_patient_record_folder, record_name):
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
        return

    for i in range(flair.shape[2]):
        img_slice_stacked = np.stack([flair[:, :, i], t1ce[:, :, i], t2[:, :, i]], axis=-1)
        img_slice_flair = flair[:, :, i]
        img_slice_t1ce = t1ce[:, :, i]
        img_slice_t2 = t2[:, :, i]
        mask_slice = (mask[:, :, i] > 0).astype(np.uint8) * 255

        if np.any(mask_slice):
            fig = plt.figure(figsize=(20, 13))

            plt.subplot(1, 5, 1)
            plt.title("Stacked")
            plt.imshow(img_slice_stacked)
            plt.axis("off")

            plt.subplot(1, 5, 2)
            plt.title("Flair")
            plt.imshow(img_slice_flair, cmap='gray')
            plt.axis("off")

            plt.subplot(1, 5, 3)
            plt.title("t1ce")
            plt.imshow(img_slice_t1ce, cmap='gray')
            plt.axis("off")

            plt.subplot(1, 5, 4)
            plt.title("t2")
            plt.imshow(img_slice_t2, cmap='gray')
            plt.axis("off")

            plt.subplot(1, 5, 5)
            plt.title("true mask")
            plt.imshow(mask_slice, cmap='gray')
            plt.axis("off")

            save_name = f'mri_type_comparison/{record_name}_slice{i}'
            plt.savefig(save_name, dpi=300, bbox_inches='tight')
            plt.close(fig)


def get_training_data():
    for entry in os.listdir(PATH_TRAIN_DATA):
        if entry.startswith(PATIENT_RECORD_FOLDER_PREFIX):
            extract_data(os.path.join(PATH_TRAIN_DATA, entry), entry)


if __name__ == '__main__':
    print('Preparing training data...')
    get_training_data()
