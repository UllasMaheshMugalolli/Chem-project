import pandas as pd
import os
import shutil
import sys


full_data_path = 'D:/Downloads/bms-molecular-translation'

# ----------------------------------------------

# --- Sanity Check ---
if 'REPLACE_WITH_YOUR_FULL_PATH' in full_data_path:
    print("!!! ERROR: Please open the create_subset.py file and edit the 'full_data_path' variable on line 11.")
    sys.exit()

# --- Define paths and settings ---
full_labels_file = os.path.join(full_data_path, 'train_labels.csv')
full_images_folder = os.path.join(full_data_path, 'train')
sample_size = 200000

# --- Define new subset folder paths ---
subset_folder = 'dataset_subset'
subset_images_folder = os.path.join(subset_folder, 'images')
subset_labels_file = os.path.join(subset_folder, 'labels.csv')

print("Starting dataset subset creation...")

# 1. Create the new directories for our subset
os.makedirs(subset_images_folder, exist_ok=True)
print(f"Created directory: {subset_images_folder}")

# 2. Read the full labels CSV file
print(f"Reading full labels file from {full_labels_file}...")
full_labels_df = pd.read_csv(full_labels_file)

# 3. Randomly sample the desired number of rows
print(f"Randomly sampling {sample_size} images...")
subset_df = full_labels_df.sample(n=sample_size, random_state=42)

# 4. Save the new, smaller labels CSV
subset_df.to_csv(subset_labels_file, index=False)
print(f"Saved new labels file to: {subset_labels_file}")

# 5. Copy the sampled image files to the new directory
print("Copying image files... (This may take over an hour)")
for i, row in enumerate(subset_df.itertuples()):
    image_id = row.image_id
    
    # The images are stored in folders based on their first character
    image_filename = f"{image_id[0]}/{image_id[1]}/{image_id[2]}/{image_id}.png"
    
    source_path = os.path.join(full_images_folder, image_filename)
    destination_path = os.path.join(subset_images_folder, f"{image_id}.png")
    
    shutil.copy(source_path, destination_path)

    # Print progress every 10,000 images
    if (i + 1) % 10000 == 0:
        print(f"  ...copied {i + 1} / {sample_size} images")

print("\nSubset creation complete!")
print(f"Your new dataset is ready in the '{subset_folder}' directory.")