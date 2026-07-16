import os
import shutil

# --- Configuration ---
# The names of your class folders. The order here determines the new class ID.
# 'auto' will be class 0, 'truck' will be class 1.
CLASS_FOLDERS = ['auto', 'truck'] 

# The name of the new folder for the merged dataset.
OUTPUT_DIR = 'merged_vehicle_dataset'

# The splits you want to process (e.g., train, valid, test).
SPLITS = ['train', 'valid']

# --- Main Script ---

def merge_datasets():
    print(f"Starting dataset merge...")
    print(f"Classes to merge: {CLASS_FOLDERS}")
    print(f"Output directory: {OUTPUT_DIR}\n")

    # 1. Create the new directory structure
    for split in SPLITS:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'labels'), exist_ok=True)
    print("Created new directory structure.")

    # 2. Iterate through each class, process its files, and move them
    for new_class_id, class_name in enumerate(CLASS_FOLDERS):
        print(f"\nProcessing class: '{class_name}' (New Class ID: {new_class_id})")
        for split in SPLITS:
            source_image_dir = os.path.join(class_name, split, 'images')
            source_label_dir = os.path.join(class_name, split, 'labels')
            
            dest_image_dir = os.path.join(OUTPUT_DIR, split, 'images')
            dest_label_dir = os.path.join(OUTPUT_DIR, split, 'labels')

            # Check if source directories exist before proceeding
            if not os.path.isdir(source_label_dir):
                print(f"  - WARNING: Skipping {source_label_dir} (does not exist).")
                continue
            
            print(f"  - Processing {split} split...")
            
            # Get a list of all label files
            label_files = [f for f in os.listdir(source_label_dir) if f.endswith('.txt')]

            for label_file in label_files:
                # --- Handle Labels ---
                source_label_path = os.path.join(source_label_dir, label_file)
                dest_label_path = os.path.join(dest_label_dir, label_file)
                
                with open(source_label_path, 'r') as f_in:
                    lines = f_in.readlines()
                
                # Rewrite the label file with the new class ID
                with open(dest_label_path, 'w') as f_out:
                    for line in lines:
                        parts = line.strip().split()
                        # The first part is the class ID, replace it
                        parts[0] = str(new_class_id)
                        f_out.write(' '.join(parts) + '\n')

                # --- Handle Corresponding Image ---
                # Find the corresponding image file (could be .jpg, .png, etc.)
                base_name = os.path.splitext(label_file)[0]
                image_found = False
                for ext in ['.jpg', '.jpeg', '.png']:
                    image_file = base_name + ext
                    source_image_path = os.path.join(source_image_dir, image_file)
                    if os.path.exists(source_image_path):
                        dest_image_path = os.path.join(dest_image_dir, image_file)
                        shutil.copy2(source_image_path, dest_image_path)
                        image_found = True
                        break
                
                if not image_found:
                    print(f"    - WARNING: No corresponding image found for label {label_file}")

    print("\nSuccessfully processed all files.")

    # 3. Create the data.yaml file
    yaml_content = f"""
train: ../{OUTPUT_DIR}/train/images
val: ../{OUTPUT_DIR}/valid/images

# number of classes
nc: {len(CLASS_FOLDERS)}

# class names
names: {CLASS_FOLDERS}
"""
    yaml_path = os.path.join(OUTPUT_DIR, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"\nCreated 'data.yaml' at {yaml_path}")
    print("\n--- Merge Complete! ---")


if __name__ == '__main__':
    merge_datasets()