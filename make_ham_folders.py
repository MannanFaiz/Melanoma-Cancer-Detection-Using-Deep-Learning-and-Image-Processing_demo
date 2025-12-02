import os, pandas as pd, shutil
from sklearn.model_selection import train_test_split

# Paths
HAM_DIR = 'HAM10000_images'          # Folder containing all images
META_CSV = 'HAM10000_metadata.csv'   # Metadata file
OUT_DIR = 'data'                     # Output folder for train/val

# Create output folders
os.makedirs(os.path.join(OUT_DIR, 'train', 'melanoma'), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, 'train', 'non_melanoma'), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, 'val', 'melanoma'), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, 'val', 'non_melanoma'), exist_ok=True)

# Read metadata
df = pd.read_csv(META_CSV)

# Map labels (melanoma = 'mel')
df['label'] = df['dx'].apply(lambda x: 'melanoma' if x.lower() == 'mel' else 'non_melanoma')

# Train/val split
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# Copy function
def copy_images(rows, split):
    for _, row in rows.iterrows():
        img_name = row['image_id'] + '.jpg'
        src = os.path.join(HAM_DIR, img_name)
        dst = os.path.join(OUT_DIR, split, row['label'], img_name)
        if os.path.exists(src):
            shutil.copy(src, dst)
        else:
            print("Missing image:", src)

# Copy images to folders
copy_images(train_df, 'train')
copy_images(val_df, 'val')

print("\nDONE! Train/Val folders created successfully.\n")
