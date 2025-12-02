# train_small.py
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

# Paths
train_dir = 'data/train'   # created by make_ham_folders.py
val_dir   = 'data/val'

# Hyperparams
img_size = (224, 224)
batch_size = 16    # reduce if OOM
epochs = 10        # start small, later increase

# Generators (on-the-fly loading + augmentation)
train_datagen = ImageDataGenerator(rescale=1./255,
                                   rotation_range=20,
                                   width_shift_range=0.1,
                                   height_shift_range=0.1,
                                   shear_range=0.1,
                                   zoom_range=0.1,
                                   horizontal_flip=True,
                                   vertical_flip=True,
                                   fill_mode='nearest')

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(train_dir,
                                              target_size=img_size,
                                              batch_size=batch_size,
                                              class_mode='binary',
                                              shuffle=True)

val_gen = val_datagen.flow_from_directory(val_dir,
                                          target_size=img_size,
                                          batch_size=batch_size,
                                          class_mode='binary',
                                          shuffle=False)

# Build model (your architecture)
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(img_size[0], img_size[1], 3)))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Flatten())
model.add(Dropout(0.5))
model.add(Dense(512, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# Callbacks
os.makedirs('models', exist_ok=True)
checkpoint = ModelCheckpoint('models/skin_cancer_detection_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

# Train
model.fit(train_gen,
          validation_data=val_gen,
          epochs=epochs,
          callbacks=[checkpoint, reduce_lr])

print("Training finished. Best model saved to models/skin_cancer_detection_model.h5")
