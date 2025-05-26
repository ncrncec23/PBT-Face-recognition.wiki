# Facial recognition in real time using deep learning models / _Prepoznavanje lica u realnom vremenu korištenjem modela dubokog učenja_

## 1. Setup / _Konfiguracija_

### 1.1 Install Dependencies / _Instaliranje potrebnih knjižica_
In this section we will install important libaries that will be later implemented in the code of an application. <br>
_U ovoj sekciji instalirati ćemo potrebne knjižice koje će kasnije biti korisne i implementirane u samoj aplikaciji._
```bash
pip install tensorflow opencv-python matplotlib
```
### 1.2 Import Dependencies / _Uvoz potrebnih knjižnica_
Importing standard python dependencies / _Uvoz standardnih python knjižica_
```python
# Import standard dependencies / Uvoz standardnih knjižica
import cv2
import os
import random
import numpy as np
from matplotlib import pyplot as plt
```
Importing tensorflow dependencies that are used for deep learning aspects of the application <br>
_Uvoz tensorflow knjižica koje su korištene kao aspekti dubokog učenja u aplikaciji._
```python
# Import tensorflow dependencies - Functional API / Uvoz tensorflow knjižica konkretno Functional API
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Conv2D, Dense, MaxPooling2D, Input, Flatten
import tensorflow as tf
```
### 1.3 Set GPU Growth / _Omogućavanje dinamičkog korištenja GPU memorije_
```python
# Avoid OOM (Out of memory) errors by setting GPU Memory Consumption Growth
# Sprječavanje OOM grešaka postavljanjem ograničenja za korištenje GPU memorije.
def GpuGrowth():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

GpuGrowth()
```
### 1.4 Create Folder Structures / _Kreiranje strukture mapa_
```python
# Setup paths / Konfiguracija putanja
POS_PATH = os.path.join('data', 'positive')
NEG_PATH = os.path.join('data', 'negative')
ANC_PATH = os.path.join('data', 'anchor')

# Make the directories / Stvori direktorije
os.makedirs(POS_PATH)
os.makedirs(NEG_PATH)
os.makedirs(ANC_PATH)
```

## 2. Collect Positives and Anchors / _Prikupljanje pozitivnih uzoraka i sidara_

### 2.1 Unzip Labelled Faces in the Wild Dataset
Unzip the file that is downloaded from this [Link](https://archive.org/details/lfw-dataset)
```python
# Move LFW images to the following repository data/negative / Premjesti LFW slike u direktorij data/negative
for directory in os.listdir('archive/lfw-deepfunneled/lfw-deepfunneled'):
    for file in os.listdir(os.path.join('archive/lfw-deepfunneled/lfw-deepfunneled', directory)):
       EX_PATH = os.path.join('archive/lfw-deepfunneled/lfw-deepfunneled', directory, file)
       NEW_PATH = os.path.join(NEG_PATH, file)
       os.replace(EX_PATH, NEW_PATH)
```
### 2.2 Collect Positive and Anchor classes / _Prikupljanje pozitivnih i sidrenih klasa_
```python
# Establish the connection to the camera / Uspostavi vezu s kamerom 
cap = cv2.VideoCapture(0)
while cap.isOpened():
    ret, frame = cap.read()

    # Crop the frame to 250x250px / Isijeci sliku 
    frame = frame[120:120+250, 200:200+250]  

    # Collect anchors images / Prikupi uzorke sidra
    if cv2.waitKey(1) & 0xFF == ord('a'):
        imgname = os.path.join(ANC_PATH, '{}.jpg'.format(uuid.uuid1()))
        cv2.imwrite(imgname, frame)

    # Collect positives images / Prikupi pozitivne uzorke 
    if cv2.waitKey(1) & 0xFF == ord('p'):
        imgname = os.path.join(POS_PATH, '{}.jpg'.format(uuid.uuid1()))
        cv2.imwrite(imgname, frame)

    # Show image back to the screen / Prikaži sliku na ekranu   
    cv2.imshow('Face recognition app', frame)   

    # Exit the loop if 'q' is pressed / Izađi iz petlje ako je pritisnuta tipka 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Exit the loop if the window is closed / Izađi iz petlje ako je prozor zatvoren    
    if cv2.getWindowProperty('Face recognition app', cv2.WND_PROP_VISIBLE) < 1:
        break
# Relase the camera and destroy all windows / Otpusti kameru i uništi sve prozore   
cap.release()
cv2.destroyAllWindows()
```

## 3. Load and Preprocess Images / _Učitaj i predprocesiraj slike_

### 3.1 Get Image Directories / _Dohvati mape sa slikama_
```python
anchor = tf.data.Dataset.list_files(ANC_PATH +'\*.jpg').take(300)
positive = tf.data.Dataset.list_files(POS_PATH +'\*.jpg').take(300)
negative = tf.data.Dataset.list_files(NEG_PATH +'\*.jpg').take(300)
```

### 3.2 Preprocessing - Scale and Resize / _Predprocesiranje - Skaliraj i promijeni_
```python
def Preprocess(file_path):
    
    # Read in the image / Pročitaj sliku
    byte_img = tf.io.read_file(file_path)
    # Load in the image / Učitaj sliku  
    img = tf.io.decode_jpeg(byte_img)
    
    # Preprocessing steps / Koraci obrade
    img = tf.image.resize(img, (100, 100))
    # Scale the image to [0,1] / Promijeni veličinu slike na [0,1]
    img = img / 255.0

    # Return image
    return img
```
### 3.3 Create Labelled Dataset / _Kreiranje označenog skupa podataka_
```python
positives = tf.data.Dataset.zip((anchor, positive, tf.data.Dataset.from_tensor_slices(tf.ones(len(anchor)))))
negatives = tf.data.Dataset.zip((anchor, negative, tf.data.Dataset.from_tensor_slices(tf.zeros(len(anchor)))))
data = positives.concatenate(negatives)  
```

### 3.4 Build Train and Test Partition / _Kreiranje particije za treniranje i testiranje_
```python
# Preprocess the images in the Dataset / Obradi slike u skupu podataka  
def Preprocess_Twin(input_img, validation_img, label):
    return(Preprocess(input_img), Preprocess(validation_img), label)

# Bulid dataloader pipeline / Izgradi pipeline za učitavanje podataka   
data = data.map(Preprocess_Twin)
data = data.cache() 
data = data.shuffle(buffer_size=1024)

# Training partition / Particija za treniranje
train_data = data.take(round(len(data)*.7)) 
train_data = train_data.batch(16)
train_data = train_data.prefetch(8)    

# Testing partition / Particija za testiranje   
test_data = data.skip(round(len(data)*.7))
test_data = test_data.take(round(len(data)*.3))
test_data = test_data.batch(16) 
test_data = test_data.prefetch(8)    
```
## 4. Model Engineering / _Inženjerstvo modela_

### 4.1 Build Embedding Layer / _Izrada embeding sloja_
```python
def make_embedding():
    inp = Input(shape=(100, 100, 3), name='input_image')

    # First block of convolutional layers / Prva blok konvolucijskih slojeva
    c1 = Conv2D(64, (10, 10), activation='relu')(inp)
    m1 = MaxPooling2D(64, (2, 2), padding='same')(c1)   

    # Second block of convolutional layers / Druga blok konvolucijskih slojeva  
    c2 = Conv2D(128, (7, 7), activation='relu')(m1)
    m2 = MaxPooling2D(64, (2, 2), padding='same')(c2)

    # Third block of convolutional layers / Treća blok konvolucijskih slojeva
    c3 = Conv2D(128, (4, 4), activation='relu')(m2)
    m3 = MaxPooling2D(64, (2, 2), padding='same')(c3)

    # Final embedding block / Završni blok  
    c4 = Conv2D(256, (4, 4), activation='relu')(m3)
    f1 = Flatten()(c4)
    d1 = Dense(4096, activation='sigmoid')(f1)

    return Model(inputs=inp ,outputs=d1, name='Embedding')
```

### 4.2 Build Distance Layer / _Izrada sloja za izračun vrijednosti_
```python
# Siamise L1 distance Class / Siamise L1 udaljenost klasa
class L1Dist(Layer):

    # Init method / Inicijalizacija 
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    # Similarity method / Metoda sličnosti  
    def call(self, inputs):
        input_embedding, validation_embedding = inputs
        return tf.math.abs(input_embedding - validation_embedding)
```

### 4.3 Make Siamese Model / _Izradi Siamese Model_
```python
def make_siamese_model():

    # Anchor input image in the network / Sidrova ulazna slika u mreži
    input_image = Input(name='input_image', shape=(100, 100, 3))

    # Validation input image in the network / Ulazna slika za validaciju u mreži
    validation_image = Input(name='validation_image', shape=(100, 100, 3))

    # Combine siamese distance components / Kombiniraj komponente siamiskih udaljenosti
    siamese_layer = L1Dist(name='distance')
    distances = siamese_layer([embedding(input_image), embedding(validation_image)])

    # Classification layer / Klasa klasifikacije    
    classifier = Dense(1, name='dense', activation='sigmoid')(distances)  

    return Model(inputs=[input_image, validation_image], outputs=classifier, name='SiameseNetwork')

embedding = make_embedding()
siamese_model = make_siamese_model()
siamese_model.summary()
```

## 5. Training / _Trening_

### 5.1 Set Up a Loss and Optimizer / _Postavi funkciju gubitka_
```python
binary_cross_entropy = tf.keras.losses.BinaryCrossentropy()
opt = tf.keras.optimizers.Adam(1e-4)
```

### 5.2 Establish Checkpoints / _Ostvari checkpoint_
```python
# Establish the checkpoint directory / Uspostavi direktorij za checkpoint
checkpoint_dir = './training_checkpoints'
checkpoint_prefix = os.path.join(checkpoint_dir, 'ckpt')
checkpoint = tf.train.Checkpoint(opt=opt, siamese_model=siamese_model)
```

### 5.3 Build Train Step Function / _Izrada funkcije koraka treniranja_
```python
@tf.function
def train_step(batch):
    
    with tf.GradientTape() as tape:
        
        # Get anchor and positive/negative images / Uzimanje sidrenih i pozitivnih/negativnih slika
        X = batch[:2]
        # Get the labels / Uzimanje oznaka
        Y = batch[2]

        # Foward pass / Prolaz unaprijed
        yhat = siamese_model(X, training=True)
        # Calculate the loss / Izračunaj gubitak
        loss = binary_cross_entropy(Y, yhat)

    # Calculate gradients / Izračunaj gradijente
    grad = tape.gradient(loss, siamese_model.trainable_variables)
    
    # Calculate updated weights and apply to siamese model / Izračunaj ažurirane težine i primijeni na siamiskom modelu
    opt.apply_gradients(zip(grad, siamese_model.trainable_variables))
    
    # Return loss / Vratiti gubitak
    return loss
```

### 5.4 Build Training Loop /  _Izrada petlje treniranja_
```python
# Training loop / Petlja treniranja
def train(data, EPOCHS):
    # Loop through epochs / Petlja kroz epohe
    for epoch in range(1, EPOCHS+1):
        print('\n Epoch {}/{}'.format(epoch, EPOCHS))
        progbar = tf.keras.utils.Progbar(len(data))
        
        # Loop through each batch / Petlja kroz svaki batch
        for idx, batch in enumerate(data):
            # Run train step here
            train_step(batch)
            progbar.update(idx+1)
        
        # Save checkpoints / Spremi checkpoint
        if epoch % 10 == 0: 
            checkpoint.save(file_prefix=checkpoint_prefix)
```

### 5.5 Train the model / _Treniraj model_
```python
# Train the model / Treniraj model
EPOCHS = 50 
train(train_data, EPOCHS)
```

## 6. Evaluate Model / _Evauliraj Model_

### 6.1 Import Metrics / _Uvezi metrike_
```python
# Import metric calcuations / Uvoz metrika
from tensorflow.keras.metrics import Precision, Recall
```
### 6.2 Make predictions / _Napravi predikcije_
```python 
# Get a batch of test data / Uzimanje testnog skupa podataka    
test_input, test_val, y_true = test_data.as_numpy_iterator().next()

# Make predictions / Predikcija 
y_hat = siamese_model.predict([test_input, test_val]) 

# Post processing the results / Postprocesiranje rezultata
[1 if prediction > 0.5 else 0 for prediction in y_hat ]
```

### 6.3 Calculate Metrics / _Izračunaj metrike_
```python
# Calculate precision and recall / Izračunaj preciznost i odziv
m = Recall()

# Calculate the recall / Izračunaj odziv    
m.update_state(y_true, y_hat)

# Return recall result / Vratiti rezultat odziva
m.result().numpy()  

# Creating a metric object 
m = Precision()

# Calculating the recall value 
m.update_state(y_true, y_hat)

# Return Recall Result
m.result().numpy()
```
Calculating the FAR and FRR / _Izračunavanje FAR-a i FRR-a_
```python
# Calculate the FAR and FRR / Izračunaj FAR i FRR  
false_accepts = np.logical_and(y_pred == 1, y_true == 0)
false_rejects = np.logical_and(y_pred == 0, y_true == 1)
FAR = np.sum(false_accepts) / np.sum(y_true == 0)
FRR = np.sum(false_rejects) / np.sum(y_true == 1)

# Print the results / Ispis rezultata
print(f"FAR: {FAR * 100:.2f}%")
print(f"FRR: {FRR * 100:.2f}%")
```
## 7. Save Model / _Spremi model_
Saving and reloading the siamese model
```python
# Save the model / Spremi model
siamese_model.save('siamesemodel.h5')

# Reload model 
model = tf.keras.models.load_model('siamesemodel.h5', 
                                   custom_objects={'L1Dist':L1Dist, 'BinaryCrossentropy':tf.losses.BinaryCrossentropy})
```

## 8. Real Time Test / _Test u realnom vremenu_

### 8.1 Verification Function / _Funkcija za verifikaciju_
```python
def verify(model, detection_threshold, verification_threshold):
    results = []    
    for image in os.listdir(os.path.join('application_data', 'verification_images')):
        input_img = Preprocess(os.path.join('application_data', 'input_image', 'input_image.jpg'))
        validation_img = Preprocess(os.path.join('application_data', 'verification_images', image))

        # Make Predictions 
        result = model.predict(list(np.expand_dims([input_img, validation_img], axis=1)))
        # result = model.predict([np.expand_dims(input_img, axis=0), np.expand_dims(validation_img, axis=0)])
        results.append(result)

    # Detection Threshold: Metric above which a prediciton is considered positive 
    detection = np.sum(np.array(results) > detection_threshold)
    print(detection)
    verification = detection / len(os.listdir(os.path.join('application_data', 'verification_images'))) 
    print(verification)
    
    # Verification Threshold: Proportion of positive predictions / total positive samples     
    verified = verification > verification_threshold

    return results, verified
```
### 8.2 OpenCV Real Time Verification / _OpenCV verifikacija u realnom vremenu_
```python
cap = cv2.VideoCapture(0)
while cap.isOpened():
    ret, frame = cap.read()

    frame = frame[120:120+250, 200:200+250] 

    cv2.imshow("Verification", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('v'):
        # snimanje slike i verifikacija
        cv2.imwrite(os.path.join('application_data', 'input_image', 'input_image.jpg'), frame)
        results, verified = verify(model, 0.9, 0.7)
        print(verified)
    elif key == ord('q'):
        break

    if cv2.getWindowProperty('Verification', cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
```