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

## 3. Load and Preprocess Images / _Učitaj i predobradi slike_

### 3.1 Get Image Directories / _Dohvati mape sa slikama_
```python
anchor = tf.data.Dataset.list_files(ANC_PATH +'\*.jpg').take(300)
positive = tf.data.Dataset.list_files(POS_PATH +'\*.jpg').take(300)
negative = tf.data.Dataset.list_files(NEG_PATH +'\*.jpg').take(300)
```

### 3.2 Preprocessing - Scale and Resize / _Predobrada - Skaliraj i promijeni_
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
## 4. Model Engineering / _Inžinjerstvo modela_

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

## 5. Training / Trening

### 5.1 Set Up a Loss Function / Postavi funkciju gubitka