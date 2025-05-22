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
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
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

### 2.1 Untar Labelled Faces in the Wild Dataset

