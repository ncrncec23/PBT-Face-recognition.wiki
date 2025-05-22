# Prepoznavanje lica u realnom vremenu korištenjem dubokog učenja

## 1. Setup / _Konfiguracija_

### 1.1 Install Dependencies / _Instaliranje potrebnih knjižica_
In this section we will install important libaries that will be later implemented in the code of an application. <br>
_U ovoj sekciji instalirati ćemo potrebne knjižice koje će kasnije biti korisne i implementirane u samoj aplikaciji._
```bash
!pip install tensorflow==2.4.1 tensorflow-gpu==2.4.1 opencv-python matplotlib
```
### 1.2 Import Dependencies / _Uvoz potrebnih knjižnica_
Importing standard python dependencies / _Uvoz standardnih python knjižica_
```python
# Import standard dependencies
import cv2
import os
import random
import numpy as np
from matplotlib import pyplot as plt
```
Importing tensorflow dependencies that are used for deep learning aspects of the application <br>
_Uvoz tensorflow knjižica koje su korištene kao aspekti dubokog učenja u aplikaciji._
```python
# Import tensorflow dependencies - Functional API
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Conv2D, Dense, MaxPooling2D, Input, Flatten
import tensorflow as tf
```
### 1.3 Set GPU Growth / _Omogućavanje dinamičkog korištenja GPU memorije_