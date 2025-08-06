# GoogLeNet
Overview
I implemented the GoogLeNet (Inception v1) convolutional neural network architecture using Keras with TensorFlow as the backend. The model is trained on the CIFAR-10 dataset for image classification, which consists of 60,000 32x32 color images across 10 classes. My implementation includes the core Inception modules, auxiliary classifiers, and a training setup with a learning rate scheduler.
Key Components
1. Data Preparation

Dataset: Loaded the CIFAR-10 dataset using keras.datasets.cifar10.
Preprocessing:
Resized images to 112x112 pixels to suit the model's input requirements using cv2.resize.
Converted labels to one-hot encoded format using keras.utils.np_utils.to_categorical.
Normalized pixel values to the range [0, 1] by dividing by 255.
Used float16 data type to reduce memory usage.



2. Inception Module

Implemented a custom inception_module function to create the Inception block, a hallmark of GoogLeNet.
Each module consists of four parallel branches:
1x1 convolution.
1x1 convolution followed by a 3x3 convolution.
1x1 convolution followed by a 5x5 convolution.
3x3 max pooling followed by a 1x1 convolution.


Outputs of all branches are concatenated along the channel axis.
Used ReLU activation and Glorot uniform initialization for weights, with a constant bias initializer (0.2).

3. Model Architecture

Input Layer: Accepts images of shape (112, 112, 3).
Initial Layers:
7x7 convolution with stride 2, followed by max pooling (3x3, stride 2).
1x1 and 3x3 convolutions to further process features.


Inception Blocks: Stacked multiple Inception modules (3a, 3b, 4a, 4b, 4c, 4d, 4e, 5a, 5b) with varying filter sizes to capture multi-scale features.
Auxiliary Classifiers:
Added two auxiliary classifiers after Inception modules 4a and 4d to improve gradient flow during training.
Each includes average pooling, 1x1 convolution, dense layers, and a softmax output for 10 classes.
Applied dropout (0.7) to reduce overfitting.


Final Layers:
Global average pooling to reduce spatial dimensions.
Dropout (0.4) followed by a dense layer with softmax activation for the final output.


Output: The model produces three outputs (main and two auxiliary classifiers), each predicting 10 classes.

4. Training Setup

Optimizer: Used Stochastic Gradient Descent (SGD) with an initial learning rate of 0.01 and momentum of 0.9.
Learning Rate Scheduler: Implemented a custom decay function that reduces the learning rate by a factor of 0.96 every 8 epochs.
Loss Function: Used categorical cross-entropy for all three outputs (main and auxiliary classifiers) with loss weights of 1.0, 0.3, and 0.3, respectively.
Training:
Trained for 25 epochs with a batch size of 256.
Used the preprocessed CIFAR-10 training and validation sets.
Applied the learning rate scheduler as a callback to adjust the learning rate dynamically.



Achievements

Successfully implemented the complex GoogLeNet architecture with Inception modules and auxiliary classifiers.
Adapted the model for the CIFAR-10 dataset by resizing images and normalizing data.
Incorporated a learning rate scheduler to optimize training performance.
Configured the model to handle multiple outputs, balancing the contribution of auxiliary classifiers to the overall loss.

Potential Improvements

Experiment with different image sizes or data augmentation to improve model performance.
Fine-tune hyperparameters (e.g., learning rate, dropout rates) for better convergence.
Evaluate the model’s accuracy and loss on the test set to assess performance.
