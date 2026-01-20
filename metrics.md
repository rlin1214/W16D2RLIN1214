I trained a simple neural network on the FashionMNIST dataset for three epochs using a custom LearnedAffine layer. The model converged quickly, achieving reasonable accuracy given its simplicity.

The LearnedAffine layer behaved as expected, learning scale and bias parameters for each input dimension. Using AdamW provided stable optimization, and the StepLR scheduler helped gradually reduce the learning rate, which slightly improved evaluation stability across epochs.

One limitation of the experiment is the simplicity of the architecture. The model lacks convolutional layers, which are better suited for image data. As a result, performance is not competitive with modern CNNs. Additionally, the affine layer operates on flattened pixels, which removes spatial structure.

If I were to extend this work, I would integrate the LearnedAffine layer into a convolutional network, explore OneCycleLR, and add validation metrics such as loss curves. I would also experiment with different initialization strategies for gamma and beta.

When running python train.py,
PS C:\Users\BOSSE\source\repos\W16D2 CLASSWORK\aise_w16d2_nn_engineering>python train.py
Epoch 1: accuracy=0.8245
Epoch 2: accuracy=0.8324
Epoch 3: accuracy=0.8414