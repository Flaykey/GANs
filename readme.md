# Generative Adversarial Networks (GANs)

A PyTorch implementation of **Deep Convolutional Generative Adversarial Networks (DCGAN)** and **Wasserstein GAN with Gradient Penalty (WGAN-GP)**, exploring adversarial training and generative modeling.

The project focuses on understanding the underlying mathematics and implementing the architectures and training procedures rather than relying on high-level GAN libraries.

## Implemented Models

### 1. Deep Convolutional GAN (DCGAN)

DCGAN uses convolutional neural networks for both the generator and discriminator.

- Transposed convolutions for image generation.
- Convolutional layers for image discrimination.
- Batch normalization and ReLU activations.
- Adversarial training using binary cross-entropy loss.

**Generated Samples**

![DCGAN Generated Samples](images/DCGAN/samples_all_epochsv3.png)

### 2. Wasserstein GAN with Gradient Penalty (WGAN-GP)

WGAN-GP improves upon the original GAN objective by using the Wasserstein distance as its training objective and enforcing the Lipschitz constraint through a gradient penalty.

Implemented concepts:

- Wasserstein loss for the generator and critic.
- Gradient penalty to enforce the Lipschitz constraint.
- Multiple critic updates per generator update.
- Separate generator and critic optimization.

**Generated Samples**

![WGAN-GP Generated Samples](images/WGAN/WGANsamples_all_epochsv1.png)

## Training Results

### DCGAN

![DCGAN Training Loss](images/DCGAN/g_lossVS_lossEpochv3.png)

### WGAN-GP

![WGAN-GP Training Loss](images/WGAN/WGANEpochv1.png.png)

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- CUDA

## Key Learning Outcomes

- Understanding adversarial learning and minimax optimization.
- Implementing convolutional generator and discriminator architectures.
- Understanding the Wasserstein distance and its role in GAN training.
- Implementing gradient penalty and Lipschitz regularization.
- Investigating training dynamics and evaluating generated samples.

## Future Work

- Implement Conditional GANs (CGAN).
- Explore alternative GAN architectures and training objectives.
- Experiment with different datasets and hyperparameters.

---

**Implemented with PyTorch as part of my exploration of generative deep learning.**