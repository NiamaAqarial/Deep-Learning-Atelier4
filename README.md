# Deep-Learning-Atelier4

## Lab 4 - Part 1: Autoencoders and Variational Autoencoders on MNIST

### Overview
This report presents the implementation and comparative analysis of two generative models: a standard Autoencoder (AE) and a Variational Autoencoder (VAE) trained on the MNIST handwritten digit dataset.

### Objectives
1. Implement and train an Autoencoder architecture
2. Implement and train a Variational Autoencoder architecture
3. Compare both models through loss analysis and visualizations
4. Visualize and analyze the latent space representations

### Architecture

#### Autoencoder (AE)
**Encoder:**
- Input: 784 (28×28 flattened image)
- Hidden layers: 784 → 512 → 256 → 128 → 32 (latent space)
- Activation: ReLU

**Decoder:**
- Latent space: 32 → 128 → 256 → 512 → 784
- Activation: ReLU (hidden layers), Sigmoid (output layer)

**Loss Function:** Mean Squared Error (MSE)

#### Variational Autoencoder (VAE)
**Encoder:**
- Input: 784 → 512 → 256
- Latent parameters: μ (mean) and log σ² (log variance)
- Latent dimension: 32

**Decoder:**
- Latent space: 32 → 256 → 512 → 784
- Activation: ReLU (hidden layers), Sigmoid (output layer)

**Loss Function:** Reconstruction Loss (BCE) + KL Divergence

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Latent Dimension | 32 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Batch Size | 128 |
| Epochs | 20 |
| Training Samples | 60,000 |
| Test Samples | 10,000 |

### Results

#### Training Loss Analysis
<img width="1489" height="490" alt="Loss_image" src="https://github.com/user-attachments/assets/69049eae-eb6e-4dc9-83f3-d69b526c7b58" />

##### 1. Overall Loss Comparison
- **AE Final Loss:** 6.0980
- **VAE Final Loss:** 100.1723

The Autoencoder achieved significantly lower absolute loss values compared to the VAE. However, this direct comparison is misleading because:
- AE uses MSE loss (measuring pixel-level reconstruction error)
- VAE uses BCE + KL divergence (measuring both reconstruction and distribution matching)

##### 2. Loss Convergence

**Autoencoder:**
- Started at 41.27 and rapidly decreased to 6.10
- Smooth, monotonic decrease throughout training
- Quick convergence in first 5 epochs (dropped by ~70%)
- Continued gradual improvement through epoch 20

**VAE:**
- Started at 179.71 (reconstruction: 171.73, KL: 7.98)
- Final loss: 100.17 (reconstruction: 80.26, KL: 19.92)
- Steeper initial drop in first 2-3 epochs
- More gradual convergence afterward

##### 3. VAE Components Analysis

**Reconstruction Loss:**
- Decreased from 171.73 to 80.26
- Similar convergence pattern to AE
- Represents how well the model reconstructs input images

**KL Divergence:**
- Increased from 7.98 to 19.92
- Stabilized around epoch 10 (~19.0)
- Indicates the latent space learned a more structured distribution
- The increase is expected: the model learns to match the prior distribution (standard normal)

#### Visual Analysis
<img width="1454" height="299" alt="Autoencoder" src="https://github.com/user-attachments/assets/6329a222-3e03-488a-8a25-637423ba13a4" />
<img width="1454" height="299" alt="vae" src="https://github.com/user-attachments/assets/dff22ebe-dcc9-44c1-80e9-edbdb5204b93" />

##### Reconstruction Quality
Both models demonstrate excellent reconstruction capabilities:
- **Sharp digit features** are preserved
- **Minimal blurriness** in reconstructions
- **High fidelity** to original images
- VAE reconstructions are slightly softer due to probabilistic sampling

##### Latent Space Visualization

**Autoencoder Latent Space:**
- Shows clear clustering of different digits
- Some overlap between similar digits (e.g., 4 and 9)
- Wider spread in the 2D projection
- Less structured overall distribution

**VAE Latent Space:**
- More compact and centered distribution
- Better separation between digit clusters
- Follows a more Gaussian-like distribution (as intended)
- Tighter grouping due to KL regularization
- More suitable for generating new samples

### Analysis & Conclusions

#### Key Findings

1. **Loss Behavior:**
   - AE focuses purely on reconstruction, achieving lower reconstruction error
   - VAE balances reconstruction with learning a structured latent distribution
   - VAE's increasing KL divergence indicates successful regularization

2. **Reconstruction Quality:**
   - Both models produce high-quality reconstructions
   - AE reconstructions are slightly sharper (no sampling noise)
   - VAE reconstructions are more suitable for generation tasks

3. **Latent Space Structure:**
   - **AE:** Learns an implicit encoding without constraints, resulting in scattered representations
   - **VAE:** Enforces a structured (Gaussian) prior, creating a continuous and organized latent space
   - VAE's latent space is more interpretable and better for interpolation
<img width="806" height="701" alt="Autoencoder_latent_space" src="https://github.com/user-attachments/assets/70fd7c1d-92e1-4e54-a4ad-f38db8b1fae9" />
<img width="797" height="701" alt="vae_latent_space" src="https://github.com/user-attachments/assets/534cba37-e927-4f9e-9116-1259a593414e" />


4. **Trade-offs:**
   - **AE Advantages:** Simpler architecture, faster training, better reconstruction
   - **VAE Advantages:** Generative capabilities, structured latent space, better interpolation
   - **AE Limitations:** Cannot generate new samples reliably, less organized latent space
   - **VAE Limitations:** Slightly blurrier reconstructions, more complex loss function

#### Use Case Recommendations

**Choose Autoencoder when:**
- Primary goal is dimensionality reduction
- Need maximum reconstruction accuracy
- Don't require generative capabilities
- Working with limited computational resources

**Choose VAE when:**
- Need to generate new samples
- Require smooth interpolation between samples
- Want interpretable latent representations
- Building generative applications

### Lessons Learned

1. **Model Architecture:** Both shallow MLPs can effectively learn meaningful representations of MNIST digits
2. **Regularization Impact:** KL divergence in VAE creates a structured latent space at the cost of slight reconstruction quality
3. **Loss Function Design:** The choice of loss function fundamentally shapes model behavior
4. **Visualization Importance:** 2D latent space plots clearly reveal the structural differences between models
5. **Generative Capability:** VAE's probabilistic framework makes it inherently more suitable for generation tasks

### Implementation Details

**Framework:** PyTorch
**Device:** CPU
**Training Time:** ~10-15 minutes for 20 epochs
**Code Structure:** Modular design with separate encoder/decoder components


## Lab 4 - Part 2: Generative Adversarial Networks (GANs)

### Project Information

**Course:** Deep Learning  
**Professor:** Pr. ELAACHAK LOTFI  
**Institution:** Université Abdelmalek Essaadi - Faculté des Sciences et Techniques de Tanger  
**Master:** MBD (Master Big Data)  
**Dataset:** [Abstract Art Gallery](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery)

---

### Objective

The main objective of this lab is to implement a Generative Adversarial Network (GAN) using PyTorch to generate synthetic abstract art images. This involves understanding the adversarial training process, implementing generator and discriminator architectures, and evaluating the quality of generated images.

---

### Architecture Overview

#### Generator Architecture
The generator transforms random noise vectors into realistic abstract art images through transposed convolutions:

```
Input: Random noise vector (100-dimensional)
↓
ConvTranspose2d (100 → 512) + BatchNorm + ReLU  [4×4]
↓
ConvTranspose2d (512 → 256) + BatchNorm + ReLU  [8×8]
↓
ConvTranspose2d (256 → 128) + BatchNorm + ReLU  [16×16]
↓
ConvTranspose2d (128 → 64) + BatchNorm + ReLU   [32×32]
↓
ConvTranspose2d (64 → 3) + Tanh                  [64×64×3]
↓
Output: RGB Image (64×64×3)
```

**Key Features:**
- **Latent dimension:** 100
- **Activation:** ReLU for hidden layers, Tanh for output
- **Normalization:** Batch Normalization for training stability
- **Total parameters:** ~6.7M

#### Discriminator Architecture
The discriminator classifies images as real or fake through convolutional layers:

```
Input: RGB Image (64×64×3)
↓
Conv2d (3 → 64) + LeakyReLU                     [32×32]
↓
Conv2d (64 → 128) + BatchNorm + LeakyReLU       [16×16]
↓
Conv2d (128 → 256) + BatchNorm + LeakyReLU      [8×8]
↓
Conv2d (256 → 512) + BatchNorm + LeakyReLU      [4×4]
↓
Conv2d (512 → 1) + Sigmoid                       [1×1]
↓
Output: Probability (Real or Fake)
```

**Key Features:**
- **Activation:** LeakyReLU (slope=0.2) to prevent dying neurons
- **Normalization:** Batch Normalization
- **Output:** Single probability value via Sigmoid
- **Total parameters:** ~2.8M

---

### Implementation Details

#### 1. Data Preparation
- **Dataset:** Abstract Art Gallery
- **Image size:** 64×64 pixels (resized)
- **Normalization:** [0, 1] → [-1, 1] for stable training
- **Train/Test split:** 80/20
- **Data format:** RGB color images

#### 2. Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 64 |
| Learning Rate | 0.0002 |
| Optimizer | Adam (β₁=0.5, β₂=0.999) |
| Loss Function | Binary Cross-Entropy |
| Epochs | 100 |
| Latent Dimension | 100 |
| Weight Initialization | Normal (μ=0, σ=0.02) |

#### 3. Training Process
1. **Discriminator Training:**
   - Train on real images with label = 1
   - Train on fake images with label = 0
   - Backpropagate combined loss

2. **Generator Training:**
   - Generate fake images from random noise
   - Try to fool discriminator (label = 1)
   - Backpropagate generator loss

---

### Results and Analysis

#### Training Loss Evolution

<img width="989" height="490" alt="Loss" src="https://github.com/user-attachments/assets/f19c4c61-c73e-413d-8251-6eb00f583906" />

**Observations:**
- **Discriminator Loss:** Stabilized around **0.2-0.5** after 50 epochs
- **Generator Loss:** Maintained around **4.5-6.0** throughout training
- The discriminator became quite strong (low loss), indicating it effectively learned to distinguish real from fake images
- Generator loss remained relatively high, showing the challenging nature of generating abstract art

#### Loss Trajectory Over 100 Epochs

| Epoch | Discriminator Loss | Generator Loss |
|-------|-------------------|----------------|
| 1 | 0.2561 | 6.0989 |
| 10 | 0.3892 | 5.1666 |
| 20 | 0.4645 | 5.0919 |
| 30 | 0.4381 | 4.0566 |
| 40 | 0.4310 | 4.6115 |
| 50 | 0.5741 | 4.8897 |
| 60 | 0.3492 | 4.5642 |
| 70 | 0.4136 | 5.1158 |
| 80 | 0.3385 | 5.2816 |
| 90 | 0.1759 | 5.8956 |
| 100 | 0.1904 | 5.6318 |

---

### Generated Images Quality Assessment

#### Original vs Generated Images

**Original Abstract Art Images:**
![Original Images](image3)

**GAN Generated Abstract Art Images:**
![Generated Images](image1)

#### Quality Comparison

| Aspect | Original Images | Generated Images |
|--------|----------------|------------------|
| **Color Palette** | Rich, diverse colors | Similar color schemes captured |
| **Texture** | Complex, detailed textures | Softer, blended textures |
| **Composition** | Varied abstract patterns | Abstract patterns with some blur |
| **Sharpness** | High detail | Moderate detail, some smoothing |
| **Style Consistency** | Diverse artistic styles | Consistent abstract style |
| **Artifacts** | None | Some checkerboard patterns |

---

### Conclusions

#### 1. Training Dynamics Analysis

**Discriminator Performance:**
- The discriminator achieved very low loss (0.19-0.57), indicating it became highly effective at distinguishing real from fake images
- This suggests the discriminator learned robust features of abstract art
- Low discriminator loss can indicate potential training imbalance

**Generator Performance:**
- Generator loss remained elevated (4.0-6.0), showing the difficulty of fooling a strong discriminator
- Despite high loss, the generator produced visually coherent abstract patterns
- The generator successfully learned color distributions and basic abstract compositions

#### 2. Generated Image Quality

**Strengths:**
- Successfully captures the abstract art style
- Generates diverse color combinations similar to training data
- Creates coherent spatial patterns and compositions
- No mode collapse observed (variety in outputs)
- Images are visually plausible as abstract art

**Limitations:**
- Less fine detail compared to original images
- Some smoothing/blurring in textures
- Occasional checkerboard artifacts (transposed convolution artifact)
- Lower sharpness and definition
- Generator loss suggests room for improvement

#### 3. Training Observations

**Stability:**
- Training remained stable throughout 100 epochs
- No signs of mode collapse
- Losses converged without oscillation after initial epochs

**Balance Issues:**
- Discriminator became stronger than ideal (loss too low)
- Could benefit from:
  - Lower discriminator learning rate
  - More generator training iterations per batch
  - Gradient penalty or spectral normalization

#### 4. Hyperparameter Impact

**Successful Choices:**
- Batch size of 64 provided stable gradients
- Adam optimizer with β₁=0.5 worked well for GANs
- Learning rate of 0.0002 prevented instability
- Latent dimension of 100 offered sufficient expressiveness

**Potential Improvements:**
- Increase epochs to 200-300 for better quality
- Experiment with progressive growing
- Try Wasserstein GAN loss for better convergence
- Apply gradient penalty for more balanced training

#### 5. Comparison with Original Dataset

The generated images successfully learned:
- **Color schemes:** Yellows, blues, reds, greens present in training data
- **Abstract patterns:** Blended, painterly effects
- **Spatial organization:** Distributed color regions

Areas where originals excel:
- **Detail richness:** Original images have more intricate details
- **Texture variety:** More diverse textural elements in real art
- **Edge definition:** Sharper transitions and boundaries

---

### Key Learnings

#### Technical Insights

1. **GAN Architecture Design:**
   - Transposed convolutions can create checkerboard artifacts
   - Batch normalization is crucial for training stability
   - LeakyReLU prevents discriminator from becoming too confident

2. **Adversarial Training:**
   - Balancing generator and discriminator is challenging
   - Discriminator can become too strong, making generator training difficult
   - Loss values don't always correlate with visual quality

3. **Generative Modeling:**
   - GANs can learn complex distributions (abstract art styles)
   - Random latent vectors encode diverse visual features
   - Quality improves with longer training and larger datasets

#### Practical Lessons

1. **Data Preprocessing:**
   - Normalizing to [-1, 1] with Tanh output works well
   - Consistent image sizing (64×64) simplifies architecture
   - Train/test split helps evaluate generalization

2. **Training Strategies:**
   - Monitor both losses to detect training issues
   - Fixed noise vectors help track generation progress
   - Periodic visual inspection is essential (losses can be misleading)

3. **Evaluation:**
   - Qualitative assessment (visual inspection) is as important as loss metrics
   - Comparing with original data reveals what was learned
   - Diversity of outputs indicates good generalization

---

### Future Improvements

#### Short-term Enhancements
1. **Architecture:**
   - Replace transposed convolutions with upsampling + convolution to reduce artifacts
   - Add self-attention layers for better global consistency
   - Implement progressive growing for higher resolution

2. **Training:**
   - Increase epochs to 200-300
   - Adjust learning rates (lower for discriminator)
   - Add gradient penalty (WGAN-GP)

3. **Evaluation:**
   - Calculate Inception Score (IS) or Fréchet Inception Distance (FID)
   - Implement interpolation in latent space
   - Generate style-conditioned outputs

#### Long-term Goals
1. **StyleGAN2 Architecture:**
   - Adaptive instance normalization for better control
   - Style mixing for diverse outputs
   - Higher resolution (256×256 or 512×512)

2. **Advanced Techniques:**
   - Conditional GAN for specific art styles
   - Feature matching loss for better training
   - Spectral normalization for Lipschitz continuity

3. **Applications:**
   - Interactive art generation tool
   - Style transfer between abstract art styles
   - Augmentation for art datasets

---

### Synthesis

This lab provided hands-on experience with Generative Adversarial Networks, one of the most powerful techniques in generative AI. Through implementing both generator and discriminator networks from scratch, I gained deep insights into:

- **Adversarial training dynamics:** Understanding the min-max game between generator and discriminator
- **Deep convolutional architectures:** Designing networks for image generation and classification
- **Training instabilities:** Recognizing and addressing common GAN training challenges
- **PyTorch framework:** Practical experience with modern deep learning tools
- **Evaluation techniques:** Assessing generative model quality beyond loss metrics

The generated abstract art images demonstrate that GANs can successfully learn complex visual distributions, though achieving high-quality results requires careful architecture design, hyperparameter tuning, and extended training. This project reinforced the importance of balancing theoretical understanding with practical experimentation in deep learning.

---

### Technologies Used

- **Python 3.8+**
- **PyTorch 2.0+** - Deep learning framework
- **NumPy** - Numerical computations
- **Matplotlib** - Visualization
- **PIL (Pillow)** - Image processing
- **scikit-learn** - Train/test splitting
- **tqdm** - Progress bars


---

### How to Run

1. **Install dependencies:**
```bash
pip install torch torchvision numpy matplotlib pillow scikit-learn tqdm
```

2. **Download dataset:**
   - Download [Abstract Art Gallery](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery) from Kaggle
   - Extract to `Abstract_gallery/` directory

3. **Run training:**
```bash
jupyter notebook Atelier4_2.ipynb
```

4. **View results:**
   - Loss plots will display during training
   - Generated images will be shown after training completes

<img width="1489" height="501" alt="original" src="https://github.com/user-attachments/assets/6856bd52-168d-4784-96cc-793d8d031d73" />

<img width="1489" height="501" alt="GAN_generated" src="https://github.com/user-attachments/assets/530e891a-1c70-4606-9663-4e69c63b2415" />

<img width="1030" height="788" alt="additional_samples" src="https://github.com/user-attachments/assets/35849362-19a6-46f5-838e-4dc735a3b40b" />



