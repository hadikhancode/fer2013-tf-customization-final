# Final Report: Custom Components for On-Device Facial Expression Recognition (FER-2013)

Hadi Khan, DSCI 419 Deep Learning

## 1. Design Choices and Hyperparameters

**Data.** I used FER-2013's official train and test folders. I then stratified 10% of the training images into a validation set, keeping the class proportions the same (25,838 train / 2,871 validation / 7,178 test). The validation set was used for every decision during training, such as early stopping and choosing the best model, so the test set was only used once at the end and its score stays an honest estimate. Pixels are converted from 0–255 to 0–1, then shifted to mean 0 and standard deviation 1 using stats from the training set alone (mean 0.508, std 0.255), so no information from the validation or test sets leaks into training.

For augmentation, I used random horizontal flips, small rotations, zoom and contrast changes (each around 10%), only on the training images. These are safe for faces because a mirrored or slightly tilted face still shows the same emotion, and real photos vary in exactly these ways. I kept a baseline pipeline with no augmentation to measure the effect.

**Activations.** I implemented Swish (x · sigmoid(βx)), with an optional learnable β = exp(log β), and HardSwish, which is a cheaper piecewise version with no exponential. That makes it a better fit for on-device use. HardSwish has a hand-written backward pass using `@tf.custom_gradient`, and I checked it against `tf.test.compute_gradient` on float64 inputs away from the kinks at ±3. The max error was 7.5e-14.

**Layers.** ResidualConv computes x + α · Dropout(BN(Act(Conv(x)))), where α = exp(log α) is learnable and always positive, with He-normal initialization. SqueezeExcite2D (r = 16) uses global pooling to reweight channels. Both work under mixed precision and can be saved and reloaded.

**Losses and metrics.** I wrote label smoothing cross-entropy (ε = 0.1) and softmax focal loss (γ = 2), both on logits for numerical stability. My unit tests confirm both reduce to normal cross-entropy at ε = 0 and γ = 0, and that label smoothing matches Keras's built-in version. For metrics, I used a streaming macro-F1 over the 7 classes (checked against sklearn) and top-1/top-5 accuracy.

**Models.**
- The baseline CNN has four stages of Conv → BN → ReLU (twice) → MaxPool, with 32/64/128/256 filters, then global average pooling, dropout and Dense(7). That's about 1.18M parameters.
- The augmented CNN is the same network trained with augmentation.
- CustomNet replaces the second conv in each stage with ResidualConv + SE. It has 1.19M parameters, less than 1% more than the plain version, so the layer ablation is a fair comparison.
- For transfer learning, I used MobileNetV2 with ImageNet weights, first frozen and then with the top 30 layers fine-tuned.

**Training.** Every run used the same seed (42), data split and optimizer:
- AdamW (learning rate 3e-3, weight decay 1e-4) with cosine decay and clipnorm 1.0.
- Batch size 64 and up to 30 epochs, with early stopping on validation macro-F1.
- MobileNetV2 got 5 frozen epochs at 1e-3, then 5 fine-tuning epochs at 1e-4.
- Everything was trained with mixed precision on a Colab T4 GPU.

## 2. Ablation Results

**Main models** (selected by validation macro-F1; test reported for reference):

| Model | Params | Val macro-F1 | Test macro-F1 | Test acc | Test top-5 | Latency |
|---|---|---|---|---|---|---|
| Baseline CNN (no aug) | 1.18M | 0.6263 | 0.6214 | 0.6358 | 0.9804 | 2.23 ms |
| Augmented CNN | 1.18M | 0.6017 | 0.6121 | 0.6509 | 0.9889 | 2.30 ms |
| CustomNet (Swish + ResConv/SE) | 1.19M | 0.6154 | 0.6172 | 0.6521 | 0.9894 | 3.99 ms |
| MobileNetV2, frozen | 2.27M | 0.3717 | 0.3737 | 0.4603 | 0.9583 | 7.24 ms |
| MobileNetV2, fine-tuned | 2.27M | 0.5096 | 0.5093 | 0.5861 | 0.9827 | 7.94 ms |

**Ablations** (all with augmentation, same seed, data and optimizer):

| Ablation | Variant | Val macro-F1 | Test macro-F1 | Test acc | Latency |
|---|---|---|---|---|---|
| Activation | ReLU | 0.6148 | 0.6272 | 0.6573 | 3.21 ms |
| | Swish | 0.6154 | 0.6172 | 0.6521 | 3.99 ms |
| | HardSwish | 0.6048 | 0.6224 | 0.6571 | 3.59 ms |
| Loss | Cross-entropy | 0.6154 | 0.6172 | 0.6521 | 3.99 ms |
| | Label smoothing (ε=0.1) | 0.6076 | 0.6220 | 0.6609 | 2.95 ms |
| | Focal (γ=2) | 0.6041 | 0.5998 | 0.6395 | 3.23 ms |
| Layer | Without ResConv + SE | 0.6223 | 0.6001 | 0.6438 | 2.17 ms |
| | With ResConv + SE | 0.6154 | 0.6172 | 0.6521 | 3.99 ms |

**Takeaways.**
- **Augmentation made the biggest difference.** Without it, the baseline memorized the training set: training macro-F1 hit 0.998 while validation loss climbed from 1.06 to about 2.9. With augmentation, validation loss stayed around 0.97 and test accuracy went up by about 1.5 points. The baseline's macro-F1 is still slightly higher, but its high validation loss means it's very confident even when it's wrong, which is a problem for an assistive app.
- **The custom components all landed within about 0.02 macro-F1 of each other,** which is too close to call from one seed. In the layer and activation ablations, validation and test even disagree on which variant is better, which tells me these differences are mostly run-to-run noise rather than real gains.
- **Label smoothing gave the best test accuracy (0.661).** That makes sense, since FER-2013 has a lot of noisy labels and label smoothing keeps the model from being overconfident.
- **Focal loss was slightly worse.** Focusing on hard examples hurt the common classes more than it helped the rare ones.
- **HardSwish matched Swish within noise and ran about 10% faster** (3.59 vs 3.99 ms), which is exactly why it exists.
- **ResConv + SE added under 1% more parameters but made inference much slower** (2.17 → 3.99 ms). The extra small operations (pooling, gating, scaling) each add overhead at batch size 1.
- **MobileNetV2 did the worst** (0.51 test macro-F1 after fine-tuning, up from 0.37 frozen) and was the slowest. ImageNet features don't transfer well to upscaled 48×48 grayscale faces, and with only 5 + 5 epochs it was still improving when it stopped.

Latency was measured one image at a time on the T4 GPU, so CPU numbers on a real device would be different. The `.keras` file sizes (about 24 MB) include the optimizer state; the weights alone are about 4.7 MB.

## 3. Error Analysis

Per-class results for the validation-selected model (baseline CNN) on the test set:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.556 | 0.562 | 0.559 | 958 |
| disgust | 0.760 | 0.514 | 0.613 | 111 |
| fear | 0.490 | 0.465 | 0.477 | 1,024 |
| happy | 0.829 | 0.829 | 0.829 | 1,774 |
| neutral | 0.572 | 0.583 | 0.578 | 1,233 |
| sad | 0.502 | 0.520 | 0.511 | 1,247 |
| surprise | 0.780 | 0.788 | 0.784 | 831 |

- **Happy and surprise are the easiest** (0.83 and 0.78 F1). They have obvious features, like a smile or raised eyebrows and an open mouth.
- **Sad is involved in all five of the most common errors:** sad → neutral (215), neutral → sad (209), fear → sad (191), sad → fear (167) and angry → sad (149). These faces all have a lowered brow and a closed mouth, and at 48×48 the small differences around the eyes and mouth are hard to tell apart. A lot of these images are hard for people to label too.
- **Fear is the weakest class** (0.48 F1), mostly confused with sad.
- **Disgust is precise but gets missed.** It has the fewest training images (392), but when the model predicts disgust it's right 76% of the time. It only catches about half of the disgust faces, though, because the rest get labeled as angry, which looks similar.

## 4. Recommendation

- **By the selection rule, the baseline CNN wins.** It has the highest validation macro-F1 (0.6263), but it's heavily overfit and overconfident.
- **The on-device rule** (fastest model within 0.01 of the best validation score) picks the **augmented Swish CNN without ResConv + SE**: 0.622 validation macro-F1, 2.17 ms per image (the fastest model I trained) and 1.18M parameters.
- **I would deploy an augmented model over the baseline,** because it generalizes much better (validation loss about 0.97 vs 2.9) at the same speed. The plain Swish CNN is the best size and speed choice, and label smoothing is an easy change that gave the best test accuracy.
- **I'd want more seeds before trusting any ranking** between the models in the 0.60–0.63 range.

## 5. Next Steps

- **Run 3–5 seeds per configuration** to see which components actually help.
- **Use class weights or oversampling for disgust** to raise its recall.
- **Train MobileNetV2 longer,** or use a backbone pretrained on faces instead of ImageNet.
- **Quantize the model to int8 with TFLite and measure CPU latency.** HardSwish was designed to quantize well, so it's the better choice for the final on-device model.
