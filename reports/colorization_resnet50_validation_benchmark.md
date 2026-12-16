# Evaluation and benchmarking (Phase 2)

## Image colorization

All systems used the same **val** split (800 images) and grayscale inputs. Lower MAE and MSE indicate smaller RGB errors in [0, 1]. Higher SSIM indicates greater structural similarity. Pooled PSNR converts overall MSE to dB. Mean image PSNR averages the individual dB scores. Higher is better for both. Lower ab RMSE indicates less chroma error. Delta E76 also includes lightness. A smaller colourfulness gap indicates closer colour strength.

| System | MAE | MSE | Pooled PSNR (dB) | Mean image PSNR (dB) | SSIM | ab RMSE | Delta E76 | Colourfulness gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 0.03651522 | 0.00431756 | 23.6476 | 25.2871 | 0.9302 | 14.1274 | 10.5292 | 14.5876 |
| V2 | 0.03639142 | 0.00436394 | 23.6012 | 25.3734 | 0.9298 | 14.1056 | 10.4776 | 16.0585 |
| V3 | 0.03774984 | 0.00448396 | 23.4834 | 25.1143 | 0.9237 | 14.3370 | 10.7914 | 16.4908 |
| V4 | 0.03421145 | 0.00408536 | 23.8877 | 25.8725 | 0.9459 | 14.0839 | 10.3666 | 14.8958 |
| baseline: grey | 0.04278351 | 0.00653253 | 21.8492 | 24.5770 | 0.9422 | 17.5224 | 13.1780 | 34.5613 |
| baseline: mean colour | 0.04554440 | 0.00607510 | 22.1645 | 24.3765 | 0.9416 | 17.0279 | 14.3580 | 30.1095 |
| baseline: colour by lightness | 0.04249197 | 0.00592575 | 22.2726 | 24.6232 | 0.9375 | 16.6541 | 13.2165 | 23.9749 |
| open-source: Zhang eccv16 | 0.06574494 | 0.00932894 | 20.3017 | 20.9281 | 0.9138 | 22.3118 | 19.4786 | 18.7075 |

- V4 reduced mean ab RMSE against baseline: grey by +3.438 (95% CI +2.965 to +3.860). It won on 70.8% of images. The paired difference was clear.
- V4 reduced mean ab RMSE against baseline: mean colour by +2.944 (95% CI +2.513 to +3.335). It won on 71.8% of images. The paired difference was clear.
- V4 reduced mean ab RMSE against baseline: colour by lightness by +2.570 (95% CI +2.128 to +2.951). It won on 69.4% of images. The paired difference was clear.

- Identical grey inputs (BT.601 luma, 224 padded) for every system.
- Padding is included in every metric for every system.
- V4 derives lightness from gray. V1 through V3 directly predict RGB.
- Zhang uses external ImageNet training and 256 px network inputs. Every system is scored against the same 224 px targets.

## Interpretation and sources

Rawan integrated the ResNet50 models with Rana’s CLI and Basmala’s evaluation and benchmarking code. V4 was already selected at epoch 12. It reduced RGB MAE by 20.04% relative to grayscale. It still misses bright plumage and sometimes assigns the wrong background hue.

The external reference uses [Zhang, Isola and Efros, *Colorful Image Colorization* (ECCV 2016)](https://richzhang.github.io/colorization/) and the [authors’ released implementation](https://github.com/richzhang/colorization/tree/4f6009ed1495b1300231ebeb41cc4015557ddef7). V4 scored 3.5860 dB higher on pooled PSNR on this validation split. Training data and preprocessing differed. Pixel agreement alone cannot establish which images people prefer.

See the [integration guide](../docs/rawan_resnet50_stage5_integration_results.md) for the split, baseline sampling, weight hashes, complete metrics and reproduction commands.

## Saved validation figures

The galleries show examples selected by V4’s scores. Each row includes grayscale input, predictions and the reference image. The examples illustrate specific outcomes and do not estimate their frequency.

### Metric comparison with 95% bootstrap intervals

![Metric comparison with 95% bootstrap intervals](figures/colorization_resnet50_stage5/colorization_metrics.png)

### Training and validation curves

![Training and validation curves](figures/colorization_resnet50_stage5/colorization_training_curves.png)

### V4 versus replicated grayscale

![V4 versus replicated grayscale](figures/colorization_resnet50_stage5/colorization_vs_grey.png)

### Lowest chroma error

![Lowest chroma error](figures/colorization_resnet50_stage5/colorization_gallery_best.png)

### Largest chroma error

![Largest chroma error](figures/colorization_resnet50_stage5/colorization_gallery_largest_ab_error.png)

### Washed-out colors

![Washed-out colors](figures/colorization_resnet50_stage5/colorization_gallery_washed_out.png)

### Wrong hue

![Wrong hue](figures/colorization_resnet50_stage5/colorization_gallery_wrong_hue.png)
