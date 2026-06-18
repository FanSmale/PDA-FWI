# PDA-FWI: Progressive Domain Adaptation for Deep Learning Full Waveform Inversion

## Abstract
Deep learning full waveform inversion (DL-FWI) enables efficient end-to-end velocity model inference while reducing dependence on initial models. PDA-FWI is a progressive domain adaptation framework designed to transfer a DL-FWI model from a labeled source domain to an unlabeled target domain with different geological characteristics. The method constructs a series of intermediate-domain datasets to gradually bridge the distribution gap between source and target domains. By combining physics-based forward modeling with data-driven prediction, PDA-FWI refines the inversion model step by step. In addition, a velocity model enhancement module is introduced to improve the fidelity of intermediate-domain data and stabilize the adaptation process. The framework is validated on the OpenFWI to Marmousi II transfer setting and is intended for robust cross-domain subsurface imaging research.

## >> Folder: (root directory)

### param_config.py
Stores important global parameters used by the project.

### path_config.py
Defines runtime paths used by the program.
Please modify the related path variables according to your local environment before running experiments.

### train_pretrain.py
Main entry for source-domain pretraining of the DL-FWI backbone model.
The generated checkpoints are stored in the corresponding run directory.

### train_enhance.py
Main entry for training the velocity model enhancement module.
This script uses the pretrained inversion model together with paired source-domain data.

### model_train.py
Main program for progressive domain adaptation.
It loads the pretrained inversion model and EnhanceNet, builds intermediate-domain datasets with forward modeling, and performs iterative adaptation.

### train_pda.py
A lightweight entry script that calls `model_train.py`.

### model_test.py
Main program for offline evaluation on paired target-domain data.
It reports the evaluation metrics and can optionally save prediction results.

### evaluate.py
Utility entry for evaluation-related workflows.

### requirements.txt
Lists the Python dependencies required by the PDA-FWI implementation.

## >> Folder: func
Stores utility functions and the core implementation modules.

### datasets_reader.py
Provides dataset readers for paired seismic and velocity model data.

### checkpoint.py
Contains checkpoint loading and saving helpers.

### pretrain.py
Implements source-domain pretraining logic.

### enhance.py
Implements training logic for the velocity model enhancement module.

### pda.py
Implements the progressive domain adaptation pipeline.

### forward_simulator.py
Provides physics-based forward modeling utilities used to synthesize intermediate-domain seismic data.

### evaluate.py
Contains evaluation logic and metric computation.

### utils.py
Provides common helper functions such as seed setup and device selection.

## >> Folder: net
Stores network architectures and model-related components.

### ConvNeXtFWI.py
Defines the [ConvNeXt-based DL-FWI backbone](https://www.kaggle.com/code/brendanartley/convnext-full-resolution-baseline) used for velocity inversion.

### EnhanceNet.py
Defines the enhancement network for refining predicted velocity models.

### losses.py
Contains loss functions used during training.

## >> Folder: results
Stores intermediate and final experiment results.

## >> Folder: runs / models
Stores pretrained models, enhancement checkpoints, and PDA adaptation checkpoints generated during experiments.

## Data organization
The training and evaluation scripts expect seismic data and velocity models to be organized as paired datasets under source or target roots. For example, evaluation data should contain `seismic/` and `vmodel/` subdirectories, while PDA adaptation uses seismic-only target-domain input for iterative pseudo-label generation.

## Typical workflow
1. Pretrain the inversion backbone on labeled source-domain data.
2. Train the velocity enhancement module using the pretrained backbone.
3. Run progressive domain adaptation on target-domain seismic data without labels.
4. Evaluate the adapted model on paired target-domain benchmark data.

## Notes
- This project focuses on cross-domain DL-FWI from source to target geological settings.
- The PDA-FWI framework is based on progressive intermediate-domain construction rather than direct one-step fine-tuning.
- The enhancement module is an important component for stable convergence during adaptation.
