Welcome to the gt-fraktur wiki!

# Training with gt-fraktur

The images which are needed for the training are not part of this repository.
Get the ZIP files with the required images from UB Tübingen:

```
wget -m -np http://idb.ub.uni-tuebingen.de/OCR-BW/GTDEFraktur/19C1800-1920/
```

Then unpack the ZIP files and copy the extracted image files to their corresponding PAGE files.

All training was run on the current stable version ("bullseye") of Debian GNU Linux.

## Training with Calamari

### Installation of Calamari

Calamari must be installed from the GitHub sources and requires a patch to allow newer versions of TensorFlow.
Those newer versions are needed to support Python 3.9.

### Training process

A first try did not work:

```
find * -name "*.tif" >list.files
# Either ...
time calamari-cross-fold-train --best_models_dir frak-ubtue --device.gpus 0 --trainer.random_seed 0 --train PageXML --train.images list.files
# ... or
for i in 1 2 3 4; do (nohup time calamari-cross-fold-train --best_models_dir frak-ubtue --device.gpus 0 --trainer.random_seed 0 --single_fold $i --train.images list.files | tee train-$i.log); done
```

Nor did training with all PAGE files work:

```
calamari-train --trainer.random_seed 0 --train PageXML --train.images list.files
```

Training works with `zpk_1838_01/zpk_1838_01/page/zpk_1838_01_0033.tif` removed from the list of files.

```
calamari-train --device.gpus 0 --trainer.gen SplitTrain --trainer.gen.validation_split_ratio=0.1 --trainer.random_seed 0 --train PageXML --train.images list.files
```

## Training with Kraken

### Installation of Kraken

```
# Create a virtual Python environment.
python3 -m venv venv
# Activate the virtual Python environment.
source venv/bin/activate
# Install kraken.
pip install kraken
# RTX A5000 needs a very recent version of torch.
pip install --pre --upgrade -f https://download.pytorch.org/whl/nightly/cu113/torch_nightly.html torchvision torch
```

### Training process

Training was done with the PAGE files from this repository.
The image files had to be copied to their corresponding PAGE files for this training.
All ground truth data was split automatically into a training set (90 % of the data) and a validation set (10 % of the data).

After 40 epochs and about 11:20 h of training (17 minutes per epoch) on an OCR server with an AMD EPYC 7413 24-core processor and a GPU (NVIDIA RTX A5000) the best model achieved a recognition rate of 0.9853 (CER 1.47 %). The training stopped after 60 epochs, the best model from epoch 51 has CER 1.44 %.

```
(venv) stweil@ocr-02:~/src/github/ubtue/gt-fraktur$ source ~/src/github/OCR-D/ocrd_all/venv/bin/activate
(venv) stweil@ocr-02:~/src/github/ubtue/gt-fraktur$ find * -name "*xml"|grep page >list.train
(venv) stweil@ocr-02:~/src/github/ubtue/gt-fraktur$ time nice ketos train -f page -t list.train -o frak-ubtue -d cuda:0 --preload --threads 24 --lag 20 -r 0.0001 -B 1 -w 0 -s '[1,12
0,0,1 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 S1(1x0)1,3 Lbx200 Do0.1,2 Lbx200 Do.1,2 Lbx200 Do]'
WARNING:root:Torch version 1.11.0.dev20211217+cu113 has not been tested with coremltools. You may run into unexpected errors. Torch 1.9.1 is the most recent version that has been tested.
Building training set  [###---------------------------------]  1255/13152  00:09:31[62.0356] Text line "" is empty after transformations 
[62.0358] Text line "" is empty after transformations 
[62.0359] Text line "" is empty after transformations 
[62.0359] Text line "" is empty after transformations 
[62.0360] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1260/13152  00:09:31[62.1210] Text line "" is empty after transformations 
[62.1212] Text line "" is empty after transformations 
[62.1213] Text line "" is empty after transformations 
[62.1214] Text line "" is empty after transformations 
[62.1214] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1266/13152  00:09:31[62.2984] Text line "" is empty after transformations 
[62.2987] Text line "" is empty after transformations 
[62.2989] Text line "" is empty after transformations 
[62.2991] Text line "" is empty after transformations 
[62.2992] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1290/13152  00:09:30[62.4898] Text line "" is empty after transformations 
[62.4899] Text line "" is empty after transformations 
[62.4900] Text line "" is empty after transformations 
[62.4901] Text line "" is empty after transformations 
[62.4901] Text line "" is empty after transformations 
[62.5341] Text line "" is empty after transformations 
[62.5343] Text line "" is empty after transformations 
[62.5343] Text line "" is empty after transformations 
[62.5344] Text line "" is empty after transformations 
[62.5344] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1298/13152  00:09:28[62.6050] Text line "" is empty after transformations 
[62.6052] Text line "" is empty after transformations 
[62.6052] Text line "" is empty after transformations 
[62.6053] Text line "" is empty after transformations 
[62.6053] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1315/13152  00:09:27[62.7303] Text line "" is empty after transformations 
[62.7305] Text line "" is empty after transformations 
[62.7305] Text line "" is empty after transformations 
[62.7306] Text line "" is empty after transformations 
[62.7306] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1326/13152  00:09:26[62.9710] Text line "" is empty after transformations 
[62.9711] Text line "" is empty after transformations 
[62.9711] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1335/13152  00:09:26[63.1847] Text line "" is empty after transformations 
[63.1849] Text line "" is empty after transformations 
[63.1850] Text line "" is empty after transformations 
[63.1850] Text line "" is empty after transformations 
[63.1851] Text line "" is empty after transformations 
Building training set  [###---------------------------------]  1365/13152  00:09:21[63.8355] Text line "" is empty after transformations 
[63.8357] Text line "" is empty after transformations 
Building training set  [##################------------------]  6605/13152  00:05:02[307.1078] No boundary given for line 
[307.2096] No boundary given for line 
Building training set  [###############################-----]  11466/13152  00:01:36[657.9083] Text line "" is empty after transformations 
Building training set  [####################################]  13152/13152          
Building validation set  [####################################]  1505/1505          [892.9107] alphabet mismatch: chars in training set only: {'ε', 'ἱ', 'ό', 'α', 'ᵒ', 'ζ', 'ὴ', 'Y', '»', 'υ', 'ῖ', 'ἰ', 'μ', '⁄', '⁹', 'Γ', '‛', '¬', 'π', '–', 'Ü', 'τ', 'θ', '†', 'ὸ', 'δ', 'ù', '⁷', 'ἷ', 'ר', 'β', '«', '⁵', 'ἡ', '§', '•', 'ἄ', '³', 'ὐ', '=', 'ὁ', 'ἐ', '₇', 'ἴ', '̓', 'ς', 'λ', 'ש', 'ή', 'א', 'י', '□', 'έ', 'ω', 'ο', 'î', 'ώ', '¾', 'ξ', 'ï', 'ô', 'ὲ', '⁶', 'η', 'κ', 'γ', 'ὥ', 'ê', 'ἦ', '₂', 'ὺ', 'ב', 'â', 'ἢ', 'č', 'ὤ', 'œ', 'æ', 'ῃ', '̔', 'ἀ', 'ῦ', 'ʳ', 'ύ', 'χ', 'Ä', 'ῶ', '/', 'Χ', 'ά', 'ρ', '°', 'σ', 'ὶ', 'ת', 'ι', 'ί', '⁸', 'ë', 'Ö', 'ὰ', 'ל', '"', 'ͅ', 'φ'} (not included in accuracy test during training) 
[892.9109] alphabet mismatch: chars in validation set only: {'á', '₅', 'ó'} (not trained) 
Initializing model ✓
stage 1/∞  [####################################]  13104/13104          Accuracy report (1) 0.8991 80401 8109
stage 2/∞  [####################################]  13104/13104          Accuracy report (2) 0.9537 80401 3722
stage 3/∞  [####################################]  13104/13104          Accuracy report (3) 0.9665 80401 2694
stage 4/∞  [####################################]  13104/13104          Accuracy report (4) 0.9724 80401 2221
stage 5/∞  [####################################]  13104/13104          Accuracy report (5) 0.9766 80401 1882
stage 6/∞  [####################################]  13104/13104          Accuracy report (6) 0.9774 80401 1819
stage 7/∞  [####################################]  13104/13104          Accuracy report (7) 0.9787 80401 1709
stage 8/∞  [####################################]  13104/13104          Accuracy report (8) 0.9799 80401 1620
stage 9/∞  [####################################]  13104/13104          Accuracy report (9) 0.9809 80401 1538
stage 10/∞  [####################################]  13104/13104          Accuracy report (10) 0.9823 80401 1420
stage 11/∞  [####################################]  13104/13104          Accuracy report (11) 0.9820 80401 1446
stage 12/∞  [####################################]  13104/13104          Accuracy report (12) 0.9829 80401 1374
stage 13/∞  [####################################]  13104/13104          Accuracy report (13) 0.9824 80401 1414
stage 14/∞  [####################################]  13104/13104          Accuracy report (14) 0.9836 80401 1319
stage 15/∞  [####################################]  13104/13104          Accuracy report (15) 0.9834 80401 1333
stage 16/∞  [####################################]  13104/13104          Accuracy report (16) 0.9834 80401 1332
stage 17/∞  [####################################]  13104/13104          Accuracy report (17) 0.9832 80401 1348
stage 18/∞  [####################################]  13104/13104          Accuracy report (18) 0.9833 80401 1339
stage 19/∞  [####################################]  13104/13104          Accuracy report (19) 0.9844 80401 1255
stage 20/∞  [####################################]  13104/13104          Accuracy report (20) 0.9832 80401 1352
stage 21/∞  [####################################]  13104/13104          Accuracy report (21) 0.9840 80401 1287
stage 22/∞  [####################################]  13104/13104          Accuracy report (22) 0.9839 80401 1296
stage 23/∞  [####################################]  13104/13104          Accuracy report (23) 0.9841 80401 1279
stage 24/∞  [####################################]  13104/13104          Accuracy report (24) 0.9845 80401 1249
stage 25/∞  [####################################]  13104/13104          Accuracy report (25) 0.9846 80401 1241
stage 26/∞  [####################################]  13104/13104          Accuracy report (26) 0.9846 80401 1236
stage 27/∞  [####################################]  13104/13104          Accuracy report (27) 0.9844 80401 1258
stage 28/∞  [####################################]  13104/13104          Accuracy report (28) 0.9848 80401 1224
stage 29/∞  [####################################]  13104/13104          Accuracy report (29) 0.9842 80401 1270
stage 30/∞  [####################################]  13104/13104          Accuracy report (30) 0.9846 80401 1235
stage 31/∞  [####################################]  13104/13104          Accuracy report (31) 0.9838 80401 1300
stage 32/∞  [####################################]  13104/13104          Accuracy report (32) 0.9846 80401 1239
stage 33/∞  [####################################]  13104/13104          Accuracy report (33) 0.9846 80401 1236
stage 34/∞  [####################################]  13104/13104          Accuracy report (34) 0.9842 80401 1268
stage 35/∞  [####################################]  13104/13104          Accuracy report (35) 0.9849 80401 1215
stage 36/∞  [####################################]  13104/13104          Accuracy report (36) 0.9840 80401 1288
stage 37/∞  [####################################]  13104/13104          Accuracy report (37) 0.9849 80401 1213
stage 38/∞  [####################################]  13104/13104          Accuracy report (38) 0.9843 80401 1261
stage 39/∞  [####################################]  13104/13104          Accuracy report (39) 0.9850 80401 1203
stage 40/∞  [####################################]  13104/13104          Accuracy report (40) 0.9853 80401 1181
stage 41/∞  [####################################]  13104/13104          Accuracy report (41) 0.9848 80401 1222
stage 42/∞  [####################################]  13104/13104          Accuracy report (42) 0.9849 80401 1211
stage 43/∞  [####################################]  13104/13104          Accuracy report (43) 0.9849 80401 1218
stage 44/∞  [####################################]  13104/13104          Accuracy report (44) 0.9847 80401 1230
stage 45/∞  [####################################]  13104/13104          Accuracy report (45) 0.9849 80401 1215
stage 46/∞  [####################################]  13104/13104          Accuracy report (46) 0.9847 80401 1231
stage 47/∞  [####################################]  13104/13104          Accuracy report (47) 0.9848 80401 1224
stage 48/∞  [####################################]  13104/13104          Accuracy report (48) 0.9850 80401 1202
stage 49/∞  [####################################]  13104/13104          Accuracy report (49) 0.9852 80401 1188
stage 50/∞  [####################################]  13104/13104          Accuracy report (50) 0.9850 80401 1204
stage 51/∞  [####################################]  13104/13104          Accuracy report (51) 0.9857 80401 1153
stage 52/∞  [####################################]  13104/13104          Accuracy report (52) 0.9847 80401 1233
stage 53/∞  [####################################]  13104/13104          Accuracy report (53) 0.9845 80401 1246
stage 54/∞  [####################################]  13104/13104          Accuracy report (54) 0.9851 80401 1201
stage 55/∞  [####################################]  13104/13104          Accuracy report (55) 0.9850 80401 1203
stage 56/∞  [####################################]  13104/13104          Accuracy report (56) 0.9850 80401 1209
stage 57/∞  [####################################]  13104/13104          Accuracy report (57) 0.9853 80401 1181
stage 58/∞  [####################################]  13104/13104          Accuracy report (58) 0.9853 80401 1180
stage 59/∞  [####################################]  13104/13104          Accuracy report (59) 0.9849 80401 1211
stage 60/∞  [####################################]  13104/13104          Accuracy report (60) 0.9854 80401 1173

Moving best model frak-ubtue_51.mlmodel (0.9856593608856201) to frak-ubtue_best.mlmodel

real    1038m24.259s
user    1340m42.743s
sys     135m3.605s

```

## Training with Tesseract

That's still to be done.
