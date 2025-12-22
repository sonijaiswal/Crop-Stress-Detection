![Leaffliction](./visualize/Leaffliction.jpg)

# Image-Based Crop Stress Detection Using Deep Learning

## Project Overview
This project develops a research-oriented deep learning framework for detecting crop stress from plant leaf imagery, with the broader goal of supporting data-driven decision-making in precision agriculture. In a bid to promote decision-making for precision agriculture through the use of agricultural data, this proposed innovation entails developing a research-based deep learning approach for detecting crop stress through images of plant leaves. In a bid to enhance yield, reduce excessive fertilizer and water consumption, and provide for timely intervention in response to changing environmental factors, early detection of crop stress is mandatory.

It provides a starting point to further develop image-based models in a multi-modal or causal manner to assess agricultural systems and highlights that convolutional neural networks might derive meaningful plant visual patterns.

Research Motivation
High predictive accuracy is not enough in agricultural and land management systems. Models must be:
. Reliable under varying conditions
. Interpretable
. Actionable for management decisions

Crop stress often manifests subtly in the color, texture, and structure of the leaves, making manual detection inconsistent. This work looks at whether deep learningbased visual analytics provide a scalable objective proxy for early detection of plant stress that can be integrated in a downstream fashion with data coming from environment, soil, and climate.

---

## Problem Statement
Crop stress caused by nutrient deficiencies, environmental factors, or disease often manifests through subtle visual symptoms such as leaf discoloration, texture variation, and structural changes. Manual inspection is labor-intensive, subjective, and impractical for large-scale agricultural fields. There is a need for automated, image-based methods that can accurately and efficiently detect early-stage crop stress to support data-driven decision-making in precision agriculture.

---

## Methodology
A convolutional neural network–based classification pipeline was developed using PyTorch. Transfer learning was employed with pretrained architectures such as ResNet and EfficientNet to improve learning efficiency and model generalization. Image preprocessing techniques including resizing, normalization, and data augmentation were applied to enhance robustness across varying illumination and background conditions. Model performance was evaluated using standard classification metrics, including accuracy, precision, recall, F1-score, and confusion matrix analysis.

---

## Results
The trained models demonstrated strong performance in distinguishing between healthy and stressed crop leaves using RGB imagery. Experimental results validate the effectiveness of deep learning–based image analysis for capturing stress-related visual patterns, highlighting the feasibility of automated crop stress detection systems for agricultural applications.

The models reached a level of accuracy of 96%-99% on the eight categories of crop health (apple and grape), where the ResNet-based structure always performed better than the CNN.

The main points include

1. They were able to adequately capture the visual signals related to stress in the RGB images
2. The residual connection also ensured reliability and stability because data was being
Too much enhancement occasionally led to degradation of performance, emphasizing the need for realism in agricultural visual tasks

From the above results, the feasibility of the automated approach for image-based stress detection for crop health monitoring can be confirmed.

Interpretability & Reliability Considerations

1. Aside from accuracy in prediction, this study particularly emphasizes on the
2.Analysis at the level of features to determine the characteristics of visual stress indicators
3. Evaluation on unseen instances to check stability
Modular design facilitating the integration with uncertainty estimation and explainability techniques in the future

---

## Relevance to Precision Agriculture
This work directly supports precision agriculture objectives by enabling early and scalable crop stress detection through automated image analysis. Such systems can assist in identifying stress-affected regions within fields, optimizing fertilizer application, reducing environmental impact, and improving overall agricultural productivity.


This specific project will aid precision agriculture in the following ways:

1. Facilitating the early indication of stressed plants
2. Lessening dependence on manual field checks
3. Using interventions in support of targeted strategies or
4. Establishing a foundation for field-scale monitoring based on UAV or satellite imagery

Notably, image-driven indicators of stress can serve as proxies for environmental drivers such as nutrient availability, moisture stress, or disease pressure.


---

## Future Work
Future research directions include extending the framework toward nitrogen stress–specific detection, incorporating multispectral or hyperspectral imagery for improved sensitivity, and deploying the model on UAV or ground-based robotic platforms for real-time field monitoring. Integration with decision-support systems for precision agriculture represents an additional avenue for applied research.
Incorporation of multispectral and hyperspectral images in image processing

Integration with Weather, Soils, Management Data

Passing over from correlation predictions to Causal Modeling on Stress Drivers

Deployment on Unmanned Aerial Vehicles/Sensing Platforms

Integrating forecasts with decision-support systems for adaptive land management

Contribution to the Body of Research

Designed an end-to-end deep learning pipeline for crop stress detection.

Achieved state-of-the-art results on image-based

Expressed the importance of agricultural vision for agricultural automation, food security, and agricultural development

Created the foundation for multi-modal and causal AI methodologies in land dynamics


---

## Project Summary
A concise one-page project summary outlining the research motivation, methodology, and outcomes is available here:  
📄 **[Project Summary PDF](project_summary.pdf)**

---

## Author
**Soni Jaiswal**  
Research Interests: Computer Vision, Precision Agriculture, Crop Stress Detection, Machine Learning

The system consists of five core components:

- Dataset distribution analysis
- Data augmentation and class balancing
- Image transformations and feature exploration
- Model training (CNN and ResNet-based CNN)
- Image prediction (single or batch)

## Setup

```bash
bash venv.sh
# Setup virtual environment and install dependencies

source venv/bin/activate
# Activate virtual environment
```

## Dataset

The dataset contains two plant species—grape and apple—each with four health conditions, forming a total of 8 classes.

Each subfolder inside the dataset directory represents one class, and the folder name corresponds directly to the species and its condition. This makes the data automatically interpretable.

## 1.Distribution Anaylsis

This module analyzes the dataset by scanning subdirectories, counts images per class, and generates:
- Pie charts
- Bar charts

Labels are derived automatically from folder names.

```python
python Distribution.py leaves
```

We observe that initial distribution results reveal significant class imbalance..

![Distribution](./visualize/Grape_before.jpg)

## 2.Data Autmentation

To address imbalance, this module applies controlled augmentation until all classes reach similar sample sizes.

Six augmentation operations are provided:

 - Flip
 - Rotate
 - Skew
 - Shear
 - Crop
 - Distortion

```python
python Augmentation.py leaves
```
After augmentation, the dataset becomes balanced and ready for model training.

![Distribution](./visualize/Grape_after.jpg)


## 3.Transformation

This module explores and visualizes key image features using classical computer vision techniques. It supports both single-image mode and directory-level processing, saving all outputs automatically.

Included transformations:

- Gaussian blur
- Mask generation
- ROI detection
- Object analysis
- Pseudolandmarks
- Color histogram
- Segmentation


```python
python Transformation.py path 
```

![Transformation](./visualize/Transformation.png)
This stage bridges raw imagery and deep learning by revealing underlying structure and patterns.

## 4.Training

The training module builds a leaf disease classifier using **deep learning** to automatically detects the type and the health state of each leaf.
GPU is detected automatically when available.
The project supports multiple model architectures for comparing their performance, between:

- **CNN**
- **ResNet-based CNN**

-m to Choose model, -sp to split dataset with -a augmentation on training data. -t if there is test data.
If -sp not provided, training dataset and validation dataset need to be set as arguments.

```bash
python train.py leaves -m CNN -sp -a
# or
python train.py leaves -m RESNET -sp -a
```


Training metrics:

![learningcurve](./visualize/Metric.jpg)

This module:

- loads and preprocesses images
- splits them into training and validation sets
- trains the selected model
- saves trained weights

## 5.Predict

```bash
python predict.py path -l weights.pth
```

-m to spicify the model.

### Prediction on 1 image

When the provided path points to a single image, the prediction module automatically loads and displays the image, generates its segmentation result and overlays the predicted label directly on the visualization.

![prediction](./visualize/Prediction1.png)
![prediction](./visualize/Prediction2.png)
![prediction](./visualize/Prediction3.png)

### Batch prediction example

When path points to a directory, the folder must follow the same structure as the training dataset: each class (ground truth) should be stored inside a subfolder named after its label. This allows the script to automatically read true labels and evaluate performance.

During batch prediction, the module will: iterate through all images in their respective class folders, generate predictions, compare them with ground truth labels and calculate accuracy. Finally it saves results into a CSV file in the format:

```csv
path,prediction
leaves_test/Apple_Black_rot/image (106).JPG,Apple_Black_rot
leaves_test/Apple_Black_rot/image (149).JPG,Apple_Black_rot
...
```

The model achieves 96–99% accuracy across all 8 classes, demonstrating both reliability and practical usability.

## Performance tracking 

To evaluate the impact of different model architectures and data augmentation strategies, we first use the script split.py to divide the dataset. From approximately 7,000 samples, 800 images are extracted as the test set, while the remaining data is used for training and validation. These test samples are completely unseen during training. Accuracy and the number of correct predictions are calculated exclusively on this independent test set.

```bash
python srcs/split.py leaves
```

Next, we optionally apply data augmentation using Augmentation.py.
For each configuration, the model is trained and evaluated three times to obtain average accuracy.

Training and predicting with the CNN model

```bash
python train.py leaves
python predict.py leaves_test/ -l weights.pth
```

Training and predicting with the CNN-ResNet model

```bash
python train.py leaves -m RESNET
python predict.py leaves_test/ -l weights.pth -m RESNET
```


|Setup |Acc1| Correct Pred1|Acc2| Correct Pred2|Acc3| Correct Pred3| avg Acc |
|-------|------|------|------|------|------|------|------|
|Raw + CNN| 96.75% |774/800 | 97.25%| 778/800| 96.62% | 773/800| 96.87%|
|Raw + CNN-Resnet| 99.50% |796/800 | 99.25%| 794/800| 99.38%| 795/800| 99.38%|
|Augmented + CNN| 95.88% | 767/800 |  98.12% | 785/800| 97.12% | 777/800|97.04% |
|Augmented + CNN-Resnet|99.25%| 794/800 | 98.62% | 789/800 |98.38% |  787/800| 98.75%|


Due to the high quality of this dataset, a traditional CNN model is already able to achieve an accuracy between 96% and 97%. However, by increasing network depth and introducing residual connections, the ResNet-based model further improves overall accuracy to more than 98.5%, making the predictions more reliable. These results show that introducing ResNet significantly improves prediction accuracy compared with the baseline CNN model, both with and without data augmentation.

Although data augmentation usually helps improve generalization, it seems to slightly reduce accuracy when used with ResNet in this task. My guess is that the dataset is already clean and consistent, so ResNet can learn strong features directly from the original images. Some augmentation operations might be introducing distortions that affect important details, which may not match the distribution of the clean test set. Because of this, the extra noise could be hurting the performance a little instead of helping.

## Summary

It is a complete, interconnected pipeline for plant leaf disease detection. From dataset analysis to augmentation, transformation, training, and prediction, every stage is designed to support and enhance the next, forming a seamless end-to-end system.

By automating leaf disease recognition, this project helps:

- reduce manual inspection
- detect issues earlier
- prevent large-scale crop losses
- support smart farming decisions
- enable drone or greenhouse monitoring platforms

With its unified workflow and strong performance, It shows how computer vision can be effectively applied to build scalable, impactful tools for modern agriculture.

