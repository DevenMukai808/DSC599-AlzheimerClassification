# Alzheimer Classification Model
## Senior Capstone Project for DSC 599

For my senior capstone project, my goal is to create a machine learning model that can binary classify between Demented and Non Demented MRI scans. The model will be trained on a dataset of MRI scans, ranging from Non-Demented to Moderate Dementia (Non Demented, Very Mild Dementia, Mild Dementia, and Moderate Dementia). To prepare the data for a binary classification, I separated the Non Demented group from the Demented group (which contains the Very Mild, Mild, and Moderate Dementia groups). I was able to do this because there was a very uneven distribution of scans between the groups, with the Non-Demented group having around 67,000 scans, while the other groups combined has less than half of that count. The model will use a convolutional neural network (CNN) to classify the different MRI scans using it's layers to filter and analyze each image.

In addition, this project will be using CAM (Class Activation Mapping) to generate a heatmap to display regions with the highest activation and strongest influence on the model. It will take the feature maps and corresponding weights from the last convolutional layer of the CNN, and multiply them together. It will then add all of those layers and their corresponding weights together to create a heatmap. This heatmap highlights the most important regions of the scans that influence it's classification.

## Running the model
Download the notebook file and open it in any code editor. To download the binary classification dataset used in this project, run these lines of code in Google Collab (also found in the notebook file):

!pip install -q --upgrade gdown
!gdown --folder https://drive.google.com/drive/folders/16JAUFq5YJI677ZL2xwEXwHLa_N8W8AUI -O /content/data

The notebook file contains the data preprocessing, model creation, and exploratory data analysis for the project. This includes images of the scans and their corresponding labels, a bar graph of the distribution for both groups (Non_Demented and Demented), and outputs of the scans and their heatmaps with both their predicted and actual labels. 

The model is deployed on Hugging Face, with an interface that allows users to upload their own MRI scans. After uploading and submitting, the page will load a confidence percentage for each label (ex. 90% Demented, 10% Non_Demented). It will also output the MRI scan and it's heatmap overlay under those percentages.


## Dataset Reference:
Dataset Link: https://www.kaggle.com/datasets/ninadaithal/imagesoasis
Acknowledgement: “Data were provided 1-12 by OASIS-1: Cross-Sectional: Principal Investigators: D. Marcus, R, Buckner, J, Csernansky J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382”
