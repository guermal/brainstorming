import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.ops as ops
import torchvision.io as io
import torchvision.transforms.functional as F
import torchvision.transforms.functional as TF
import torchvision.transforms.functional as TFS
import torchvision.transforms.functional as TFS
import os
import cv2
import numpy as np
import json
import boto3
import pickle
import random
import math
import shutil
import logging
import kornia


class ObjectDetectionLoader(data.Dataset):
    def __init__(self, image_dir, label_dir,img_size,transform=None,split='train'):
        self.image_dir = image_dir
        self.transform = transform
        self.label_dir = label_dir #txt files with bboxes and labels for each image
        self.img_size = img_size
        self.split = split
        self.initialize_dataset()
        
        
    def initialize_dataset(self):
        self.dataset = []
        
        file = open(self.label_dir, 'r')
        
        lines = file.readlines() #list of lines with bboxes and labels for each image 
        for line in lines:
            line = line.strip()
            line = line.split(',')
            image_name = line[0]
            classes = line[1]
            classes = [int(class_) for class_ in classes]
            bboxes = line[2]
            bboxes = [float(bbox) for bbox in bboxes]
            bboxes = [int(bbox) for bbox in bboxes]
            
            self.dataset.append((os.path.join(self.dataset_dir, image_name),classes,bboxes))
        return self.dataset

    def __getitem__(self, index):
        image_name, classes, bboxes = self.dataset[index]
        image = cv2.imread(os.path.join(self.image_dir, image_name))
        image = cv2.resize(image, (self.img_size, self.img_size))
        image = image / 255.0
        image = image.transpose(2, 0, 1)
        image = torch.from_numpy(image).float()
        classes = torch.from_numpy(classes).float()
        bboxes = torch.from_numpy(bboxes).float()
        #return dict of lists because different images have different number of classes and bboxes
        return {'image': image, 'classes': classes, 'bboxes': bboxes}
        
    def __len__(self):
        return len(self.dataset)

    

            

    

    