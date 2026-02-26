#main fcode to train the object detection model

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
from object_detection_loader import *
from train import *



def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device_count = torch.cuda.device_count()
    if device_count > 1:
        model = nn.DataParallel(model)
    else:
        model = model.to(device)

    mean=[0.485, 0.456, 0.406]
    std=[0.229, 0.224, 0.225]

    normalize = Normalize(mean=mean, std=std)
    val_spatial_transform = Compose([Scale(256), CenterCrop(224), ToTensor(), normalize])
    train_spatial_transform = Compose([Scale(256), RandomHorizontalFlip(), MultiScaleCornerCrop([1, 0.875, 0.75, 0.65625], 224),
                                    ToTensor(), normalize])
    train_dataset = ObjectDetectionLoader(image_dir='data/images', label_dir='data/labels', img_size=224,transform=train_spatial_transform,split='train')
    val_dataset = ObjectDetectionLoader(image_dir='data/images', label_dir='data/labels', img_size=224,transform=val_spatial_transform,split='val')
    train_loader = data.DataLoader(train_dataset, batch_size=32, num_workers=4, pin_memory=True, shuffle=True)
    val_loader = data.DataLoader(dataset, batch_size=32, num_workers=4, pin_memory=True, shuffle=False)

    model = models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    label_criterion = nn.CrossEntropyLoss()
    box_criterion = nn.SmoothL1Loss()
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    loaders = {
        'train': train_loader,
        'val': val_loader
    }
    train(model,loaders,optimizer,label_criterion,box_criterion,device,epochs=10)
if __name__ == '__main__':
    main()




'''optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)

warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=warmup_start_lr / base_lr,  # e.g. 1e-5 / 1e-3 = 0.01
    end_factor=1.0,
    total_iters=warmup_steps,
)

cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_steps - warmup_steps,
    eta_min=final_lr,
)

scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[warmup, cosine],
    milestones=[warmup_steps],
)'''