**数据集-高分辨率SAR飞机检测识别及分类数据集**
*飞机检测、飞机分类、飞机识别
共包含图像4,368幅，分辨率为1m，成像模式为聚束式，极化方式为单极化。数据集包含800×800、1000×1000、1200×1200和1500×1500，共4种不同尺寸图像，共有16,463个飞机目标实例，包括A220、A320/321、A330、ARJ21、Boeing737、Boeing787和other共7个类别，支持检测任务、识别任务以及检测识别一体化任务。本数据集具有场景复杂、类别丰富、目标密集、噪声干扰、任务多样、多尺度性的特点。数据集中图像格式为jpg，标注文件格式为xml，标注中提供了相应图像的长宽尺寸、标注目标的类别以及标注矩形框的位置。*
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c74e33e8020d48a5b707023317a2240e.png)


以下是“高分辨率SAR飞机检测识别及分类数据集”的结构化表格描述：

| **属性类别**         | **详细描述** |
|----------------------|--------------|
| **数据集名称**       | HR-SAR-Aircraft（高分辨率SAR飞机数据集） |
| **图像总数**         | 4,368 幅 |
| **空间分辨率**       | 1 米 |
| **成像模式**         | 聚束式（Spotlight Mode） |
| **极化方式**         | 单极化（Single Polarization） |
| **图像尺寸（多尺度）** | 共4种：<br>• 800 × 800<br>• 1000 × 1000<br>• 1200 × 1200<br>• 1500 × 1500（像素） |
| **图像格式**         | JPG |
| **标注格式**         | XML（PASCAL VOC 风格） |
| **标注内容**         | - 图像宽度与高度<br>- 每个目标的类别名称<br>- 目标边界框坐标（xmin, ymin, xmax, ymax） |
| **目标实例总数**     | 16,463 个飞机目标 |
| **类别数量**         | 7 类 |
| **具体类别**         | 1. A220<br>2. A320/321<br>3. A330<br>4. ARJ21<br>5. Boeing737<br>6. Boeing787<br>7. other（其他机型） |
| **支持任务类型**     | - 飞机目标检测（Detection）<br>- 飞机细粒度分类（Classification）<br>- 检测与识别一体化（Joint Detection & Recognition） |
| **数据集特点**       | - **场景复杂**：包含机场、停机坪、滑行道等多种背景<br>- **类别丰富**：覆盖主流民航客机及国产机型<br>- **目标密集**：单图可含多个飞机目标<br>- **噪声干扰强**：SAR成像固有斑点噪声<br>- **多尺度性**：图像与目标尺寸变化大<br>- **任务多样性**：支持从检测到细粒度识别的全链条研究 |

> ✅ 该数据集适用于合成孔径雷达（SAR）图像智能解译、遥感目标识别、小样本/密集目标检测、多尺度特征学习等前沿研究方向。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9854f3f7da254f59a93f2008fa8dadb6.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fd5aefadbf5c4d8ba70cf59328263efe.png)
训练高分辨率SAR飞机检测识别及分类数据集，使用深度学习框架如PyTorch或TensorFlow。

### 1. 安装依赖

首先确保你已经安装了必要的库：

```bash
pip install torch torchvision pycocotools opencv-python
```

### 2. 数据预处理

创建一个自定义的数据集类来加载和预处理图像及其标注信息。

```python
# dataset.py
import os
import torch
from torch.utils.data import Dataset
import cv2
import xml.etree.ElementTree as ET

class AircraftDataset(Dataset):
    def __init__(self, img_dir, annotation_dir, transform=None):
        self.img_dir = img_dir
        self.annotation_dir = annotation_dir
        self.transform = transform
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        annotation_path = os.path.join(self.annotation_dir, img_name.replace('.jpg', '.xml'))

        # Load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Parse annotations
        tree = ET.parse(annotation_path)
        root = tree.getroot()
        boxes = []
        labels = []
        for obj in root.findall('object'):
            label = obj.find('name').text
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_idx[label])  # Convert class name to index
            
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels

        if self.transform:
            img = self.transform(img)

        return img, target
    
    @property
    def class_to_idx(self):
        return {'A220': 1, 'A320/321': 2, 'A330': 3, 'ARJ21': 4, 'Boeing737': 5, 'Boeing787': 6, 'other': 7}
```

### 3. 模型定义与训练脚本

接下来是定义模型并编写训练脚本。

```python
# train.py
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import transforms
from torch.utils.data import DataLoader
from dataset import AircraftDataset

def collate_fn(batch):
    return tuple(zip(*batch))

def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # Define transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    # Initialize dataset and dataloader
    dataset = AircraftDataset(img_dir='path/to/images', annotation_dir='path/to/annotations', transform=transform)
    data_loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4, collate_fn=collate_fn)

    # Initialize model
    model = fasterrcnn_resnet50_fpn(pretrained=True)
    num_classes = 8  # Background + 7 aircraft classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torch.nn.Linear(in_features, num_classes)
    model.to(device)

    # Set up optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    # Training loop
    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        for images, targets in data_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {losses.item()}')

if __name__ == "__main__":
    main()
```

### 注意事项

- 确保替换`path/to/images`和`path/to/annotations`为你的实际数据路径。
- 根据你的硬件情况调整`batch_size`和其他超参数。
- 此代码仅作为一个基础框架，可能需要根据具体需求进一步优化，比如添加验证集评估、模型保存等。 

这个示例展示了如何使用Faster R-CNN模型对高分辨率SAR飞机检测识别及分类数据集进行训练。希望这对你有所帮助！
