# 机器学习项目实践

这是一个使用多种经典机器学习算法（如SVM、KNN、逻辑回归等）进行数据分析和模型训练的实践项目。

## 文件结构

```
ML_Project/
|-- data/                 # 存放原始数据集
|   |-- house/
|   |   `-- house_data.csv
|   `-- mnist/
|       `-- mnist_split/
|-- src/                  # 存放核心源代码
|   |-- knn.py
|   |-- logistics_regression_new.py
|   |-- test.py
|   `-- train.py
|-- models/               # 存放训练好的模型
|   `-- svm_model.pkl
|-- results/              # 存放模型结果与可视化图表
|   `-- loss_curve.png
`-- requirements.txt      # 项目依赖的第三方库
```

## 安装

1.  克隆或下载本项目。
2.  进入项目根目录。
3.  安装所需的依赖库：

    ```bash
    pip install -r requirements.txt
    ```

## 使用

您可以通过运行 `src` 目录下的脚本来训练模型或进行预测。

- **训练模型**:

  ```bash
  python src/train.py
  ```

- **进行预测**:

  ```bash
  python src/test.py
  ```
