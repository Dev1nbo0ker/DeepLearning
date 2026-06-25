# 中药图片 CNN 分类实验

该实验使用从零训练的 PyTorch CNN 区分百合、党参、枸杞、槐花和金银花，不使用预训练模型。

## 运行

```powershell
python train.py
python evaluate.py --checkpoint outputs/experiment/best_model.pth
```

快速检查整个流程时可只训练一轮：

```powershell
python train.py --epochs 1 --output-dir outputs/smoke
python evaluate.py --checkpoint outputs/smoke/best_model.pth --output-dir outputs/smoke
```

默认读取 `cnn_images`；如数据位于其他目录，向两个命令传入 `--data-dir`。训练产物包括最佳模型、历史指标和训练曲线；评估产物包括测试指标、逐图预测和混淆矩阵。
